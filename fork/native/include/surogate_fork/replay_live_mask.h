// Fork-owned (ledger T31). Which forward ops the recompute replay of one block must run.
//
// Upstream (282f9901): CompiledExecutor::replay_layer_forward (compiled_ops_execute.cpp) re-executes every
// op of layer L's forward range before L's backward, skipping only loss ops. Some results are read by
// nobody: in a dense SwiGLU block the down projection's output `mlp_down` is read by the next block's
// fused residual norm, whose backward reads its own residual and rstd, and the down matmul's backward
// reads the matmul's input (swiglu) and weight, not its output. The replay still runs the down GEMM, its
// input quantization and both LoRA-down GEMMs.
//
// SUROGATE_FORK_REPLAY_DCE=1 (default off, read once per process) skips a replayed op when it is pure and
// nothing reads its outputs:
//   - roots: every tensor of the forward graph the backward reads, that is the save list, every
//     non-gradient input of a backward op (by tensor id, which forward and backward share, and by name),
//     and every forward output whose (layer, slot) a non-gradient backward input names;
//   - a reverse pass over L's range marks an op live when it is not prunable or one of its outputs is
//     live, and then marks its inputs live;
//   - prunable are only the caller's whitelist (dense Matmul without bias and View) outside MLP tile
//     groups; everything with other effects (routing, MoE, attention, norms, EP, saves) always runs.
// Values a skipped op would have written are read by no op that runs afterwards in the backward, so the
// gradients are expected to be bit for bit identical. One effect is mirrored by the caller instead
// (see compiled_ops_execute.cpp): a skipped matmul that would have consumed an FP8 pre-quantized-input
// flag consumes it. With FP8 delayed scaling the caller keeps every op (the recipe records amaxes per
// matmul call). All of this is code reading, unverified on a GPU; fork/docs/performance.md has the
// 5090 check. Hence the default: off until the owner has measured it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace surogate_fork::replay_live_mask {

/// SUROGATE_FORK_REPLAY_DCE: "1" turns the mask on; unset, "0" or anything else replays every op.
inline bool parse_switch(const char* value) {
    return value != nullptr && std::string_view(value) == "1";
}

inline bool enabled() {
    static const bool on = parse_switch(std::getenv("SUROGATE_FORK_REPLAY_DCE"));
    return on;
}

/// Live flags for ops [start, end) of `graph` (index i - start). `live_tid` holds the roots (sized to
/// the graph's tensor count or larger) and is updated in place. `prunable(op_index)` says whether the
/// op may be skipped when its outputs are dead; `graph.ops[i]` needs `inputs`/`outputs` of refs with
/// `tensor_id`.
template <class Graph, class Prunable>
std::vector<char> live_ops(const Graph& graph,
                           std::size_t start,
                           std::size_t end,
                           std::vector<char>& live_tid,
                           Prunable prunable) {
    if (end > graph.ops.size()) end = graph.ops.size();
    if (start > end) start = end;
    std::vector<char> live(end - start, 1);
    auto is_live = [&](int tid) {
        return tid >= 0 && static_cast<std::size_t>(tid) < live_tid.size() && live_tid[static_cast<std::size_t>(tid)];
    };
    for (std::size_t i = end; i-- > start;) {
        const auto& op = graph.ops[i];
        bool keep = !prunable(i);
        for (const auto& out : op.outputs) {
            // An output without a tensor id cannot be traced: keep the op.
            if (out.tensor_id < 0 || is_live(out.tensor_id)) keep = true;
        }
        if (op.outputs.empty()) keep = true;
        live[i - start] = keep ? 1 : 0;
        if (!keep) continue;
        for (const auto& in : op.inputs) {
            if (in.tensor_id >= 0) {
                if (static_cast<std::size_t>(in.tensor_id) >= live_tid.size()) {
                    live_tid.resize(static_cast<std::size_t>(in.tensor_id) + 1, 0);
                }
                live_tid[static_cast<std::size_t>(in.tensor_id)] = 1;
            }
        }
    }
    return live;
}

/// The roots of the mask: tensor ids of the forward graph that the backward may read. `for_each_tid(name,
/// mark)` calls mark(tid) for every forward tensor id the name resolves to (exact and SSA-stripped);
/// `is_block_slot(slot)` says whether a slot names a per-layer activation buffer (then every forward
/// output with the same layer and slot is a root, which covers aliases such as `<field>_flat`).
template <class Graph, class SaveList, class ForEachTid, class IsBlockSlot>
std::vector<char> backward_roots(const Graph& fwd,
                                 const Graph* bwd,
                                 const SaveList* save_list,
                                 ForEachTid for_each_tid,
                                 IsBlockSlot is_block_slot) {
    std::vector<char> live(static_cast<std::size_t>(fwd.num_tensors > 0 ? fwd.num_tensors : 0), 0);
    auto mark = [&](int tid) {
        if (tid < 0) return;
        if (static_cast<std::size_t>(tid) >= live.size()) live.resize(static_cast<std::size_t>(tid) + 1, 0);
        live[static_cast<std::size_t>(tid)] = 1;
    };
    if (save_list) {
        for (const auto& name : *save_list) for_each_tid(name, mark);
    }
    using Slot = decltype(fwd.ops.front().outputs.front().slot);
    std::vector<std::pair<int, Slot>> slots;
    if (bwd) {
        for (const auto& op : bwd->ops) {
            for (const auto& in : op.inputs) {
                if (in.is_gradient) continue;
                mark(in.tensor_id);
                if (!in.name.empty()) for_each_tid(in.name, mark);
                if (in.layer_idx >= 0 && is_block_slot(in.slot)) slots.emplace_back(in.layer_idx, in.slot);
            }
        }
    }
    if (!slots.empty()) {
        for (const auto& op : fwd.ops) {
            for (const auto& out : op.outputs) {
                if (out.layer_idx < 0 || !is_block_slot(out.slot)) continue;
                for (const auto& [layer, slot] : slots) {
                    if (layer == out.layer_idx && slot == out.slot) {
                        mark(out.tensor_id);
                        break;
                    }
                }
            }
        }
    }
    return live;
}

/// Per-layer masks, recomputed when either graph, the save list or the layer layout changes. The key is
/// the graphs' and the save list's addresses, their sizes and the forward layer ranges.
struct Cache {
    const void* fwd = nullptr;
    const void* bwd = nullptr;
    const void* save_list = nullptr;
    std::size_t fwd_ops = 0, bwd_ops = 0, save_count = 0;
    std::vector<std::size_t> starts, ends;
    std::vector<char> roots;
    std::vector<std::vector<char>> masks;  ///< per layer, relative to the layer's first op
    std::vector<char> computed;

    /// Layer `layer`'s mask (1 = run the op), or an empty vector (run every op) when the layer has no
    /// range in the forward graph.
    template <class Graph, class SaveList, class ForEachTid, class IsBlockSlot, class Prunable>
    const std::vector<char>& mask(const Graph& f,
                                  const Graph* b,
                                  const SaveList* s,
                                  std::size_t layer,
                                  ForEachTid for_each_tid,
                                  IsBlockSlot is_block_slot,
                                  Prunable prunable) {
        if (!matches(f, b, s)) {
            reset(f, b, s);
            roots = backward_roots(f, b, s, for_each_tid, is_block_slot);
        }
        static const std::vector<char> kRunAll;
        if (layer >= starts.size() || layer >= ends.size() || starts[layer] == static_cast<std::size_t>(-1) ||
            ends[layer] == static_cast<std::size_t>(-1)) {
            return kRunAll;
        }
        if (!computed[layer]) {
            std::vector<char> live_tid = roots;
            masks[layer] = live_ops(f, starts[layer], ends[layer], live_tid, prunable);
            computed[layer] = 1;
        }
        return masks[layer];
    }

    template <class Graph, class SaveList>
    bool matches(const Graph& f, const Graph* b, const SaveList* s) const {
        return fwd == static_cast<const void*>(&f) && bwd == static_cast<const void*>(b) &&
               save_list == static_cast<const void*>(s) && fwd_ops == f.ops.size() &&
               bwd_ops == (b ? b->ops.size() : 0) && save_count == (s ? s->size() : 0) &&
               starts == f.layer_start_indices && ends == f.layer_end_indices;
    }
    template <class Graph, class SaveList>
    void reset(const Graph& f, const Graph* b, const SaveList* s) {
        fwd = &f;
        bwd = b;
        save_list = s;
        fwd_ops = f.ops.size();
        bwd_ops = b ? b->ops.size() : 0;
        save_count = s ? s->size() : 0;
        starts = f.layer_start_indices;
        ends = f.layer_end_indices;
        masks.assign(starts.size(), {});
        computed.assign(starts.size(), 0);
    }
};

/// Ops skipped and kept by a mask, for the replay trace.
inline std::size_t count_skipped(const std::vector<char>& mask) {
    std::size_t n = 0;
    for (char c : mask) n += c ? 0 : 1;
    return n;
}

}  // namespace surogate_fork::replay_live_mask
