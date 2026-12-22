// Fork-owned (ledger T30). Which MoE intermediates the forward need not copy into persistent buffers
// when recompute replays every block.
//
// Upstream (282f9901): CompiledExecutor::save_moe_layer_tensors (compiled_ops_save.cpp), called from
// execute_forward's on_fwd_layer_end, D2D-copies every MoE-named tensor of the finished layer into a
// name-keyed SavedTensorCache buffer (the MoE-saved arena, then cudaMalloc), with no recompute check;
// prepare_saved_buffers_for_capture and save_tensors force the same persistence for MoE names in the
// save list. With forward replay active (recompute on and a recompute function installed)
// replay_layer_forward re-executes the layer's ops before its backward and rebinds every save-list entry
// of that layer to the replayed tensors, so the forward copies are overwritten before the backward reads
// them: the buffers stay allocated for the whole run and every micro-step pays the copies.
//
// SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES=1 (default off, read once per process) skips the persistence
// for a tensor that replay provably regenerates and that nothing outside its own layer reads in the
// forward graph:
//   - it is produced by an op inside exactly one layer range [layer_start_indices[L],
//     layer_end_indices[L]) and by no op outside it;
//   - no op outside that range reads it, and no op outside reads a tensor that aliases its storage
//     through an alias op (View and the other metadata reshapes): the block output `mlp_down` is a view
//     of `moe_out` and the next block reads it, so `moe_out` keeps its copy.
// The caller adds the run conditions (forward replay active, the whole graph forwarded, no expert
// parallelism, no saved-tensor offload). Everything else keeps upstream's copy.
//
// Results: the backward reads the replayed values in both modes, so gradients are expected to be bit
// for bit identical; this is code reading, unverified on a GPU (fork/docs/performance.md has the 5090
// check). Hence the default: off until the owner has measured it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace surogate_fork::moe_replay_saves {

/// SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES: "1" turns the skip on; unset, "0" or anything else keeps
/// upstream's persistence.
inline bool parse_switch(const char* value) {
    return value != nullptr && std::string_view(value) == "1";
}

inline bool enabled() {
    static const bool on = parse_switch(std::getenv("SUROGATE_FORK_MOE_SKIP_REPLAYED_SAVES"));
    return on;
}

/// Per tensor id: the layer L whose replay regenerates the tensor and whose range holds every reader of
/// it and of its aliases, or -1. `graph` needs `ops` (each with `inputs`/`outputs` of refs carrying
/// `tensor_id`), `num_tensors`, `layer_start_indices` and `layer_end_indices` (SIZE_MAX marks a layer
/// that is absent). `is_alias(op)` says whether the op's outputs share its first input's storage.
template <class Graph, class IsAlias>
std::vector<int> layer_local_owners(const Graph& graph, IsAlias is_alias) {
    const std::size_t n_ops = graph.ops.size();
    const int n_tensors = graph.num_tensors > 0 ? graph.num_tensors : 0;
    constexpr int kNone = -1;      // not produced (yet)
    constexpr int kForeign = -2;   // produced outside a layer range, or in more than one

    std::vector<int> op_layer(n_ops, kNone);
    const std::size_t n_layers = graph.layer_start_indices.size() < graph.layer_end_indices.size()
                                     ? graph.layer_start_indices.size()
                                     : graph.layer_end_indices.size();
    for (std::size_t L = 0; L < n_layers; ++L) {
        const std::size_t start = graph.layer_start_indices[L];
        const std::size_t end = graph.layer_end_indices[L];
        if (start == static_cast<std::size_t>(-1) || end == static_cast<std::size_t>(-1)) continue;
        for (std::size_t i = start; i < end && i < n_ops; ++i) {
            // Overlapping ranges would make "inside the layer" ambiguous: treat such ops as foreign.
            op_layer[i] = (op_layer[i] == kNone) ? static_cast<int>(L) : kForeign;
        }
    }

    auto valid = [&](int tid) { return tid >= 0 && tid < n_tensors; };
    std::vector<int> owner(static_cast<std::size_t>(n_tensors), kNone);
    for (std::size_t i = 0; i < n_ops; ++i) {
        const int layer = op_layer[i] >= 0 ? op_layer[i] : kForeign;
        for (const auto& out : graph.ops[i].outputs) {
            if (!valid(out.tensor_id)) continue;
            int& o = owner[static_cast<std::size_t>(out.tensor_id)];
            o = (o == kNone || o == layer) ? layer : kForeign;
        }
    }

    // A tensor escapes when an op outside its owner's range reads it.
    std::vector<char> escapes(static_cast<std::size_t>(n_tensors), 0);
    for (std::size_t i = 0; i < n_ops; ++i) {
        for (const auto& in : graph.ops[i].inputs) {
            if (!valid(in.tensor_id)) continue;
            const int o = owner[static_cast<std::size_t>(in.tensor_id)];
            if (o < 0 || op_layer[i] != o) escapes[static_cast<std::size_t>(in.tensor_id)] = 1;
        }
    }
    // An alias op's output shares its source's storage: if the output escapes, so does the source.
    // Iterate to a fixed point (alias chains are short; each pass is linear).
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t k = n_ops; k-- > 0;) {
            const auto& op = graph.ops[k];
            if (!is_alias(op) || op.inputs.empty()) continue;
            bool out_escapes = false;
            for (const auto& out : op.outputs) {
                if (valid(out.tensor_id) && escapes[static_cast<std::size_t>(out.tensor_id)]) out_escapes = true;
            }
            const int src = op.inputs.front().tensor_id;
            if (out_escapes && valid(src) && !escapes[static_cast<std::size_t>(src)]) {
                escapes[static_cast<std::size_t>(src)] = 1;
                changed = true;
            }
        }
    }

    std::vector<int> result(static_cast<std::size_t>(n_tensors), -1);
    for (int t = 0; t < n_tensors; ++t) {
        const auto ti = static_cast<std::size_t>(t);
        if (owner[ti] >= 0 && !escapes[ti]) result[ti] = owner[ti];
    }
    return result;
}

/// The answer of layer_local_owners for one graph, kept until the graph's identity changes. The key is
/// the graph's address, its op and tensor counts and its layer ranges, so a recompiled graph at the same
/// address with another layout is recomputed.
struct Cache {
    const void* graph = nullptr;
    std::size_t n_ops = 0;
    int n_tensors = 0;
    std::vector<std::size_t> starts;
    std::vector<std::size_t> ends;
    std::vector<int> owners;

    template <class Graph, class IsAlias>
    const std::vector<int>& get(const Graph& g, IsAlias is_alias) {
        if (graph != static_cast<const void*>(&g) || n_ops != g.ops.size() || n_tensors != g.num_tensors ||
            starts != g.layer_start_indices || ends != g.layer_end_indices) {
            owners = layer_local_owners(g, is_alias);
            graph = &g;
            n_ops = g.ops.size();
            n_tensors = g.num_tensors;
            starts = g.layer_start_indices;
            ends = g.layer_end_indices;
        }
        return owners;
    }
};

/// The run conditions under which a layer-local MoE tensor may skip its persistent copy.
struct RunState {
    bool switch_on = false;            ///< enabled()
    bool forward_replay = false;       ///< mRecomputeEnabled && mRecomputeFn: replay rebinds the saves
    bool whole_graph = false;          ///< not a dispatch-PP sub-range forward
    bool expert_parallel = false;      ///< EPSize > 1: EP dispatch state is keyed per replay; keep upstream
    bool offload_saved = false;        ///< OffloadSavedTensors: the offload hooks own the saved copies
};

inline bool skip_allowed(const RunState& s) {
    return s.switch_on && s.forward_replay && s.whole_graph && !s.expert_parallel && !s.offload_saved;
}

}  // namespace surogate_fork::moe_replay_saves
