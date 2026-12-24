// Fork-owned (ledger T130). Keep the outputs of a layer's qkv, attention-output and gate/up projections from the
// training forward, so that the recompute replay binds them instead of running those GEMMs and their LoRA forwards
// a second time (the per-GEMM keep set beside T117).
//
// Upstream (282f9901): with recompute on, qkv, att_out and the fused gate/up output `up` are share_policy
// "when_recomputed" (surogate/dsl/modules/attention.py, mlp.py), so CompiledExecutor::replay_layer_forward reruns
// three of a dense layer's four frozen GEMMs before every layer's backward (T31 already drops the dead down GEMM).
// For Qwen3-0.6B at one 32k row that is 2 x 12.58M x 28 x 32768 = 2.31e13 FLOP per row (estimate).
//
// SUROGATE_FORK_KEEP_GEMM=1|on (read once per process; unset, "0" or "off" = off; any other value throws
// std::invalid_argument naming the variable at the first forward, in fork_keep_gemm_prepare; a malformed margin is
// refused when the plan is made): before the first training forward, outside any
// capture (GraphExecutor::execute_forward calls fork_keep_gemm_prepare after its weight-cache priming), a plan picks
// which projection outputs to keep from the free memory minus the margin
// (SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB, default max(2 GiB, 6% of the card), T93's and T117's rule) minus what T117
// would keep when it is on. The plan is greedy by FLOP saved per byte kept (2 x in_features / element size), ties
// by layer then projection: for Qwen3-0.6B every layer's attention-output projection first (in 2048), then whole
// layers of qkv and gate/up (in 1024). Every planned slot is allocated there with cudaMalloc while the margin still
// stays free (a refused one stays recomputed), so a forward whose matmuls run inside a capture (the captured
// split-attention segments of a document-masked packed row, the full-step capture) records into existing blocks.
// A slot is keyed by (layer, projection, ordinal): Qwen3.5/3.6 layers have several QKV-tagged matmuls (q, k, v;
// lin_in_proj_qkv, lin_in_proj_z), each with its own slot. The training forward copies the matmul's
// output (after its LoRA slices) into the slot; the replay stores a tensor on the slot's block as the op's output
// (zero-copy: the downstream replay ops and the backward read the slot, and the replay's persist pass does not copy
// it again) instead of running the GEMM and the LoRA forward. A fused matmul+SwiGLU (the production fusion of
// gate/up and SwiGLU) keeps its `up` output and the replay rebuilds the activation from the slot with the same
// swiglu_forward call and launch shape as dispatch_matmul_swiglu.
//
// Bits: the replay's GEMM recomputes these outputs from the replayed inputs, which the recompute contract makes the
// forward's, with the same kernels; the kept bytes are what it would produce. The LoRA backward recomputes x*A from
// the saved input (backward_lora_layer), so nothing of the skipped LoRA forward is read later.
// Not used (upstream path): recompute off, sequence chunks, MoE rollout parity, FP8 or FP4 forward recipes (they
// quantize inside the GEMM and keep amax histories), FP8 delayed scaling, a weight manager (offload, streaming,
// sharding: the GEMM's weight may move), tiled MLP, matmuls with a bias, separate gate
// projections, grouped (MoE) LoRA slices, forwards no backward follows (Eval invalidates the slot, any other
// non-recording forward poisons it inside a capture) -- the slot bookkeeping and its graph rules are T117's Book --,
// and native co-located GRPO on the serve path (surogate/_fork/keep_gemm.py removes the switch before the trainer is
// built: the training forward runs while the sleeping SharedServer's KV is released, and the slots would take it).
// A LoRA run the run conditions keep off prints one "off in this run" line and creates no Store, so its captured
// forwards poison nothing; the poison line is printed once per Store (per executor).
// A training forward whose matmuls replay a captured graph runs no host record, so the prepare step sets `valid`
// for it from what that graph's capture did (Captures, rearm): an evaluation between two replayed training forwards
// does not leave the slots invalid, and a replay of a graph an evaluation captured does not restore a stale block.
// Such a graph is dropped once before the next training forward that would replay it (wants_recapture), so that
// forward captures it again with its records instead of recomputing those outputs for the rest of the run.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace surogate_fork::keep_gemm {

inline constexpr const char* kSwitch = "SUROGATE_FORK_KEEP_GEMM";
inline constexpr const char* kMarginSwitch = "SUROGATE_FORK_KEEP_GEMM_MARGIN_MIB";

enum Kind : int { kQKV = 0, kAttnOut = 1, kMLPUp = 2, kKinds = 3 };

inline const char* kind_name(int k) {
    switch (k) {
        case kQKV: return "qkv";
        case kAttnOut: return "att_out";
        case kMLPUp: return "up";
        default: return "?";
    }
}

/// The switch: nullptr, "", "0", "off" = off; "1", "on" = on; anything else throws.
inline bool parse_switch(const char* value) {
    if (value == nullptr) return false;
    const std::string_view v(value);
    if (v.empty() || v == "0" || v == "off") return false;
    if (v == "1" || v == "on") return true;
    throw std::invalid_argument(std::string(kSwitch) + "='" + std::string(v) +
                                "' is not one of 0, off, 1, on (fork ledger T130)");
}

inline bool enabled() {
    static const bool on = parse_switch(std::getenv(kSwitch));
    return on;
}

/// Bytes that must stay free after a slot is allocated: the margin variable in MiB (a non-negative integer, else
/// it throws), or max(2 GiB, 6% of the card).
inline std::size_t margin_bytes(std::size_t total, const char* env_mib) {
    if (env_mib != nullptr && *env_mib != '\0') {
        const std::string_view v(env_mib);
        std::size_t mib = 0;
        for (char c : v) {
            if (c < '0' || c > '9' || mib > (std::size_t(1) << 40)) {
                throw std::invalid_argument(std::string(kMarginSwitch) + "='" + std::string(v) +
                                            "' is not a number of MiB (fork ledger T130)");
            }
            mib = mib * 10 + static_cast<std::size_t>(c - '0');
        }
        return mib << 20;
    }
    const std::size_t pct = total / 100 * 6;
    const std::size_t floor = std::size_t(2) << 30;
    return pct > floor ? pct : floor;
}

inline bool fits(std::size_t free_bytes, std::size_t want, std::size_t margin) {
    return free_bytes >= want && free_bytes - want >= margin;
}

/// A layer may hold several matmuls of one kind: the Qwen3.5/3.6 full-attention layers emit separate q, k and v
/// projections, and the linear-attention layers lin_in_proj_qkv and lin_in_proj_z, all tagged MatmulOp::QKV. Each
/// keeps its own slot, keyed by its ordinal among the keepable matmuls of that (layer, kind) in graph order.
inline constexpr int kMaxPerKind = 8;

/// Index of a (layer, kind, ordinal) slot in the Book; -1 when the ordinal does not fit (that op is not kept).
inline int slot_index(int layer, int kind, int ordinal = 0) {
    if (layer < 0 || kind < 0 || kind >= kKinds || ordinal < 0 || ordinal >= kMaxPerKind) return -1;
    return (layer * kKinds + kind) * kMaxPerKind + ordinal;
}

/// One keepable matmul of the forward graph.
struct Candidate {
    int layer = -1;
    int kind = -1;
    std::size_t bytes = 0;  ///< the output, B*T*out_features*element size
    long in_features = 0;   ///< K: the GEMM does 2*K FLOP per output element
    int elem_bytes = 2;
    int ordinal = 0;  ///< among the keepable matmuls of (layer, kind) in graph order
};

/// FLOP of the GEMM a kept byte saves (2*K per output element of elem_bytes).
inline double flop_per_byte(const Candidate& c) {
    return c.elem_bytes > 0 ? 2.0 * static_cast<double>(c.in_features) / c.elem_bytes : 0.0;
}

/// What the replay keeps: true per candidate (same order). Greedy by FLOP per byte, ties by layer then kind; a
/// candidate that does not fit the remaining budget is skipped and smaller ones are still tried.
inline std::vector<char> plan(const std::vector<Candidate>& cands, std::size_t budget) {
    std::vector<std::size_t> order(cands.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const double fa = flop_per_byte(cands[a]), fb = flop_per_byte(cands[b]);
        if (fa != fb) return fa > fb;
        if (cands[a].layer != cands[b].layer) return cands[a].layer < cands[b].layer;
        if (cands[a].kind != cands[b].kind) return cands[a].kind < cands[b].kind;
        return cands[a].ordinal < cands[b].ordinal;
    });
    std::vector<char> keep(cands.size(), 0);
    std::size_t left = budget;
    for (std::size_t i : order) {
        if (cands[i].bytes == 0 || cands[i].bytes > left) continue;
        left -= cands[i].bytes;
        keep[i] = 1;
    }
    return keep;
}

/// The plan's budget: free memory minus the margin minus what is reserved for others (T117's slots), 0 if negative.
inline std::size_t budget(std::size_t free_bytes, std::size_t margin, std::size_t reserved) {
    const std::size_t need = margin + reserved;
    return free_bytes > need ? free_bytes - need : 0;
}

/// Planned keep flags by slot index.
class Plan {
public:
    void set(const std::vector<Candidate>& cands, const std::vector<char>& keep) {
        planned_ = true;
        flags_.clear();
        bytes_ = 0;
        count_ = 0;
        for (std::size_t i = 0; i < cands.size() && i < keep.size(); ++i) {
            if (!keep[i]) continue;
            const int idx = slot_index(cands[i].layer, cands[i].kind, cands[i].ordinal);
            if (idx < 0) continue;
            if (static_cast<std::size_t>(idx) >= flags_.size()) flags_.resize(static_cast<std::size_t>(idx) + 1, 0);
            flags_[static_cast<std::size_t>(idx)] = 1;
            bytes_ += cands[i].bytes;
            ++count_;
        }
    }
    bool planned() const { return planned_; }
    bool keeps(int layer, int kind, int ordinal = 0) const { return keeps_slot(slot_index(layer, kind, ordinal)); }
    bool keeps_slot(int idx) const {
        return idx >= 0 && static_cast<std::size_t>(idx) < flags_.size() && flags_[static_cast<std::size_t>(idx)];
    }
    std::size_t bytes() const { return bytes_; }
    int count() const { return count_; }

private:
    bool planned_ = false;
    std::vector<char> flags_;
    std::size_t bytes_ = 0;
    int count_ = 0;
};

/// Whether a matmul of the forward graph may be kept (the executor fills in what it read from the op).
struct OpFacts {
    bool plain_matmul = false;     ///< CompiledOpType::Matmul (no bias)
    bool fused_swiglu = false;     ///< CompiledOpType::MatmulSwiGLU: outputs {act, up}; `up` is kept, act rebuilt
    int matmul_op = -1;            ///< kind of modules::MatmulOp mapped to Kind, -1 = another projection
    bool gate_weight = false;      ///< a separate gate projection (non-fused gated MLP)
    bool grouped_lora = false;     ///< a grouped (MoE) LoRA slice
    int outputs = 0;               ///< outputs, all with a tensor id (else -1)
    int layer = -1;
};

inline int keepable_kind(const OpFacts& f) {
    if (f.gate_weight || f.grouped_lora || f.layer < 0) return -1;
    if (f.plain_matmul && f.outputs == 1) return (f.matmul_op >= 0 && f.matmul_op < kKinds) ? f.matmul_op : -1;
    if (f.fused_swiglu && f.outputs == 2) return f.matmul_op == kMLPUp ? kMLPUp : -1;
    return -1;
}

/// The output of the op that is kept: the GEMM's own result (`up` of the fused op, its second output).
inline int kept_output(const OpFacts& f) { return f.fused_swiglu ? 1 : 0; }

/// The slot of every op of a graph (same order), -1 for ops that are not keepable: the ordinal of an op is the number
/// of keepable ops of the same (layer, kind) before it, wherever they sit in the graph. An op whose ordinal reaches
/// kMaxPerKind gets -1 (recomputed).
inline std::vector<int> assign_slots(const std::vector<OpFacts>& ops) {
    std::vector<int> slots(ops.size(), -1);
    std::vector<int> seen;  // by slot_index(layer, kind, 0) / kMaxPerKind
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const int kind = keepable_kind(ops[i]);
        if (kind < 0) continue;
        const int base = slot_index(ops[i].layer, kind, 0);
        if (base < 0) continue;
        const std::size_t key = static_cast<std::size_t>(base / kMaxPerKind);
        if (key >= seen.size()) seen.resize(key + 1, 0);
        slots[i] = slot_index(ops[i].layer, kind, seen[key]++);
    }
    return slots;
}

/// The ordinal encoded in a slot index (slot_index's inverse for the last field).
inline int slot_ordinal(int idx) { return idx >= 0 ? idx % kMaxPerKind : -1; }

/// Run-level conditions on top of T117's route (keep_attention::route with the switch as min_row_len 1).
struct RunFacts {
    bool fp8_or_fp4_forward = false;
    bool fp8_delayed_scaling = false;
    bool weight_manager = false;
    bool tiled_mlp = false;
    /// No LoRA: a full fine-tune allocates its optimizer state (8 B per parameter for AdamW) and the backward arenas
    /// after the first forward, so slots planned down to the margin before it would leave no room for them.
    bool full_finetune = false;
    /// Ledger T152 (keep_gemm_fp8.h): SUROGATE_FORK_KEEP_GEMM_FP8 is on and the recipe is fp8-hybrid (no FP4), so
    /// its FP8 forward and its delayed scaling do not keep T130 off.
    bool fp8_hybrid_lifted = false;
};

inline bool run_allows(const RunFacts& r) {
    return (!r.fp8_or_fp4_forward || r.fp8_hybrid_lifted) && (!r.fp8_delayed_scaling || r.fp8_hybrid_lifted) &&
           !r.weight_manager && !r.tiled_mlp && !r.full_finetune;
}

/// The first run condition that keeps T130 off (nullptr when run_allows), for the one "off in this run" line.
inline const char* off_reason(const RunFacts& r) {
    if (r.full_finetune) return "no LoRA";
    if (r.fp8_or_fp4_forward && !r.fp8_hybrid_lifted) return "FP8/FP4 forward recipe";
    if (r.fp8_delayed_scaling && !r.fp8_hybrid_lifted) return "FP8 delayed scaling";
    if (r.weight_manager) return "weight manager (offload, streaming or sharding)";
    if (r.tiled_mlp) return "tiled MLP";
    return nullptr;
}

/// Whether a matmul's record point must create the executor's Store: only where the run conditions let T130 keep
/// slots, and then inside a capture (to note it) or at a record. Where they do not, nothing is kept, so nothing is
/// invalidated or poisoned, and no "ran inside a CUDA graph capture" line is printed for a run T130 is off in.
inline bool record_needs_store(bool run_allowed, bool capturing, bool record) {
    return run_allowed && (capturing || record);
}

/// Whether the "ran inside a CUDA graph capture without a record" line is due: once per Store (per executor, so a
/// decode executor's poisoning does not hide the training executor's), when this record point poisoned a slot.
inline bool poison_note_due(bool said, int poisoned_before, int poisoned_now) {
    return !said && poisoned_now != poisoned_before;
}

/// Whether the prepare step before a forward must hand slot `s` (nullptr = none yet) to Book::slot_for_record for
/// `want` bytes. A block that already fits is left alone, as are refused, poisoned and captured slots:
/// slot_for_record clears `valid`, and a captured split-attention segment replays its copy without the host record,
/// so nothing would set it again and every later restore would miss (the outputs silently recomputed).
template <class SlotT>
inline bool prepare_needs_block(const SlotT* s, std::size_t want) {
    if (s == nullptr) return true;
    return !((s->att && s->att_cap >= want) || s->refused || s->poisoned || s->captured);
}

/// The forward graphs whose replays run a matmul without its host code: the split-attention segment graphs
/// (CompiledExecutor::mFwdSegGraphs; a document-masked packed row with CUDA graphs on) and GraphExecutor's
/// full-forward graph. Each is shared by every forward that takes its path (training, and evaluation: execute_eval
/// keeps its saves on, so it takes the same path); a capture after a reset replaces the earlier graph.
enum Cache : int { kSegments = 0, kFullForward = 1, kCaches = 2 };

/// What the latest capture of a slot's op into a cache did: Writes = it copied the output into the slot's block (a
/// training record), so every replay of that graph rewrites the block; Skips = it ran the matmul without the copy
/// (an evaluation or another forward that does not record), so a replay leaves the block as it was.
enum class Replay : signed char { Unknown = 0, Writes = 1, Skips = 2 };

/// Per slot and cache, the Replay of the latest capture (Unknown until one is seen). The dispatch notes every
/// capture of a keyed op: a capture always runs the host code, and a graph is only replayed after its capture.
class Captures {
public:
    void note(int idx, int cache, bool recorded) {
        if (idx < 0 || cache < 0 || cache >= kCaches) return;
        std::vector<signed char>& v = by_cache_[cache];
        if (static_cast<std::size_t>(idx) >= v.size()) v.resize(static_cast<std::size_t>(idx) + 1, 0);
        v[static_cast<std::size_t>(idx)] = static_cast<signed char>(recorded ? Replay::Writes : Replay::Skips);
    }
    Replay of(int idx, int cache) const {
        if (idx < 0 || cache < 0 || cache >= kCaches) return Replay::Unknown;
        const std::vector<signed char>& v = by_cache_[cache];
        return static_cast<std::size_t>(idx) < v.size() ? static_cast<Replay>(v[static_cast<std::size_t>(idx)])
                                                        : Replay::Unknown;
    }
    /// A forward that is not a training record (an evaluation) captured a keyed op into `cache`.
    void note_foreign(int cache) {
        if (cache >= 0 && cache < kCaches) foreign_[cache] = true;
    }
    bool foreign(int cache) const { return cache >= 0 && cache < kCaches && foreign_[cache]; }
    /// Every graph cache was destroyed (GraphExecutor::reset_cuda_graphs): no capture is known any more.
    void forget() {
        for (int c = 0; c < kCaches; ++c) {
            by_cache_[c].clear();
            foreign_[c] = false;
        }
    }

private:
    std::vector<signed char> by_cache_[kCaches];
    bool foreign_[kCaches] = {false, false};
};

/// Before a training forward whose matmuls replay `cache`: whether its graphs should be dropped so that this
/// forward captures them again with its records. True when an evaluation captured that cache (foreign) and a kept
/// slot's op there skips the copy (Skips): the graphs are shared and only recaptured after a reset, and GraphExecutor
/// resets them only when B or T change, so without this every later training replay of the evaluation's graph
/// recomputes those outputs for the rest of the run (rearm invalidates them). A training capture never sets
/// foreign, so a slot whose own record does not copy cannot make every forward recapture; each recapture answers
/// one evaluation capture. `kept` lists the slot indices the plan keeps.
template <class Slots>
inline bool wants_recapture(const Captures& c, int cache, const Slots& kept) {
    if (!c.foreign(cache)) return false;
    for (int idx : kept) {
        if (c.of(idx, cache) == Replay::Skips) return true;
    }
    return false;
}

/// What the prepare step before a training forward does to slot `s` (nullptr = none) when that forward's matmuls
/// take `cache`'s path and the latest capture there did `r`. A forward that runs the host record (eager, or a new
/// capture) sets `valid` itself after prepare; one that replays the graph does not, so prepare stands in for it:
/// Valid when the replay rewrites the block with this forward's output (a fitting, captured, unpoisoned block whose
/// last record had these bytes), Invalid when the replay skips the copy (the block keeps an older forward), else
/// Keep. Without it an evaluation or a scoring pass between two replayed training forwards clears `valid` for the
/// rest of the run, and a training replay of a graph an evaluation captured would restore a stale block.
enum class Rearm { Keep, Valid, Invalid };

template <class SlotT>
inline Rearm rearm(const SlotT* s, Replay r, std::size_t want) {
    if (r == Replay::Skips) return Rearm::Invalid;
    if (r != Replay::Writes || s == nullptr || want == 0) return Rearm::Keep;
    if (!s->att || s->att_cap < want || s->att_bytes != want || !s->captured || s->poisoned) return Rearm::Keep;
    return Rearm::Valid;
}

/// Slot bytes every live executor of the process keeps (a Store's destructor takes its bytes off). T121 reads it
/// when it sizes its resident gradients from the free memory (cpu_grad_store_fork.cpp).
inline std::atomic<std::size_t>& kept_bytes_total() {
    static std::atomic<std::size_t> n{0};
    return n;
}

}  // namespace surogate_fork::keep_gemm
