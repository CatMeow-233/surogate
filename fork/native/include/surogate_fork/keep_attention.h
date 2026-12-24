// Fork-owned (ledger T117). Keep each layer's attention output and log-sum-exp from the forward for the
// recompute replay instead of running the attention forward a second time (roadmap train-native #26).
//
// Upstream (282f9901): with recompute on, `att` and `lse` are share_policy "always_recompute"
// (surogate/dsl/modules/attention.py), so CompiledExecutor::replay_layer_forward reruns flash_attention
// before every layer's backward. At long rows that forward is most of the replay: Qwen3-0.6B at T = 32k
// spends ~3.8 GFLOP per token per pass in causal attention against ~0.9 in its linear layers.
//
// SUROGATE_FORK_KEEP_ATTENTION=<min row length> (read once per process; unset, "0" or anything else that
// is not a positive integer = off; "auto" = 8192): when the row length T is at least that, the training
// forward copies each layer's `out` and `lse` (after the attention op, the same bytes the backward later
// reads) into a per-layer slot, and the replay copies them back into the op's output buffers instead of
// launching the attention kernels; everything downstream reads the buffers it always read. The slot of a
// layer costs B*T*Hq*Hs*2 + B*Hq*T*4 bytes (4160 B per token for Qwen3-0.6B, 8320 for Qwen3-8B, per
// layer), allocated with cudaMalloc at the first training forward that is not being captured, only while
// at least the margin stays free afterwards (SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB, default max(2 GiB,
// 6% of the card), T93's rule); a layer that does not fit is recomputed as upstream. Slots are never freed
// while the executor lives (a captured graph may hold them); a larger geometry gets a new slot.
//
// Bits: the replay's attention forward recomputes `out`/`lse` from the replayed qkv, which the recompute
// contract makes the forward's qkv, and the forward kernels are deterministic, so the kept bytes are the
// bytes the replay would have produced. Where the replay does not reproduce the forward's qkv bit for
// bit, the backward now reads the forward's attention output instead of a recomputed one.
// Not used: when recompute is off (no replay), in sequence-chunk mode, for decoding, for layers with
// attention sinks (GPT-OSS: the sinks rescale out/lse in place after the kernel), under MoE rollout parity,
// and in forwards no backward follows (Eval, told apart by reduce_loss_on_completion because execute_eval runs it
// as a Forward request; scoring and prefill with disable_forward_saves; the DPO reference forward that runs with the
// LoRA run state detached), which invalidate the layer's slot.
// FP8 weight cache (fp8-hybrid): the forward images are primed before the forward, the W^T images upstream primes
// at the first backward, after the slots took free memory down to the margin; with the switch able to keep slots
// (may_keep) GraphExecutor primes the decided W^T images before the forward as well, so the slots see them. Not
// for native co-located GRPO: on the serve path the free memory includes the KV the sleeping SharedServer gave back
// and must map again, on the training path the decode pages each training phase trims and the next rollout phase
// allocates again (surogate/_fork/keep_attention.py turns the switch off for both). Not for a full fine-tune (no
// LoRA): its optimizer state is allocated at the first optimizer step, after the slots of the first forward took free
// memory down to the margin (8 B per parameter for AdamW, several GiB, far above the 2 GiB floor), so the
// dispatch keeps nothing there and says so once, as T130 does.
//
// Graphs: whether a slot holds the current forward's bytes is a host flag, and no host code runs while a
// captured graph replays. A captured forward graph records into the slot on every replay only if the slot
// existed when it was captured, and a captured restore reads the block it saw at capture time. So a layer
// is never kept again (Book: poisoned) once a capture reached its record point without recording (no slot
// yet, the margin refused it, or a forward without record a backward can follow, such as the DPO reference
// forward; an evaluation capture only invalidates the slot, Book::eval_forward), or once a block that a capture used would
// have to grow. For a layer that is not poisoned every training forward writes the block every restore
// reads (eager forwards record, replays of captured forwards record, the block does not move); a poisoned
// layer keeps writing a block that fits, so a restore captured before the poisoning stays fresh. In
// practice T117 keeps layers where the attention op runs eagerly (no executor graphs, or split-attention
// mode with document masking); when the first training forward is a whole-forward capture, no slot exists
// yet and every layer is poisoned (the log says so once).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

#include "surogate_fork/switch_value.h"

namespace surogate_fork::keep_attention {

constexpr long kAutoMinRowLen = 8192;

/// Minimum row length (tokens) from the switch's value; 0 = off.
inline long parse_min_row_len(const char* value) {
    if (value == nullptr) return 0;
    const std::string_view v(value);
    if (v == "auto") return kAutoMinRowLen;
    if (v.empty()) return 0;
    long n = 0;
    for (char c : v) {
        if (c < '0' || c > '9') return 0;
        n = n * 10 + (c - '0');
        if (n > (1L << 40)) return 0;
    }
    return n;
}

inline long min_row_len() {
    static const long n = parse_min_row_len(std::getenv("SUROGATE_FORK_KEEP_ATTENTION"));
    return n;
}

/// Bytes that must stay free after a slot is allocated: SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB, or
/// max(2 GiB, 6% of the card). The value is a whole number of MiB (switch_value.h count: '4G', '1.5', '0x800' or
/// '-1' throw std::invalid_argument naming the variable; surogate/_fork/switch_values.py refuses them at start-up).
inline std::size_t margin_bytes(std::size_t total, const char* env_mib) {
    if (env_mib != nullptr && *env_mib != '\0') {
        const std::uint64_t mib = switch_value::count("SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB", env_mib, 0,
                                                      (std::uint64_t(1) << 40), "a whole number of MiB");
        return static_cast<std::size_t>(mib) << 20;
    }
    const std::size_t pct = total / 100 * 6;
    const std::size_t floor = std::size_t(2) << 30;
    return pct > floor ? pct : floor;
}

inline bool fits(std::size_t free_bytes, std::size_t total_bytes, std::size_t want, const char* env_mib) {
    const std::size_t margin = margin_bytes(total_bytes, env_mib);
    return free_bytes >= want && free_bytes - want >= margin;
}

/// Slot bytes every live executor of the process keeps (the dispatch adds what it allocates, a Store's destructor
/// takes its bytes off). Another consumer that sizes itself from free memory later reads it for its log line: T121
/// plans its resident gradients at micro-step 1, after the slots of micro-step 0 took memory down to this margin.
inline std::atomic<std::size_t>& kept_bytes_total() {
    static std::atomic<std::size_t> n{0};
    return n;
}

/// Kept bytes per token and layer: Hq*Hs attention outputs of `att_elem` bytes plus Hq fp32 LSE values.
inline long bytes_per_token(long Hq, long Hs, long att_elem) {
    return Hq * Hs * att_elem + Hq * 4;
}

/// A forward a backward follows: ExecutionMode::Forward with its saves on (scoring and prefill disable them), not
/// an evaluation (GraphExecutor::execute_eval hands execute_forward a copy of the Eval request with mode Forward;
/// only that request sets reduce_loss_on_completion in Forward mode, as fused_lm_head_loss.cpp reads it too) and,
/// with LoRA configured, the LoRA run state attached (compute_ref_logprobs detaches it for the DPO reference).
inline bool is_training_forward(bool forward_mode,
                                bool saves_disabled,
                                bool eval_loss_reduction,
                                bool lora_configured,
                                bool lora_state_attached) {
    if (!forward_mode || saves_disabled || eval_loss_reduction) return false;
    return !lora_configured || lora_state_attached;
}

/// The evaluation forward (the same reading of reduce_loss_on_completion as is_training_forward). No backward follows
/// it or any replay of its graph, and a training forward records again before the next backward restores, so it
/// invalidates a slot without poisoning the layer, also inside a capture (Book::eval_forward).
inline bool is_eval_forward(bool forward_mode, bool eval_loss_reduction) {
    return forward_mode && eval_loss_reduction;
}

/// Whether a training forward of row length `row_len` may keep slots (the switch is on and the row is long enough,
/// recompute replays layers). GraphExecutor asks it to allocate the FP8 W^T images it decided to cache before the
/// forward instead of at the first backward, so the slots cannot take the room those images were decided into.
inline bool may_keep(long row_len, bool recompute) {
    const long n = min_row_len();
    return n > 0 && row_len >= n && recompute;
}

/// Whether a run may keep slots at all: only with LoRA. A full fine-tune allocates its optimizer state (8 B per
/// parameter for AdamW fp32 moments, 2 B for 8-bit) lazily at the first optimizer step, after the slots of the first
/// training forward took free memory down to the margin (T130 keeps nothing there for the same reason).
inline bool run_allows_slots(bool lora_configured) { return lora_configured; }

enum class Route {
    Off,      ///< upstream: run the attention forward
    Record,   ///< training forward: run it, then copy out/lse into the layer's slot
    Restore,  ///< replay: copy the slot back if it holds this layer's record, else run the forward
};

struct RouteInputs {
    long min_row_len = 0;          ///< the switch (0 = off)
    long row_len = 0;              ///< T
    bool recompute = false;        ///< the executor replays layers before their backward
    bool in_replay = false;
    bool training_forward = false; ///< ExecutionMode::Forward followed by a backward (saves on, LoRA state attached)
    bool chunked = false;          ///< sequence-chunk mode
    bool parity = false;           ///< MoE rollout parity attention
    bool sinks = false;            ///< attention sinks (applied in place after the kernel)
};

inline Route route(const RouteInputs& in) {
    if (in.min_row_len <= 0 || in.row_len < in.min_row_len) return Route::Off;
    if (!in.recompute || in.chunked || in.parity || in.sinks) return Route::Off;
    if (in.in_replay) return Route::Restore;
    return in.training_forward ? Route::Record : Route::Off;
}

/// Host-side bookkeeping of the slots, independent of CUDA (the dispatch passes the allocator).
/// A slot holds a record when the last training forward of that layer copied into it and nothing
/// invalidated it since; a restore needs the same byte sizes as the record.
struct Slot {
    void* att = nullptr;
    void* lse = nullptr;
    std::size_t att_cap = 0, lse_cap = 0;
    std::size_t att_bytes = 0, lse_bytes = 0;
    bool valid = false;
    bool refused = false;   ///< the margin refused this layer once; it is not retried
    bool captured = false;  ///< a graph capture recorded into or restored from this block: it must not move
    bool poisoned = false;  ///< a capture ran this layer's forward without recording: never kept again
};

class Book {
public:
    /// The slot to record layer `layer` into, or nullptr (then the layer stays recomputed). Allocates
    /// through `alloc(bytes) -> void*` (nullptr = refused) only when not capturing; a slot too small for
    /// this geometry is replaced, the old block kept in `retired`, unless a capture used the block (then the
    /// layer is poisoned). A capture that cannot record poisons the layer. A poisoned layer still records
    /// into a block that fits, but never becomes restorable again.
    template <class Alloc>
    Slot* slot_for_record(int layer, std::size_t att_bytes, std::size_t lse_bytes, bool capturing, Alloc&& alloc) {
        if (layer < 0) return nullptr;
        Slot& s = at(layer);
        s.valid = false;
        // A fitting block is written even when the layer is poisoned: a restore captured before the
        // poisoning keeps reading this block and must see the latest forward.
        if (s.att_cap >= att_bytes && s.lse_cap >= lse_bytes && s.att) {
            if (capturing) s.captured = true;
            return &s;
        }
        if (capturing || s.captured || s.poisoned) {
            poison(s);
            return nullptr;
        }
        if (s.refused) return nullptr;
        void* block = alloc(att_bytes + lse_bytes);
        if (block == nullptr) {
            s.refused = true;
            return nullptr;
        }
        if (s.att) retired_.push_back(s.att);
        s.att = block;
        s.lse = static_cast<char*>(block) + att_bytes;
        s.att_cap = att_bytes;
        s.lse_cap = lse_bytes;
        return &s;
    }

    /// Fork ledger T133: the block of layer `layer` when slot_for_record would replace it (too small for these sizes,
    /// not capturing, no capture used it, the layer neither poisoned nor refused), detached from the slot so that
    /// the caller frees it before the new allocation; nullptr otherwise (the slot is unchanged). T117 does not call
    /// it and keeps its replaced blocks in `retired`.
    void* release_too_small(int layer, std::size_t att_bytes, std::size_t lse_bytes, bool capturing) {
        if (layer < 0 || capturing || static_cast<std::size_t>(layer) >= slots_.size()) return nullptr;
        Slot& s = slots_[static_cast<std::size_t>(layer)];
        if (!s.att || (s.att_cap >= att_bytes && s.lse_cap >= lse_bytes) || s.captured || s.poisoned || s.refused)
            return nullptr;
        void* block = s.att;
        s.att = s.lse = nullptr;
        s.att_cap = s.lse_cap = 0;
        s.valid = false;
        return block;
    }

    void mark_recorded(Slot& s, std::size_t att_bytes, std::size_t lse_bytes) {
        s.att_bytes = att_bytes;
        s.lse_bytes = lse_bytes;
        s.valid = !s.poisoned;
    }

    /// The slot holding layer `layer`'s record for these sizes, or nullptr. A restore issued inside a
    /// capture pins the block (`captured`).
    const Slot* slot_for_restore(int layer, std::size_t att_bytes, std::size_t lse_bytes, bool capturing) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= slots_.size()) return nullptr;
        Slot& s = slots_[static_cast<std::size_t>(layer)];
        if (s.poisoned || !s.valid || s.att_bytes != att_bytes || s.lse_bytes != lse_bytes) return nullptr;
        if (capturing) s.captured = true;
        return &s;
    }

    /// A forward of layer `layer` that does not record (Eval, a forward no backward follows): the slot no
    /// longer holds the latest forward; inside a capture the layer is poisoned (the graph's replays would
    /// not record either).
    void forward_without_record(int layer, bool capturing) {
        if (layer < 0) return;
        if (!capturing && static_cast<std::size_t>(layer) >= slots_.size()) return;
        Slot& s = at(layer);
        s.valid = false;
        if (capturing) poison(s);
    }

    void invalidate(int layer) { forward_without_record(layer, false); }

    /// An evaluation forward of layer `layer`, eager or captured: the slot no longer holds the latest forward, but
    /// the layer is not poisoned. The evaluation graph's replays neither record nor restore, and no backward follows
    /// them before a training forward (eager, captured or replayed from a graph captured with the slot) writes the
    /// block again; restores read it only after such a record set `valid`.
    void eval_forward(int layer) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= slots_.size()) return;
        slots_[static_cast<std::size_t>(layer)].valid = false;
    }

    int poisoned_layers() const { return poisoned_; }

    const std::vector<Slot>& slots() const { return slots_; }
    const std::vector<void*>& retired() const { return retired_; }

private:
    Slot& at(int layer) {
        if (static_cast<std::size_t>(layer) >= slots_.size()) slots_.resize(static_cast<std::size_t>(layer) + 1);
        return slots_[static_cast<std::size_t>(layer)];
    }

    void poison(Slot& s) {
        if (!s.poisoned) ++poisoned_;
        s.poisoned = true;
        s.valid = false;
    }

    std::vector<Slot> slots_;
    std::vector<void*> retired_;
    int poisoned_ = 0;
};

}  // namespace surogate_fork::keep_attention
