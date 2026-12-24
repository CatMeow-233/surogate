// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// FP8 images of trainable block weights under fp8-hybrid (fork ledger T135, roadmap train-native item 25a).
//
//   SUROGATE_FORK_FP8_TRAINABLE_CACHE=1   (default unset/"0": upstream)
//
// Upstream quantizes a trainable BF16 block weight on every FP8 use: abs_max + quantize_with_abs_max in the
// forward (and again in a recompute replay), and abs_max + quantize_with_abs_max + transpose + a scale copy in the
// dgrad (fp8_hybrid_recipe.cpp), because the executor's FP8 weight caches refuse trainable weights (they are built
// once and never invalidated). The weight scale is JIT (the weight's own amax, no delayed history), so between two
// writes of the weight every one of those calls produces the same bytes and the same scale. With the switch on,
// GraphExecutor builds, for every block weight the frozen caches would cover, the forward image (N, K) with the same
// two kernels and the W^T image (K, N) by transposing that image and copying its scale -- the dgrad's own per-call
// sequence -- into the executor's mFP8WeightCache / mFP8WeightCacheT, where the matmul dispatch already looks.
// The GEMMs then read the same operand bytes and scales as upstream's per-call path: bit-identical.
//
// When the images are rebuilt (the contract, class Contract): host decisions only, so that a captured graph (the
// full-step graph, the executor's forward and backward graphs, the evaluation capture) records the rebuild where
// the eager run makes it, and a graph replay never depends on host state.
//   - A training forward (saves on, not evaluation, not decoding) at micro-step 0 rebuilds both images. Every
//     weight writer surogate has (the optimizers' updates and their work-copy refresh, checkpoint and weight
//     import, LR-0 steps alike) runs between the last backward of a step and the next micro-step 0, so no per-tensor
//     version is needed and none can be missed: the rebuild is unconditional, once per optimizer step.
//   - A training forward at micro-step k > 0 keeps the images when they were built in this window (after the last
//     backward that ended a window), and rebuilds both otherwise; the weights do not change inside a window.
//   - Every other forward (evaluation, scoring, forward-only requests) rebuilds the forward image: it may follow a
//     weight write without a training forward in between, and an executor forward graph captured during training
//     may be replayed for it with the image pointers baked in.
//   - The end of the last backward of a window (micro_step == grad_accum_steps - 1) closes the window.
// Not supported (documented): a weight written in the middle of a gradient-accumulation window, between its
// micro-step 0 forward and its last backward; nothing in surogate does that.
//
// Refused at the first forward (one stderr line each, upstream's path stays): not fp8-hybrid, more than one GPU,
// nothing to cache, the images do not fit in the free memory with upstream's Auto margin (max(2 GiB, 10% of the
// card)). The check sees only what is allocated by then: optimizer state (plain AdamW 8 B per parameter, 8-bit
// AdamW about 2 B) comes later, before the full-step capture or at the first update, and must fit in what is left.
// An image is never allocated while the main stream is capturing. When the first forward that needs the images
// runs inside a capture (the full-step graph captured without an eager warmup, SUROGATE_DSL_GRAPH_SKIP_WARMUP=1),
// that graph keeps the per-call path for the whole run, so the run is refused there (Admission::RefuseCaptured)
// instead of allocating the images later for forwards that are not training. Weights that are streamed (offload_master, ZeRO-3, cpu_training) are never cached (upstream rule).
// The LM head (N1i-5, an FP8 trainable head) is not covered: only block weights are admitted, so
// find_cached_lm_head never sees a trainable head.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace surogate_fork::fp8_trainable {

inline constexpr const char* kVar = "SUROGATE_FORK_FP8_TRAINABLE_CACHE";

/// "1" on; unset, "" or "0" off; anything else throws std::invalid_argument naming the variable.
inline bool parse_switch(const char* raw) {
    if (raw == nullptr || raw[0] == '\0') return false;
    const std::string v(raw);
    if (v == "0") return false;
    if (v == "1") return true;
    throw std::invalid_argument(std::string(kVar) + "=" + v + ": expected 1 or 0 (unset is 0)");
}

/// What a forward request is, as far as the contract cares.
struct ForwardFacts {
    int micro_step = 0;
    bool disable_forward_saves = false;
    bool reduce_loss_on_completion = false;  ///< evaluation requests set it
    bool decoding = false;
};

/// A forward that a backward will follow (the requests DslModel::forward builds).
inline bool training_forward(const ForwardFacts& f) {
    return !f.disable_forward_saves && !f.reduce_loss_on_completion && !f.decoding;
}

enum class Action {
    Keep,          ///< both images are current
    RefreshBoth,   ///< rebuild the forward image and W^T
    RefreshForward ///< rebuild the forward image only (no backward follows)
};

/// Host bookkeeping of one executor. `generation` counts the rebuild decisions, for tests and the log.
class Contract {
public:
    Action on_forward(const ForwardFacts& f) {
        if (!training_forward(f)) {
            ++mGeneration;
            return Action::RefreshForward;
        }
        if (f.micro_step == 0 || !mWindowOpen) {
            mWindowOpen = true;
            ++mGeneration;
            return Action::RefreshBoth;
        }
        return Action::Keep;
    }
    /// After execute_backward(request): the last backward of a window closes it (the optimizer may run next).
    void on_backward_done(int micro_step, int grad_accum_steps) {
        if (micro_step >= grad_accum_steps - 1) mWindowOpen = false;
    }
    [[nodiscard]] bool window_open() const { return mWindowOpen; }
    [[nodiscard]] std::uint64_t generation() const { return mGeneration; }

private:
    bool mWindowOpen = false;
    std::uint64_t mGeneration = 0;
};

/// The facts of a run, read once at the first forward with the switch on.
struct RunFacts {
    bool fp8_forward = false;          ///< DslRunState::has_fp8_forward()
    bool fp8_hybrid_backward = false;  ///< DslRunState::has_fp8_hybrid_backward()
    int world_size = 1;
};

/// Empty when the images may be built; otherwise why not (printed once, upstream's path stays).
inline std::string run_refusal(const RunFacts& r) {
    if (!r.fp8_forward || !r.fp8_hybrid_backward) return "the recipe is not fp8-hybrid";
    if (r.world_size > 1) return "more than one GPU (the images are built before the weights' cross-GPU refresh is "
                                 "ordered on the main stream; only one GPU is covered)";
    return {};
}

/// One weight enumerated by GraphExecutor::for_each_fp8_cacheable_weight (forward or backward graph).
struct Candidate {
    std::string name;
    long rows = 0;  ///< N (out features)
    long cols = 0;  ///< K (in features)
    int rank = 0;
    bool bf16 = false;       ///< the recipe's per-call path quantizes only BF16 weights in the forward
    bool trainable = false;  ///< frozen weights are upstream's caches, untouched here
    bool transient = false;  ///< streamed work buffer (work_is_transient)
};

inline bool admits(const Candidate& c) {
    return c.trainable && !c.transient && c.bf16 && c.rank == 2 && c.rows > 0 && c.cols > 0;
}

/// Tensor::STATS_FLOATS (utilities/tensor.h; pinned by test_fp8_trainable_images.py).
inline constexpr std::size_t kStatsFloats = 8;

/// Bytes of one image as the executor allocates it (upstream's fp8_weight_cache_bytes): E4M3 elements plus its
/// stats floats.
inline std::size_t image_bytes(long rows, long cols) {
    return static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) + kStatsFloats * sizeof(float);
}

/// Upstream's Auto margin (GraphExecutor::fp8_weight_caches_fit).
inline std::size_t margin_bytes(std::size_t total) {
    return std::max<std::size_t>(std::size_t{2} << 30, total / 10);
}

inline bool fits(std::size_t free_bytes, std::size_t needed, std::size_t total) {
    return free_bytes >= needed + margin_bytes(total);
}

/// The admitted candidates in first-seen order, each name once.
inline std::vector<Candidate> select(const std::vector<Candidate>& seen) {
    std::vector<Candidate> out;
    for (const auto& c : seen) {
        if (!admits(c)) continue;
        bool dup = false;
        for (const auto& o : out) dup = dup || o.name == c.name;
        if (!dup) out.push_back(c);
    }
    return out;
}

/// One per GraphExecutor (GraphExecutor::mForkFp8Trainable), created at its first forward.
struct State {
    bool on = false;       ///< the switch
    bool refused = false;  ///< a run_refusal, nothing to cache, captured first, or the memory check failed
    bool logged = false;   ///< the one line printed at the first training build
    Contract contract;
    std::vector<Candidate> weights;  ///< select() of the enumerated block weights
};

/// What a rebuild decision may do about images that do not exist yet (`missing` bytes of them).
enum class Admission {
    Ready,          ///< every image exists: rebuild in place (also inside a capture)
    Allocate,       ///< eager: run the memory check, then allocate and build
    RefuseCaptured  ///< the first images would be needed inside a capture: refuse the run
};

/// Images exist only after an eager forward allocated them all (ExecutorOps::allocate never declines), so
/// `missing > 0` inside a capture means no eager forward has run yet: the captured graph keeps the per-call path
/// for good, and images built later would serve only forwards that are not training.
inline Admission admission(std::size_t missing, bool capturing) {
    if (missing == 0) return Admission::Ready;
    return capturing ? Admission::RefuseCaptured : Admission::Allocate;
}

/// True once per run: when a training forward has built both images (the line says the images are in use).
inline bool announce(State& st, Action action, std::size_t built) {
    if (st.logged || action != Action::RefreshBoth || built == 0) return false;
    st.logged = true;
    return true;
}

/// The device work of one rebuild, in the order the per-call path runs it, against an executor adaptor `Ops`:
///   bool has(name, transposed); bool allocate(name, transposed, rows, cols)  (false: not allocated);
///   void abs_max(name); void quantize(name); void transpose(name); void copy_scale(name);
///   void set_initialized(name, transposed, bool).
/// Missing images are allocated only when `may_allocate` (not capturing, and the memory check passed); a weight
/// without both images is left uninitialized, so the dispatch takes upstream's per-call path for it.
/// Returns the number of weights whose images were (re)built.
template <class Ops>
std::size_t rebuild(Ops& ops, const std::vector<Candidate>& weights, Action action, bool may_allocate) {
    if (action == Action::Keep) return 0;
    const bool both = action == Action::RefreshBoth;
    std::size_t built = 0;
    for (const auto& w : weights) {
        if (!ops.has(w.name, false) || !ops.has(w.name, true)) {
            if (!may_allocate) continue;
            if (!ops.has(w.name, false) && !ops.allocate(w.name, false, w.rows, w.cols)) continue;
            if (!ops.has(w.name, true) && !ops.allocate(w.name, true, w.cols, w.rows)) continue;
        }
        ops.abs_max(w.name);   // abs_max(image.abs_max(), W)
        ops.quantize(w.name);  // quantize_with_abs_max(image, image.scale(), W, image.abs_max())
        ops.set_initialized(w.name, false, true);
        if (both) {
            ops.transpose(w.name);   // transpose(W^T image, image, N, K)
            ops.copy_scale(w.name);  // W^T scale <- image scale
            ops.set_initialized(w.name, true, true);
        }
        ++built;
    }
    return built;
}

}  // namespace surogate_fork::fp8_trainable
