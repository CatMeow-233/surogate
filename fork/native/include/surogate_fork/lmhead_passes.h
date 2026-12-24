// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Work the fused LM head (csrc/src/runtime/ops/fused_lm_head_loss.cpp) does in training that changes no result
// (fork ledger T107, T108, T109, T134). The planning below is host C++ without CUDA headers, so the host checks
// compile it as it is; the device parts are in fork/native/src/lmhead_passes.{cpp,cu}.
//
// T107, SUROGATE_FORK_LMHEAD_GRAD (train-native #17). Upstream's backward recomputes the logits GEMM of every chunk
// (lm_head_logits_matmul, 2 rows C V flops a chunk), although the forward leaves the last chunk's logits in the
// logits buffer (rs.non_block_activations().output, persistent; only the LM-head dispatches write it):
//   recompute     upstream.
//   reuse         (default) the backward walks the chunks last first and skips the GEMM of the last one. The buffer
//                 holds exactly what the backward's GEMM, unfused softcap and temperature scaling would write, as
//                 long as the GEMM reproduces the forward's (upstream's backward already reads the forward's
//                 logsumexp from scratch, which rests on the same premise). The chunks' input gradients are
//                 disjoint row ranges, so their order changes no bit. Not used where the order or the buffer
//                 matters: a trainable head (dW accumulates over the chunks in order: full fine-tuning, T10's tied
//                 head), distillation (the KD paths), softcap together with per-token temperatures (the backward
//                 needs the capped logits before the scaling, which the buffer no longer has).
//   forward_grad  the forward also runs the backward's per-chunk work: the cross-entropy backward in place with
//                 d_loss = 1 and the input-gradient GEMM into a fork buffer of rows x C (the dtype the backward's
//                 d_xF had last time); the backward copies it into d_xF and runs no GEMM. Exact only where the
//                 backward's d_loss is the constant 1 (SFT: fill_constant(1), no custom d_loss), the head is frozen
//                 and the input-gradient GEMM is BF16 in both phases (no FP8 LM head, whose transposed cache the
//                 backward primes); everywhere else the backward finds the facts different and recomputes, so a
//                 GRPO/DPO step pays the forward work for nothing (leave it off there). Costs rows x C x 2 bytes
//                 from the forward to the backward (8 MiB at 0.6B, 32 MiB at 8B for 4096 rows).
//                 Only inside a capture that is not one of the executor's own graphs (train_step_graphed's
//                 full-step capture, which holds the forward and its backward together), and the backward copies
//                 only when it runs in the same capture as the forward. A backward replayed from an executor graph
//                 runs none of this host code, so it repeats whatever its capture decided; an eager forward always
//                 leaves the last chunk's logits, which is what such a replay of reuse or recompute expects. Every
//                 other forward therefore gets reuse. The buffer is allocated by an eager backward only.
//
// T134, SUROGATE_FORK_LMHEAD_HEAD_DW=1 (default off; needs SUROGATE_FORK_LMHEAD_GRAD=forward_grad). forward_grad for a
// trainable head (full fine-tuning, T10's tied head): the forward also issues the head's weight-gradient GEMM of every
// chunk, in the forward's chunk order 0..n-1 with upstream's accumulate rule (d_weight_accumulate || chunk != 0), and
// the backward copies d_xF and runs no head GEMM at all (one of the head's four GEMM passes, the logits recompute, is
// gone). Upstream's backward walks the same chunks in the same order with the same calls, so dW gets the same
// sequence of accumulations; the head gradient's next writer is the embedding scatter at the end of the backward
// (tied head), after both. Two upstream facts would break it and are moved: GraphExecutor::execute_backward starts
// the micro-step (DslGradStore::start_micro_step: zero_all on micro-step 0) after the forward, and the backward's
// accumulate flag comes from that call. Under the switch the full-step capture starts micro-step 0 at the forward's
// entry instead (and the backward does not start it again); the forward takes the flag from the request's
// micro_step (non-streamed, non-block gradient: micro_step > 0, what the backward derives). Only where that is the
// whole story: train_step_graphed's full-step capture (forward_grad's condition), one GPU, gradients neither
// streamed nor offloaded (no cpu_training), not LoRA, not the forward-only debug capture. Once the forward has added
// its dW nothing can undo it, so every mismatch afterwards (another LM-head forward before the backward, a backward
// with another weight-gradient buffer, accumulate flag, capture or shape) throws std::logic_error instead of falling
// back to a recompute that would add dW twice.
//
// T108, SUROGATE_FORK_LMHEAD_SKIP_NOOP (train-native #19, default on). Two passes whose result nothing reads:
//   - temperature 1: the trainer uploads 1/t per token whenever rollouts carry temperatures, and every value is
//     exactly 1.0f at the default T = 1. The CUDA build uses --use_fast_math (flush to zero), so x * 1.0f is x for
//     every normal float and +-0 for a subnormal one; the BF16 round trip of a BF16 value is exact. Skipping the
//     pass therefore leaves BF16-subnormal logits that upstream flushed. Every reader of the buffer is FTZ
//     arithmetic too (cross-entropy forward and backward, logprob extraction), which flushes the same inputs, and
//     the cross-entropy backward writes no subnormal (an FTZ result rounds to a normal BF16 or 0), so the results
//     keep their bits: the three scale_logits_rows passes (forward, backward before and after the cross-entropy)
//     are dropped. The uploads record on the host whether all their values are 1.0f; the dispatch then runs with a null
//     inverse temperature. Only without softcap: with one, a null temperature fuses the softcap into the
//     cross-entropy (FP32, no BF16 rounding of the capped logits), which changes the results.
//   - the accuracy argmax: argmax_correct_kernel (or the argmax loop of the fused kernel) runs in every forward,
//     but CorrectCount reaches the host only in execute_eval's loss reduction (reduce_loss_on_completion); training
//     forwards (SFT, GRPO, DPO) skip it. Losses, gradients and logprobs are unchanged; so is the evaluation accuracy.
//
// T109, SUROGATE_FORK_LMHEAD_COMPACT=graph_safe (train-native #18, python-rl R21, default off). Upstream's row
// compaction (lmhead_drop_ignored_rows) reads n_valid back to the host with a stream synchronize, so SFT turns CUDA
// graphs off when it is on. Under a capture the compact path instead runs a row count fixed before the launch:
// train_step_graphed counts the valid targets of every micro-step on the host (they are in pinned host memory before
// the launch), rounds the largest count up to a granule and recaptures only when a step needs more rows than the
// graph was captured with (monotonic). The device keeps upstream's ordered compaction; slots past the real count
// point at an ignored row (target -100: loss untouched, zero gradient row) and their gathered hidden rows are zeroed
// (so an FP8 head's per-chunk amax does not see them). A capture without a plan (an executor-internal graph) uses
// all rows. Results are within tolerance of the uncompacted path (the GEMMs run with other M), as upstream's eager
// compaction is.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define SUROGATE_FORK_LMHEAD_HD __host__ __device__ __forceinline__
#else
#define SUROGATE_FORK_LMHEAD_HD inline
#endif

struct CUstream_st;  // cudaStream_t without the CUDA headers

namespace surogate_fork::lmhead {

// =====================================================================================================================
// T107: logits reuse and forward_grad
// =====================================================================================================================

enum class GradMode : int { Recompute = 0, Reuse = 1, ForwardGrad = 2 };

/// SUROGATE_FORK_LMHEAD_GRAD: unset or "reuse" -> Reuse; "recompute" -> Recompute (upstream); "forward_grad".
/// Any other value throws std::invalid_argument naming the variable. Read once per process.
GradMode grad_mode();
GradMode parse_grad_mode(const char* value);  // the parser grad_mode() uses (nullptr = unset)
const char* grad_mode_name(GradMode m);

/// Identifies the forward a backward pairs with. The hidden-state and weight pointers are left out on purpose:
/// the backward may read a persisted copy of xF at another address; upstream's contract is that the backward of an
/// LM-head op pairs with the latest LM-head forward (it reads that forward's logsumexp from scratch), and every
/// LM-head forward dispatch forgets what the buffer held before it writes.
struct Shape {
    const void* logits = nullptr;           ///< the logits buffer (registry key)
    const void* targets = nullptr;          ///< device targets [rows]
    long rows = 0;                          ///< B*T
    long compact_rows = -1;                 ///< rows after compaction, -1 when not compacted
    long chunk_rows = 0;                    ///< rows of one chunk
    int vocab = 0;
    int hidden = 0;
    float softcap = 0.0f;
    const float* inv_temperature = nullptr;  ///< as the dispatch sees it (after T108)
};

inline bool same_shape(const Shape& a, const Shape& b) {
    return a.logits == b.logits && a.targets == b.targets && a.rows == b.rows && a.compact_rows == b.compact_rows &&
           a.chunk_rows == b.chunk_rows && a.vocab == b.vocab && a.hidden == b.hidden && a.softcap == b.softcap &&
           a.inv_temperature == b.inv_temperature;
}

enum class Held : int { Nothing = 0, LastLogits = 1, Gradient = 2 };

struct Resident {
    Shape shape;
    Held held = Held::Nothing;
    long last_row0 = 0;        ///< first row of the chunk whose logits are held (compacted rows when compacted)
    long last_rows = 0;        ///< its row count
    void* gradient = nullptr;  ///< Held::Gradient: the forward's input gradient, [rows or compact_rows, hidden]
    int gradient_dtype = -1;   ///< its dtype tag (ETensorDType value)
    unsigned long long capture_id = 0;  ///< Held::Gradient: the capture the forward ran in (never 0 then)
    const void* weight_grad = nullptr;  ///< T134: the head gradient the forward added this micro-step's dW to
    bool weight_grad_accumulate = false;  ///< T134: the accumulate flag of the forward's chunk-0 dW GEMM
};

/// Process-wide record of what each logits buffer holds (one entry per buffer: one per trainer context).
/// forget(): an LM-head forward on `stream` is about to write the buffer (T134: see stale_head_dw).
void forget(const void* logits, CUstream_st* stream);
/// T134: what forget() does with a record whose forward added the head's dW. Inside the capture that recorded it
/// (`current_capture`, the capture the new forward records into) its backward is still owed, so a second forward
/// throws (a recompute would add dW twice). Once that capture is over (abandoned before its backward by a throw,
/// or a trainer rebuilt at the same address) nothing it recorded ever ran: the record is dropped (true here).
inline bool stale_head_dw(const Resident& r, unsigned long long current_capture) {
    return r.weight_grad && (r.capture_id == 0 || r.capture_id != current_capture);
}
void hold(const Resident& r);
/// Returns what the buffer holds for this backward and forgets it; held = Nothing unless the shapes agree.
Resident take(const Shape& backward_shape);

/// The dtype tag of the input gradient the backward of this logits buffer wrote last (-1: no backward yet).
int learned_dx_dtype(const void* logits);
void learn_dx_dtype(const void* logits, int dtype);

/// A fork-owned device buffer of at least `bytes` for the forward's input gradient, one per logits buffer. Grows
/// with cudaMalloc outside a capture; under a capture a buffer that is too small yields nullptr (no forward_grad
/// for that capture). Throws on a CUDA error.
void* gradient_buffer(const void* logits, std::size_t bytes, bool capturing);

/// Frees the gradient buffer of this logits buffer and every buffer it outgrew, and forgets the entry (its learned
/// dtype too). MultiGPUPyTrainer::main_loop calls it on every exit of a worker, before the run state frees the logits:
/// the clean one (after the device is synchronized), a peer's crash, and the worker's own exception before it is
/// rethrown (an out-of-memory error of a T93/T100 probe trainer), so a trainer built later (a T93/T100 probe, then
/// the real run) neither inherits the old entry at a reused address nor finds the card short by the buffers of the
/// trainers before it. It also forgets the row temporaries note_row_temporary recorded for these logits. No graph that addresses the
/// buffers launches again by then. Unknown or null pointer: nothing to do.
void release(const void* logits);

/// Called by the backward with d_xF's size: under forward_grad, allocates the gradient buffer outside a capture, so
/// a forward captured later (train_step_graphed captures after an eager warmup step) finds it.
void prepare_forward_grad(const void* logits, std::size_t bytes, bool capturing);

struct ForwardFacts {
    GradMode mode = GradMode::Reuse;
    bool training_forward = false;  ///< a request without the evaluation loss reduction
    bool logprobs = false;          ///< logprob extraction (no backward follows)
    bool distillation = false;      ///< KD (dense or candidate-only)
    bool temperature = false;       ///< per-token inverse temperatures in use
    bool softcap = false;           ///< softcap > 0
    bool fp8_head = false;          ///< the FP8 LM head may serve the GEMMs
    bool head_trainable = false;    ///< the head's weight has a gradient buffer
    bool dx_dtype_known = false;    ///< a backward of this buffer has run, so the gradient dtype is known
    bool outer_capture = false;     ///< the stream captures, and not into one of the executor's own graphs
    bool head_dw_ready = false;     ///< T134: a trainable head may take its dW in this forward (head_dw_ready())
};

enum class ForwardAction : int { Nothing = 0, HoldLogits = 1, ForwardGrad = 2 };

inline ForwardAction forward_action(const ForwardFacts& f) {
    if (f.mode == GradMode::Recompute || !f.training_forward || f.logprobs || f.distillation)
        return ForwardAction::Nothing;
    if (f.softcap && f.temperature) return ForwardAction::Nothing;  // the backward needs the capped, unscaled logits
    if (f.mode == GradMode::ForwardGrad && !f.temperature && !f.fp8_head && (!f.head_trainable || f.head_dw_ready) &&
        f.dx_dtype_known && f.outer_capture)
        return ForwardAction::ForwardGrad;
    return ForwardAction::HoldLogits;
}

struct BackwardFacts {
    bool distillation = false;
    bool head_gradient = false;  ///< the op writes d_weight
    bool dloss_is_one = false;   ///< d_loss was seeded with fill_constant(1) and there is no custom d_loss
    bool has_dx = false;         ///< the op writes d_xF
    int dx_dtype = -1;
    unsigned long long capture_id = 0;  ///< the capture the backward runs in (0: none)
    const void* d_weight = nullptr;     ///< T134: the head-gradient buffer the op writes (null: none)
    bool d_weight_accumulate = false;   ///< T134: upstream's d_weight_accumulate for this micro-step
};

struct BackwardPlan {
    bool copy_gradient = false;  ///< d_xF = the forward's gradient; no GEMM, no cross-entropy backward
    bool reuse_last = false;     ///< chunks last first, the last one without its logits GEMM
    const char* reason = "";     ///< why neither applies (for the one-time note)
    const char* fatal = nullptr;  ///< T134: the forward added dW and this backward cannot pair with it (throw)
};

inline BackwardPlan backward_plan(const BackwardFacts& f, const Resident& r) {
    BackwardPlan p;
    if (r.held == Held::Nothing) {
        p.reason = "the logits buffer holds nothing of this forward";
        return p;
    }
    if (r.weight_grad) {  // T134: the forward already added this micro-step's dW; a recompute would add it twice
        if (r.held != Held::Gradient || f.distillation || !f.head_gradient || !f.dloss_is_one)
            p.fatal = "the backward is not the plain SFT backward of a trainable head";
        else if (f.d_weight != r.weight_grad)
            p.fatal = "the backward writes another head-gradient buffer than the forward added dW to";
        else if (f.d_weight_accumulate != r.weight_grad_accumulate)
            p.fatal = "the backward's accumulate flag differs from the one the forward's dW used";
        else if (r.capture_id == 0 || f.capture_id != r.capture_id)
            p.fatal = "the backward runs in another capture than the forward that added dW";
        else if (f.has_dx && f.dx_dtype != r.gradient_dtype)
            p.fatal = "d_xF has another dtype than the forward's gradient";
        else
            p.copy_gradient = true;
        if (p.fatal) p.reason = p.fatal;
        return p;
    }
    if (f.distillation) {
        p.reason = "distillation";
        return p;
    }
    if (f.head_gradient) {
        p.reason = "the head is trainable (dW accumulates over the chunks in order)";
        return p;
    }
    if (r.held == Held::Gradient) {
        if (!f.dloss_is_one) {
            p.reason = "d_loss is not the constant 1 (custom or computed d_loss)";
        } else if (r.capture_id == 0 || f.capture_id != r.capture_id) {
            p.reason = "the forward computed its gradient in another capture than this backward's";
        } else if (f.has_dx && f.dx_dtype != r.gradient_dtype) {
            p.reason = "d_xF has another dtype than the forward's gradient";
        } else {
            p.copy_gradient = true;
        }
        return p;  // the forward overwrote the logits with their gradient: nothing to reuse
    }
    p.reuse_last = true;
    return p;
}

/// Chunk indices in backward order: 0..n-1 (upstream), or n-1 first then 0..n-2 when the last chunk is reused.
inline std::vector<int> chunk_order(int chunks, bool last_first) {
    std::vector<int> order;
    order.reserve(chunks > 0 ? static_cast<std::size_t>(chunks) : 0);
    if (chunks <= 0) return order;
    if (last_first) order.push_back(chunks - 1);
    for (int i = 0; i < chunks - (last_first ? 1 : 0); ++i)
        order.push_back(i);
    return order;
}

/// Chunk starts over `rows` compacted rows in chunks of `chunk_rows` (the last one may be short), same order rule.
inline std::vector<long> chunk_starts(long rows, long chunk_rows, bool last_first) {
    std::vector<long> starts;
    if (rows <= 0 || chunk_rows <= 0) return starts;
    const long n = (rows + chunk_rows - 1) / chunk_rows;
    for (int i : chunk_order(static_cast<int>(n), last_first))
        starts.push_back(static_cast<long>(i) * chunk_rows);
    return starts;
}

/// The backward hooks' per-chunk test (fused_lm_head_loss.cpp calls these; the host check runs the same ones): the
/// chunk whose logits the buffer holds is the last one, and with compaction the one that ends at the last valid row.
inline bool reused_chunk(const BackwardPlan& p, int chunk, int chunks) {
    return p.reuse_last && chunk == chunks - 1;
}
inline bool reused_compact_chunk(const BackwardPlan& p, long start, long rows, long n_valid) {
    return p.reuse_last && start + rows == n_valid;
}

/// One-time stderr notes, one per kind: the first reuse, the first forward-gradient copy (usually after a reuse on
/// the eager warmup step), the first fallback and its reason.
void note_backward(const BackwardPlan& plan, const Resident& held);

// =====================================================================================================================
// T134: the trainable head's dW in the forward
// =====================================================================================================================

/// SUROGATE_FORK_LMHEAD_HEAD_DW: unset or "0" -> false (upstream order); "1" -> true. Any other value throws
/// std::invalid_argument naming the variable; "1" also throws unless SUROGATE_FORK_LMHEAD_GRAD=forward_grad, and when
/// SUROGATE_FULLSTEP_GRAPH_MODE=fwd (a capture without the backward that would pair with the forward's dW). Read
/// once per process.
bool head_dw_in_forward();
bool parse_head_dw(const char* value, GradMode mode, const char* fullstep_graph_mode);

/// GraphExecutor::execute_forward: whether micro-step 0's DslGradStore::start_micro_step (zero_all) runs at the
/// forward's entry instead of the backward's.
struct EarlyStartFacts {
    bool enabled = false;          ///< head_dw_in_forward()
    bool outer_capture = false;    ///< the stream captures at the request level (train_step_graphed's full step)
    int micro_step = -1;
    bool training_forward = false;  ///< no evaluation loss reduction
    bool streaming_grads = false;   ///< DslGradStore::is_streaming_grads() (cpu_training)
    bool offloading_grads = false;  ///< DslGradStore::is_offloading()
    int world_size = 1;
    bool lora_only = false;         ///< the base weights (and the head) are frozen
};

inline bool start_micro_step_in_forward(const EarlyStartFacts& f) {
    return f.enabled && f.outer_capture && f.micro_step == 0 && f.training_forward && !f.streaming_grads &&
           !f.offloading_grads && f.world_size == 1 && !f.lora_only;
}

/// The record of early starts, keyed by the gradient store: micro-step 0 of `capture` was started by its forward.
void note_early_start(const void* grads, unsigned long long capture);
/// Any forward of that capture may add its head dW (micro-step 0 zeroed before it, later ones accumulate).
bool early_started(const void* grads, unsigned long long capture);
/// The backward of micro-step 0: true once per early start of `capture` (the caller then skips start_micro_step).
bool take_early_start(const void* grads, unsigned long long capture);

/// The forward's decision (pure): the head's dW joins forward_grad only with the switch, a trainable head, a known
/// micro-step and an early start of this capture.
inline bool head_dw_ready(bool enabled, bool head_trainable, int micro_step, bool started_early) {
    return enabled && head_trainable && micro_step >= 0 && started_early;
}
/// The accumulate flag of chunk `chunk`'s dW GEMM: upstream's d_weight_accumulate || chunk != 0, with the
/// micro-step's flag taken from the request (micro_step > 0) instead of the backward's mAccumulateTensors.
inline bool forward_dw_accumulate(int micro_step, int chunk) { return micro_step > 0 || chunk != 0; }

/// One-time note when the first forward adds a head dW.
void note_head_dw();

/// GraphExecutor::execute_forward (every forward request): true when micro-step 0's start_micro_step must run now,
/// at the forward's entry (the caller runs it there and nothing else); records it for the capture `stream` records
/// into. Reads the switch, so a bad value throws at the first forward. Defined in lmhead_dispatch.cpp.
bool start_micro_step_early(const void* grads,
                            int micro_step,
                            bool training_forward,
                            bool streaming_grads,
                            bool offloading_grads,
                            int world_size,
                            bool lora_only,
                            CUstream_st* stream);
/// GraphExecutor::execute_backward: true when this backward's micro-step was started by its forward (the caller
/// skips start_micro_step). Defined in lmhead_dispatch.cpp.
bool micro_step_started_early(const void* grads, int micro_step, CUstream_st* stream);

// =====================================================================================================================
// T108: passes that do nothing
// =====================================================================================================================

/// SUROGATE_FORK_LMHEAD_SKIP_NOOP: unset or "1" -> true; "0" -> false (upstream); any other value throws.
bool skip_noop_passes();
bool parse_skip_noop(const char* value);

inline bool all_unit(const float* values, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i)
        if (!(values[i] == 1.0f)) return false;  // NaN is not 1
    return true;
}

/// Called by the uploads of the inverse temperatures (dsl_model_execution.cpp): records whether the `count` values
/// written to `device` (from the host array `host_values`) are all exactly 1.0f.
void note_inv_temperature(const float* device, std::size_t count, const float* host_values);
/// True when [device, device + rows) lies inside a recorded upload whose values are all 1.0f.
bool unit_inv_temperature(const float* device, long rows);

/// Pure form of the decision (tested): skip only when enabled, uploaded as all ones, and without softcap.
inline bool drop_temperature(bool enabled, bool unit, float softcap) {
    return enabled && unit && !(softcap > 0.0f);
}

/// Nulls the executor's inverse-temperature member for one dispatch when the values are all 1 and there is no
/// softcap; restores it when the dispatch returns.
class InvTemperatureScope {
public:
    InvTemperatureScope(const float*& member, long rows, float softcap) : mMember(member), mSaved(member) {
        if (member && drop_temperature(skip_noop_passes(), unit_inv_temperature(member, rows), softcap))
            member = nullptr;
    }
    ~InvTemperatureScope() { mMember = mSaved; }
    InvTemperatureScope(const InvTemperatureScope&) = delete;
    InvTemperatureScope& operator=(const InvTemperatureScope&) = delete;

private:
    const float*& mMember;
    const float* mSaved;
};

/// Whether the forward computes the accuracy count: upstream's attribute, except in training forwards.
inline bool want_accuracy_for(bool enabled, bool attr, bool has_request, bool reduces_loss) {
    if (!attr) return false;
    if (!enabled || !has_request) return true;
    return reduces_loss;
}
inline bool want_accuracy(bool attr, bool has_request, bool reduces_loss) {
    return want_accuracy_for(skip_noop_passes(), attr, has_request, reduces_loss);
}

// =====================================================================================================================
// T109: row compaction under CUDA graphs
// =====================================================================================================================

/// SUROGATE_FORK_LMHEAD_COMPACT: unset or "off" -> false; "graph_safe" -> true; any other value throws.
bool graph_safe_compaction();
bool parse_compact(const char* value);
/// SUROGATE_FORK_LMHEAD_COMPACT_GRANULE (default 256, >= 1) and SUROGATE_FORK_LMHEAD_COMPACT_ROWS (default 0 = from
/// the data; > 0: a fixed row count, capped at B*T). Read once per process; invalid values throw.
long compact_granule();
long compact_fixed_rows();

inline long count_valid(const std::int32_t* targets, long n) {
    long c = 0;
    for (long i = 0; i < n; ++i)
        c += targets[i] != -100 ? 1 : 0;
    return c;
}

/// Rows a capture runs: the needed count rounded up to the granule, at least one granule, at most `rows`;
/// a fixed count wins when it is at least the needed count (else the needed count, rounded).
inline long compact_rows_for(long needed, long rows, long granule, long fixed) {
    if (granule < 1) granule = 1;
    long r = ((needed + granule - 1) / granule) * granule;
    if (r < granule) r = granule;
    if (fixed > 0 && fixed >= needed) r = fixed;
    if (r > rows) r = rows;
    if (r < 1) r = 1;
    return r;
}

/// The graph plan of one trainer context, keyed by its run state.
struct GraphRows {
    long rows = 0;                 ///< rows the next or current capture uses (0: none planned)
    int* overflow_host = nullptr;  ///< mapped pinned flag the pad kernel sets when a launch had more valid rows
    int* overflow_device = nullptr;
};

/// train_step_graphed, before its capture decision. Returns true when the captured graph must be recaptured because
/// this step needs more rows than it was captured with. Plans nothing and returns false without `compaction`
/// (lmhead_drop_ignored_rows), and a graph captured without the compacted head (0 captured rows: the head took the
/// full path, e.g. with an FP32 hidden state) runs every row and never recaptures. Throws std::runtime_error when the previous launch flagged
/// an overflow (a step had more valid rows than its graph; cannot happen while the host counts are right).
bool plan_graph_step(const void* run_state,
                     const std::int32_t* const* targets,
                     int micro_steps,
                     long rows,
                     bool captured,
                     bool compaction);

/// The same for train_step_graphed's per-micro-step pinned target tensors (anything with a Data member).
template <class TensorVector>
bool plan_graph_step_tensors(const void* run_state, const TensorVector& targets, int micro_steps, long rows, bool captured,
                             bool compaction) {
    if (!graph_safe_compaction() || !compaction) return false;
    std::vector<const std::int32_t*> host(static_cast<std::size_t>(micro_steps > 0 ? micro_steps : 0));
    for (int j = 0; j < micro_steps; ++j)
        host[static_cast<std::size_t>(j)] = reinterpret_cast<const std::int32_t*>(targets[static_cast<std::size_t>(j)].Data);
    return plan_graph_step(run_state, host.data(), micro_steps, rows, captured, compaction);
}

/// train_step_graphed, when it creates a context's full-step graph state: forgets the row plan of `run_state`, so a
/// trainer whose run state sits at the address of an earlier one (the recompute: auto probe trainer of T93 plans
/// every row) does not start from that trainer's row count. Keeps the overflow flag's allocation, clears the flag.
void reset_plan(const void* run_state);

/// Extra stack the warmup's one-time shrink must keep under graph_safe. The warmup ran the compacted head eagerly
/// with this step's largest valid count; a later capture may run up to `rows` rows without another warmup. Per row
/// the compacted backward holds the gathered hidden row (BF16), the compacted input gradient (FP32 at most) and three
/// 4-byte values (6 x hidden + 16 bytes) for all its rows at once, and per row of one chunk (at most `max_nano` rows,
/// B*T / LMHeadChunks) the V-sized temporaries the warmup's backward reported (note_row_temporary:
/// `chunk_row_bytes`, V x the logits' dtype for the softcap copy, V for the FP8 head's E5M2 dlogits). Only one chunk's
/// temporaries are alive at a time, so they count min(rows, max_nano) - min(needed, max_nano) rows. An upper bound of
/// the compacted backward's growth; 0 when `needed` is already `rows`.
inline std::size_t stack_margin_for(long needed, long rows, long hidden, std::size_t chunk_row_bytes = 0,
                                    long max_nano = 0) {
    if (needed >= rows || hidden <= 0) return 0;
    std::size_t margin = static_cast<std::size_t>(rows - needed) * (6u * static_cast<std::size_t>(hidden) + 16u);
    if (chunk_row_bytes > 0 && max_nano > 0) {
        const long grown = std::min(rows, max_nano) - std::min(needed, max_nano);
        if (grown > 0) margin += static_cast<std::size_t>(grown) * chunk_row_bytes;
    }
    return margin;
}

/// The V-sized per-row stack temporaries of the compacted backward (dispatch_fused_lm_head_loss_backward_compact).
enum class RowTemporary : int { SoftcapLogits = 0, Fp8Dlogits = 1 };
inline constexpr int kRowTemporaryKinds = 2;
/// Called by the compacted backward when it takes such a temporary of `bytes_per_row` per chunk row (chunks of at
/// most `max_nano` rows): recorded per logits buffer (the largest of each kind) under graph_safe only, for
/// stack_margin_bytes. release() forgets it.
void note_row_temporary(const void* logits, RowTemporary kind, std::size_t bytes_per_row, long max_nano);

/// The margin for this step's host targets: 0 unless graph_safe is on and `compaction` (lmhead_drop_ignored_rows).
/// `logits` (the run state's logits buffer) finds what the warmup's backward reported with note_row_temporary.
std::size_t stack_margin_bytes(const std::int32_t* const* targets, int micro_steps, long rows, long hidden,
                               bool compaction, const void* logits = nullptr);
template <class TensorVector>
std::size_t stack_margin_bytes_tensors(const TensorVector& targets, int micro_steps, long rows, long hidden,
                                       bool compaction, const void* logits = nullptr) {
    if (!graph_safe_compaction() || !compaction) return 0;
    std::vector<const std::int32_t*> host(static_cast<std::size_t>(micro_steps > 0 ? micro_steps : 0));
    for (int j = 0; j < micro_steps; ++j)
        host[static_cast<std::size_t>(j)] = reinterpret_cast<const std::int32_t*>(targets[static_cast<std::size_t>(j)].Data);
    return stack_margin_bytes(host.data(), micro_steps, rows, hidden, compaction, logits);
}

/// The dispatch under a capture: the rows to run (0 when the switch is off or nothing is capturing). Only a
/// training forward (no evaluation loss reduction) of a context that train_step_graphed planned gets the planned
/// rows; every other capture runs all rows.
GraphRows capture_rows(const void* run_state, bool capturing, bool training_forward, long rows);

/// Which compaction the forward used, keyed by the compaction index buffer, for its backward.
void note_padded(const void* valid_idx, bool padded);
bool padded(const void* valid_idx);

/// Device code (lmhead_passes.cu). pad: slots [n_valid, rows) of valid_idx get the first ignored row; sets
/// *overflow = 1 when n_valid > rows. zero: rows [n_valid, rows) of the gathered hidden rows [rows, C] become 0.
void pad_compact_indices(int* valid_idx,
                         const int* n_valid_dev,
                         const int* targets,
                         int all_rows,
                         int rows,
                         int* overflow,
                         CUstream_st* stream);
void zero_pad_rows_bf16(void* gathered, const int* n_valid_dev, int rows, int C, CUstream_st* stream);

/// The pad rule, shared by the kernel and the host check: slot i of `rows` holds the i-th valid row, or `first_ignored`.
SUROGATE_FORK_LMHEAD_HD int padded_slot(int i, int n_valid, const int* compact, int first_ignored) {
    return i < n_valid ? compact[i] : first_ignored;
}

}  // namespace surogate_fork::lmhead
