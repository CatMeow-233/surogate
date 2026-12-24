// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host state of the LM-head pass planning (fork ledger T107, T108, T109, T134): environment switches, the per-buffer
// record of what a training forward left behind, the inverse-temperature upload record and the graph row plans.
// The decisions themselves are inline in surogate_fork/lmhead_passes.h.

#include "surogate_fork/lmhead_passes.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace surogate_fork::lmhead {

namespace {

[[noreturn]] void bad_value(const char* var, const char* value, const char* allowed) {
    throw std::invalid_argument(std::string(var) + "=" + value + ": expected " + allowed);
}

long parse_long(const char* var, long fallback, long min_value) {
    const char* v = std::getenv(var);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < min_value) bad_value(var, v, "an integer in range");
    return n;
}

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("lmhead_passes: ") + what + ": " + cudaGetErrorString(e));
}

struct BufferEntry {
    Resident resident;
    int dx_dtype = -1;
    void* buffer = nullptr;
    std::size_t buffer_bytes = 0;
    std::vector<void*> retired;  // kept alive until release(): a captured graph may still address them
};

struct Registry {
    std::mutex mu;
    std::unordered_map<const void*, BufferEntry> buffers;

    struct Upload {
        const float* device;
        std::size_t count;
        bool unit;
    };
    std::vector<Upload> uploads;

    struct Plan {
        GraphRows rows;
        long captured_rows = 0;
    };
    std::unordered_map<const void*, Plan> plans;
    std::unordered_map<const void*, bool> padded;

    struct EarlyStart {  // T134
        unsigned long long capture = 0;
        bool pending_backward = false;
    };
    std::unordered_map<const void*, EarlyStart> early;

    struct RowTemporaries {  // T109: V-sized per-row stack temporaries of the compacted backward, by kind
        std::size_t bytes[kRowTemporaryKinds] = {};
        long max_nano = 0;
    };
    std::unordered_map<const void*, RowTemporaries> row_temporaries;
};

Registry& registry() {
    static Registry* r = new Registry();  // never destroyed: trainer threads may outlive static destruction
    return *r;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- T107

GradMode parse_grad_mode(const char* value) {
    if (!value || !*value || std::strcmp(value, "reuse") == 0) return GradMode::Reuse;
    if (std::strcmp(value, "recompute") == 0) return GradMode::Recompute;
    if (std::strcmp(value, "forward_grad") == 0) return GradMode::ForwardGrad;
    bad_value("SUROGATE_FORK_LMHEAD_GRAD", value, "reuse, recompute or forward_grad");
}

GradMode grad_mode() {
    static const GradMode m = parse_grad_mode(std::getenv("SUROGATE_FORK_LMHEAD_GRAD"));
    return m;
}

const char* grad_mode_name(GradMode m) {
    switch (m) {
        case GradMode::Recompute: return "recompute";
        case GradMode::Reuse: return "reuse";
        case GradMode::ForwardGrad: return "forward_grad";
    }
    return "?";
}

void forget(const void* logits, cudaStream_t stream) {
    if (!logits) return;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.buffers.find(logits);
    if (it == r.buffers.end()) return;
    const Resident& held = it->second.resident;
    if (held.weight_grad) {
        // T134: a forward that added the head's dW pairs with exactly one backward of its capture; dropping it
        // there would let the next backward recompute and add dW a second time.
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        unsigned long long id = 0;
        cuda_check(cudaStreamGetCaptureInfo(stream, &status, &id), "cudaStreamGetCaptureInfo");
        const unsigned long long current = status == cudaStreamCaptureStatusActive ? id : 0;
        if (!stale_head_dw(held, current))
            throw std::logic_error("SUROGATE_FORK_LMHEAD_HEAD_DW=1: another LM-head forward ran before the backward "
                                   "of the forward that added the head's weight gradient");
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr,
                         "[fork lmhead] SUROGATE_FORK_LMHEAD_HEAD_DW=1: dropped the record of a captured forward "
                         "whose capture ended before its backward (nothing it recorded ran)\n");
    }
    it->second.resident = Resident{};
}

void hold(const Resident& res) {
    if (!res.shape.logits) return;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.buffers[res.shape.logits].resident = res;
}

Resident take(const Shape& s) {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.buffers.find(s.logits);
    if (it == r.buffers.end()) return Resident{};
    Resident out = it->second.resident;
    it->second.resident = Resident{};
    if (out.weight_grad && !same_shape(out.shape, s))  // T134: the dW is in the gradient already
        throw std::logic_error("SUROGATE_FORK_LMHEAD_HEAD_DW=1: the LM-head backward has another shape than the "
                               "forward that added the head's weight gradient");
    if (out.held == Held::Nothing || !same_shape(out.shape, s)) return Resident{};
    return out;
}

int learned_dx_dtype(const void* logits) {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.buffers.find(logits);
    return it == r.buffers.end() ? -1 : it->second.dx_dtype;
}

void learn_dx_dtype(const void* logits, int dtype) {
    if (!logits) return;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.buffers[logits].dx_dtype = dtype;
}

void* gradient_buffer(const void* logits, std::size_t bytes, bool capturing) {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    BufferEntry& e = r.buffers[logits];
    if (bytes <= e.buffer_bytes) return e.buffer;
    if (capturing) return nullptr;  // no allocation inside a capture
    void* p = nullptr;
    cuda_check(cudaMalloc(&p, bytes), "cudaMalloc of the forward-gradient buffer");
    if (e.buffer) e.retired.push_back(e.buffer);
    e.buffer = p;
    e.buffer_bytes = bytes;
    return p;
}

void release(const void* logits) {
    if (!logits) return;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.row_temporaries.erase(logits);
    auto it = r.buffers.find(logits);
    if (it == r.buffers.end()) return;
    if (it->second.buffer) (void)cudaFree(it->second.buffer);
    for (void* p : it->second.retired) (void)cudaFree(p);
    r.buffers.erase(it);
}

void prepare_forward_grad(const void* logits, std::size_t bytes, bool capturing) {
    if (grad_mode() == GradMode::ForwardGrad && logits && bytes > 0) (void)gradient_buffer(logits, bytes, capturing);
}

void note_backward(const BackwardPlan& plan, const Resident& held) {
    // One flag per kind: under forward_grad the eager warmup step reuses and the captured steps copy, and the card
    // rows look for the copy line.
    static std::atomic<bool> said_reuse{false};
    static std::atomic<bool> said_copy{false};
    static std::atomic<bool> said_fallback{false};
    const GradMode m = grad_mode();
    if (m == GradMode::Recompute) return;
    if (plan.copy_gradient) {
        if (!said_copy.exchange(true))
            std::fprintf(stderr,
                         "[fork lmhead] SUROGATE_FORK_LMHEAD_GRAD=%s: the backward copies the input gradient the "
                         "forward computed\n",
                         grad_mode_name(m));
    } else if (plan.reuse_last) {
        if (!said_reuse.exchange(true))
            std::fprintf(stderr,
                         "[fork lmhead] SUROGATE_FORK_LMHEAD_GRAD=%s: the backward reuses the logits of the last "
                         "forward chunk\n",
                         grad_mode_name(m));
    } else if (held.held != Held::Nothing && !said_fallback.exchange(true)) {
        std::fprintf(stderr,
                     "[fork lmhead] SUROGATE_FORK_LMHEAD_GRAD=%s: the backward recomputes (%s)\n",
                     grad_mode_name(m),
                     plan.reason);
    }
}

// ---------------------------------------------------------------------------------------------------------- T134

bool parse_head_dw(const char* value, GradMode mode, const char* fullstep_graph_mode) {
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") != 0) bad_value("SUROGATE_FORK_LMHEAD_HEAD_DW", value, "0 or 1");
    if (mode != GradMode::ForwardGrad)
        throw std::invalid_argument(std::string("SUROGATE_FORK_LMHEAD_HEAD_DW=1 needs SUROGATE_FORK_LMHEAD_GRAD=") +
                                    "forward_grad (it is " + grad_mode_name(mode) + ")");
    if (fullstep_graph_mode && std::strcmp(fullstep_graph_mode, "fwd") == 0)
        throw std::invalid_argument("SUROGATE_FORK_LMHEAD_HEAD_DW=1: SUROGATE_FULLSTEP_GRAPH_MODE=fwd captures no "
                                    "backward to pair with the forward's weight gradient");
    return true;
}

bool head_dw_in_forward() {
    static const bool on = parse_head_dw(std::getenv("SUROGATE_FORK_LMHEAD_HEAD_DW"), grad_mode(),
                                         std::getenv("SUROGATE_FULLSTEP_GRAPH_MODE"));
    return on;
}

void note_early_start(const void* grads, unsigned long long capture) {
    if (!grads || capture == 0) return;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.early[grads] = {capture, true};
}

bool early_started(const void* grads, unsigned long long capture) {
    if (!grads || capture == 0) return false;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.early.find(grads);
    return it != r.early.end() && it->second.capture == capture;
}

bool take_early_start(const void* grads, unsigned long long capture) {
    if (!grads || capture == 0) return false;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.early.find(grads);
    if (it == r.early.end() || it->second.capture != capture || !it->second.pending_backward) return false;
    it->second.pending_backward = false;
    return true;
}

void note_head_dw() {
    static std::atomic<bool> said{false};
    if (!said.exchange(true))
        std::fprintf(stderr,
                     "[fork lmhead] SUROGATE_FORK_LMHEAD_HEAD_DW=1: the forward adds the trainable head's weight "
                     "gradient (micro-step 0 starts at the forward's entry)\n");
}

// ---------------------------------------------------------------------------------------------------------- T108

bool parse_skip_noop(const char* value) {
    if (!value || !*value || std::strcmp(value, "1") == 0) return true;
    if (std::strcmp(value, "0") == 0) return false;
    bad_value("SUROGATE_FORK_LMHEAD_SKIP_NOOP", value, "1 or 0");
}

bool skip_noop_passes() {
    static const bool on = parse_skip_noop(std::getenv("SUROGATE_FORK_LMHEAD_SKIP_NOOP"));
    return on;
}

void note_inv_temperature(const float* device, std::size_t count, const float* host_values) {
    if (!device || count == 0) return;
    const bool unit = host_values && all_unit(host_values, count);
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    const float* end = device + count;
    // The new values replace whatever an earlier upload recorded for any overlapping range.
    r.uploads.erase(std::remove_if(r.uploads.begin(),
                                   r.uploads.end(),
                                   [&](const Registry::Upload& u) { return u.device < end && device < u.device + u.count; }),
                    r.uploads.end());
    r.uploads.push_back({device, count, unit});
}

bool unit_inv_temperature(const float* device, long rows) {
    if (!device || rows <= 0) return false;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    for (const auto& u : r.uploads) {
        if (u.device <= device && device + rows <= u.device + u.count) return u.unit;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------------------- T109

bool parse_compact(const char* value) {
    if (!value || !*value || std::strcmp(value, "off") == 0) return false;
    if (std::strcmp(value, "graph_safe") == 0) return true;
    bad_value("SUROGATE_FORK_LMHEAD_COMPACT", value, "off or graph_safe");
}

bool graph_safe_compaction() {
    static const bool on = parse_compact(std::getenv("SUROGATE_FORK_LMHEAD_COMPACT"));
    return on;
}

long compact_granule() {
    static const long g = parse_long("SUROGATE_FORK_LMHEAD_COMPACT_GRANULE", 256, 1);
    return g;
}

long compact_fixed_rows() {
    static const long f = parse_long("SUROGATE_FORK_LMHEAD_COMPACT_ROWS", 0, 0);
    return f;
}

bool plan_graph_step(const void* run_state,
                     const std::int32_t* const* targets,
                     int micro_steps,
                     long rows,
                     bool captured,
                     bool compaction) {
    if (!graph_safe_compaction() || !compaction) return false;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    Registry::Plan& p = r.plans[run_state];
    if (!p.rows.overflow_host) {
        void* host = nullptr;
        cuda_check(cudaHostAlloc(&host, sizeof(int), cudaHostAllocMapped), "cudaHostAlloc of the overflow flag");
        void* dev = nullptr;
        cuda_check(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer of the overflow flag");
        p.rows.overflow_host = static_cast<int*>(host);
        p.rows.overflow_device = static_cast<int*>(dev);
        *p.rows.overflow_host = 0;
    }
    if (*p.rows.overflow_host) {
        throw std::runtime_error(
            "SUROGATE_FORK_LMHEAD_COMPACT=graph_safe: a launch had more valid LM-head rows than its graph was "
            "captured with (the host count of the targets disagreed with the device); the step's loss and "
            "gradients are wrong. Rerun with SUROGATE_FORK_LMHEAD_COMPACT=off.");
    }
    long needed = 0;
    for (int j = 0; j < micro_steps; ++j)
        if (targets[j]) needed = std::max(needed, count_valid(targets[j], rows));
    const long want = compact_rows_for(needed, rows, compact_granule(), compact_fixed_rows());
    const bool recapture = captured && p.captured_rows > 0 && want > p.captured_rows;
    if (captured && !recapture) return false;
    p.rows.rows = std::max(p.rows.rows, want);
    if (recapture) p.captured_rows = 0;
    std::fprintf(stderr,
                 "[fork lmhead] SUROGATE_FORK_LMHEAD_COMPACT=graph_safe: %s with %ld of %ld LM-head rows (this "
                 "step's largest valid count %ld)\n",
                 recapture ? "recapture" : "capture",
                 p.rows.rows,
                 rows,
                 needed);
    return recapture;
}

void reset_plan(const void* run_state) {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.plans.find(run_state);
    if (it == r.plans.end()) return;
    it->second.rows.rows = 0;
    it->second.captured_rows = 0;
    if (it->second.rows.overflow_host) *it->second.rows.overflow_host = 0;
}

void note_row_temporary(const void* logits, RowTemporary kind, std::size_t bytes_per_row, long max_nano) {
    if (!logits || !graph_safe_compaction()) return;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto& t = r.row_temporaries[logits];
    auto& b = t.bytes[static_cast<int>(kind)];
    b = std::max(b, bytes_per_row);
    t.max_nano = std::max(t.max_nano, max_nano);
}

std::size_t stack_margin_bytes(const std::int32_t* const* targets, int micro_steps, long rows, long hidden,
                               bool compaction, const void* logits) {
    if (!graph_safe_compaction() || !compaction) return 0;
    long needed = 0;
    for (int j = 0; j < micro_steps; ++j)
        if (targets[j]) needed = std::max(needed, count_valid(targets[j], rows));
    std::size_t chunk_row_bytes = 0;
    long max_nano = 0;
    if (logits) {
        auto& r = registry();
        std::lock_guard<std::mutex> lock(r.mu);
        auto it = r.row_temporaries.find(logits);
        if (it != r.row_temporaries.end()) {
            for (std::size_t b : it->second.bytes) chunk_row_bytes += b;
            max_nano = it->second.max_nano;
        }
    }
    const std::size_t margin = stack_margin_for(needed, rows, hidden, chunk_row_bytes, max_nano);
    if (margin > 0) {
        std::fprintf(stderr,
                     "[fork lmhead] SUROGATE_FORK_LMHEAD_COMPACT=graph_safe: the stack keeps %zu MiB more after the "
                     "warmup (later captures may run %ld of %ld LM-head rows; the warmup ran %ld)\n",
                     (margin + (1u << 20) - 1) >> 20,
                     rows,
                     rows,
                     needed);
    }
    return margin;
}

GraphRows capture_rows(const void* run_state, bool capturing, bool training_forward, long rows) {
    GraphRows out;
    if (!capturing || !graph_safe_compaction()) return out;
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.plans.find(run_state);
    if (!training_forward || it == r.plans.end() || it->second.rows.rows <= 0) {
        // No plan checks this launch (an evaluation, an executor-internal capture): every row, which cannot overflow.
        out.rows = rows;
        return out;
    }
    out = it->second.rows;
    out.rows = std::min(out.rows, rows);
    it->second.captured_rows = std::max(it->second.captured_rows, out.rows);
    return out;
}

void note_padded(const void* valid_idx, bool is_padded) {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.padded[valid_idx] = is_padded;
}

bool padded(const void* valid_idx) {
    auto& r = registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.padded.find(valid_idx);
    return it != r.padded.end() && it->second;
}

}  // namespace surogate_fork::lmhead
