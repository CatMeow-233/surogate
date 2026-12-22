// GPU check and micro-benchmark of the fork's one-token NVFP4 GEMV for generic shapes (ledger T46,
// serve roadmap R2): linear_add, attn_input_proj and gdn_input_proj at one token on the shapes of
// Qwen3.5-9B (o 4096 x 4096, down 4096 x 12288, the 10240 x 4096 q|k|gate|v parent and the
// 12288 x 4096 qkv|z parent), plus one K that takes the eight-values-per-lane schedule and three
// shapes under 4096 rows (Qwen3.5-2B's down 2048 x 6144 and 8192 x 2048 qkv|z parent,
// Qwen3.5-0.8B's down 1024 x 3584). Under 4096 rows upstream's W4A4 route runs cuBLASLt rather
// than the 256-row CUTLASS tile; the switch moves those shapes too, so the bench times them.
//
//   sinfer_nvfp4_generic_gemv_fused_test          the checks below
//   sinfer_nvfp4_generic_gemv_fused_test bench    also times each op at one token
//
// Run it with SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED unset or 0 (upstream's W4A4 route: quantize
// plus the CUTLASS/cuBLASLt GEMM) and with it 1 (the fork GEMV); ctest registers both. Checks:
//
//   * every op against a float64 reference on sampled rows: the A16 tolerance of upstream's
//     test_nvfp4.cpp with the switch on (BF16 activations), its A4 tolerance with it off;
//   * with the switch on, the q|k|gate|v and qkv|z segments bit for bit equal to the rows of
//     `ops::linear` on the same weight (the same kernel, which `linear` already runs at one token);
//   * the workspace a plan reserves equals what its dispatch takes for linear_add and GDN (zero
//     with the switch on), and no guard byte around an output, the input or the weight moves.
//
// The bench captures 50 calls into a CUDA graph over enough weight copies to keep the 96 MB L2
// cold, replays it three times and prints the median per call with the weight bytes it streams:
//
//   BENCH op=<op> n=<rows> k=<k> route=<fork|upstream> us=<per call> gbps=<weight GB/s>
//
// fork/docs/performance.md says how to read it on the RTX 5090.

#include "api/ops/attn_input_proj.h"
#include "api/ops/gdn_input_proj.h"
#include "api/ops/linear.h"
#include "api/ops/linear_add.h"
#include "ops/nvfp4_device.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "surogate_fork/nvfp4_generic_gemv_fused.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace sinfer;
using namespace sinfer::test;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
constexpr ReductionCriterion kA16Tolerance{kBf16UnitRoundoff, kBf16UnitRoundoff, 2.0 * kBf16UnitRoundoff};
constexpr ReductionCriterion kA4Tolerance{0.16, kBf16UnitRoundoff, 0.16};

bool fused() { return surogate_fork::nvfp4_generic_gemv_fused_enabled(); }

std::vector<std::int32_t> sampled_rows(std::int32_t n) {
    std::vector<std::int32_t> rows;
    for (std::int32_t r : {0, 1, 31, 32, 127, 128, n / 3, n / 2, n - 129, n - 2, n - 1}) {
        if (r >= 0 && r < n && std::find(rows.begin(), rows.end(), r) == rows.end()) { rows.push_back(r); }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

std::vector<std::uint16_t> make_bf16(std::int32_t count, std::uint32_t seed, float step) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(count));
    for (std::int32_t i = 0; i < count; ++i) {
        std::uint32_t v = seed ^ (static_cast<std::uint32_t>(i) * 0x9e3779b9U);
        v ^= v >> 16;
        v *= 0x7feb352dU;
        v ^= v >> 15;
        out[static_cast<std::size_t>(i)] = f32_to_bf16(static_cast<float>(static_cast<int>(v & 0xffU) - 128) * step);
    }
    return out;
}

struct Fixture {
    quantized_weight::PackedWeight host;
    GuardedDeviceBuffer device;
    Weight weight;
    std::vector<std::uint16_t> x_host;
    GuardedDeviceBuffer x;
    std::vector<std::int32_t> rows;
    std::vector<float> rows_fp32;

    Fixture(std::int32_t n, std::int32_t k, std::uint32_t seed)
        : host(make(n, k, seed)), device(host.payload.size()), x_host(make_bf16(k, seed + 1U, 1.0F / 256.0F)),
          x(x_host.size() * sizeof(std::uint16_t)), rows(sampled_rows(n)) {
        device.copy_from_host(host.payload.data(), host.payload.size());
        weight = host.device_weight(device.data());
        x.copy_from_host(x_host.data(), x.bytes());
        rows_fp32 = quantized_weight::materialize_rows_fp32(host, rows);
    }

    static quantized_weight::PackedWeight make(std::int32_t n, std::int32_t k, std::uint32_t seed) {
        quantized_weight::PatternedWeightOptions options;
        options.weight_scale_divisor = 0.125F;
        options.input_scale_divisor  = 3.5F;
        return quantized_weight::make_patterned_weight(QType::NVFP4, n, k, seed, options);
    }

    /// W x on a sampled row, in float64 from the weight the stored words stand for.
    double reference(std::size_t sampled) const {
        const float* w = rows_fp32.data() + sampled * static_cast<std::size_t>(weight.k);
        double sum     = 0.0;
        for (std::int32_t c = 0; c < weight.k; ++c) {
            sum += static_cast<double>(w[c]) * static_cast<double>(bf16_to_f32(x_host[static_cast<std::size_t>(c)]));
        }
        return sum;
    }

    int verify_inputs(const std::string& label) {
        int failures = x.verify_guards(label + " input") + device.verify_guards(label + " weight");
        std::vector<std::uint8_t> payload(host.payload.size());
        device.copy_to_host(payload.data(), payload.size());
        if (payload != host.payload) {
            std::cerr << label << ": weight payload was modified\n";
            ++failures;
        }
        return failures;
    }
};

const ReductionCriterion& tolerance() { return fused() ? kA16Tolerance : kA4Tolerance; }
const char* route() { return fused() ? "fork" : "upstream"; }

int check_linear_add(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    Fixture f(n, k, seed);
    const std::string label = "linear_add [" + std::to_string(n) + "," + std::to_string(k) + "] T=1 " + route();
    const std::vector<std::uint16_t> initial = make_bf16(n, seed + 2U, 1.0F / 128.0F);
    GuardedDeviceBuffer residual(initial.size() * sizeof(std::uint16_t));
    residual.copy_from_host(initial.data(), residual.bytes());
    Tensor x(f.x.data(), DType::BF16, {k, 1});
    Tensor out(residual.data(), DType::BF16, {n, 1});
    const std::size_t capacity =
        ops::linear_add_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, 1);
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    ops::linear_add(x, f.weight, out, ops::LinearPolicy::AllowA4, workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), "linear_add");
    int failures = 0;
    if (workspace.peak_used() != capacity || (fused() && capacity != 0)) {
        std::cerr << label << ": workspace plan " << capacity << " against " << workspace.peak_used() << " taken\n";
        ++failures;
    }
    failures += residual.verify_guards(label);
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(n));
    residual.copy_to_host(bits.data(), residual.bytes());
    std::vector<double> got, want;
    for (std::size_t i = 0; i < f.rows.size(); ++i) {
        const auto r = static_cast<std::size_t>(f.rows[i]);
        got.push_back(bf16_to_f32(bits[r]));
        want.push_back(f.reference(i) + bf16_to_f32(initial[r]));
    }
    failures += verify_reduction(label, got, want, tolerance());
    return failures + f.verify_inputs(label);
}

using Project = std::function<void(const Tensor&, const Weight&, std::vector<Tensor>&, WorkspaceArena&, cudaStream_t)>;

/// One parent projected into `split` (rows in weight order) through `project`; with the switch on
/// the segments must equal `ops::linear` on the same parent bit for bit.
int check_segments(const char* op, std::int32_t n, std::int32_t k, const std::vector<std::int32_t>& split,
                   std::uint32_t seed, std::size_t capacity, bool exact_capacity, const Project& project) {
    Fixture f(n, k, seed);
    const std::string label = std::string(op) + " [" + std::to_string(n) + "," + std::to_string(k) + "] T=1 " + route();
    std::vector<GuardedDeviceBuffer> buffers;
    std::vector<Tensor> outputs;
    buffers.reserve(split.size());
    for (std::int32_t rows : split) {
        buffers.emplace_back(static_cast<std::size_t>(rows) * sizeof(std::uint16_t));
        buffers.back().fill(0);
    }
    for (std::size_t i = 0; i < split.size(); ++i) { outputs.push_back(Tensor(buffers[i].data(), DType::BF16, {split[i], 1})); }
    Tensor x(f.x.data(), DType::BF16, {k, 1});
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    project(x, f.weight, outputs, workspace, nullptr);
    cuda_check(cudaDeviceSynchronize(), op);
    int failures = 0;
    if (exact_capacity ? workspace.peak_used() != capacity : workspace.peak_used() > capacity) {
        std::cerr << label << ": workspace plan " << capacity << " against " << workspace.peak_used() << " taken\n";
        ++failures;
    }
    if (fused() && workspace.peak_used() != 0) {
        std::cerr << label << ": the fork GEMV took workspace\n";
        ++failures;
    }
    std::vector<std::uint16_t> bits;
    for (std::size_t i = 0; i < split.size(); ++i) {
        failures += buffers[i].verify_guards(label);
        std::vector<std::uint16_t> part(static_cast<std::size_t>(split[i]));
        buffers[i].copy_to_host(part.data(), buffers[i].bytes());
        bits.insert(bits.end(), part.begin(), part.end());
    }
    std::vector<double> got, want;
    for (std::size_t i = 0; i < f.rows.size(); ++i) {
        got.push_back(bf16_to_f32(bits[static_cast<std::size_t>(f.rows[i])]));
        want.push_back(f.reference(i));
    }
    failures += verify_reduction(label, got, want, tolerance());
    if (fused()) {
        GuardedDeviceBuffer packed(static_cast<std::size_t>(n) * sizeof(std::uint16_t));
        Tensor whole(packed.data(), DType::BF16, {n, 1});
        ops::linear(x, f.weight, whole, nullptr);
        cuda_check(cudaDeviceSynchronize(), "linear");
        std::vector<std::uint16_t> expected(static_cast<std::size_t>(n));
        packed.copy_to_host(expected.data(), packed.bytes());
        if (expected != bits) {
            std::cerr << label << ": segments differ from ops::linear on the same weight\n";
            ++failures;
        }
    }
    return failures + f.verify_inputs(label);
}

void project_gdn(const Tensor& x, const Weight& w, std::vector<Tensor>& out, WorkspaceArena& ws, cudaStream_t stream) {
    ops::gdn_input_proj(x, w, out[0], out[1], ops::LinearPolicy::AllowA4, ws, stream);
}

/// Weight order q, k, gate, v; the op takes them as q, gate, k, v.
void project_attn(const Tensor& x, const Weight& w, std::vector<Tensor>& out, WorkspaceArena& ws, cudaStream_t stream) {
    ops::attn_input_proj(x, w, out[0], out[2], out[1], out[3], ops::LinearPolicy::AllowA4, ws, stream);
}

int check_gdn(std::int32_t n, std::int32_t k, std::int32_t qkv_rows, std::uint32_t seed) {
    const std::size_t capacity =
        ops::gdn_input_proj_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, 1);
    return check_segments("gdn_input_proj", n, k, {qkv_rows, n - qkv_rows}, seed, capacity, true, project_gdn);
}

int check_attn(std::int32_t n, std::int32_t k, const std::vector<std::int32_t>& split, std::uint32_t seed) {
    // The attention plan reserves the generic W4A4 scratch whatever the route (upstream), so the
    // dispatch may take less than the plan.
    const std::size_t capacity =
        ops::attn_input_proj_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, 1);
    return check_segments("attn_input_proj", n, k, split, seed, capacity, false, project_attn);
}

// ---- bench ----

float median_graph_us(const std::function<void(int copy, cudaStream_t)>& call, int copies) {
    constexpr int kCalls = 50;
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    for (int c = 0; c < copies; ++c) { call(c, stream); } // warm every copy (cuBLASLt plans, first touch)
    cuda_check(cudaStreamSynchronize(stream), "warm-up");
    cudaGraph_t graph = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
    for (int i = 0; i < kCalls; ++i) { call(i % copies, stream); }
    cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cudaEvent_t begin = nullptr, end = nullptr;
    cuda_check(cudaEventCreate(&begin), "event");
    cuda_check(cudaEventCreate(&end), "event");
    cuda_check(cudaGraphLaunch(exec, stream), "graph warm-up");
    std::vector<float> runs;
    for (int r = 0; r < 3; ++r) {
        cuda_check(cudaEventRecord(begin, stream), "record");
        cuda_check(cudaGraphLaunch(exec, stream), "graph");
        cuda_check(cudaEventRecord(end, stream), "record");
        cuda_check(cudaEventSynchronize(end), "sync");
        float ms = 0.0F;
        cuda_check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
        runs.push_back(ms * 1000.0F / kCalls);
    }
    std::sort(runs.begin(), runs.end());
    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    return runs[1];
}

void bench(const char* op, std::int32_t n, std::int32_t k, const std::vector<std::int32_t>& split) {
    const quantized_weight::PackedWeight host = Fixture::make(n, k, 977U);
    constexpr std::size_t kColdBytes = 384u << 20; // four times the 5090's L2
    const int copies = static_cast<int>(std::max<std::size_t>(2, (kColdBytes + host.payload.size() - 1) / host.payload.size()));
    std::vector<GuardedDeviceBuffer> payloads;
    std::vector<Weight> weights;
    payloads.reserve(static_cast<std::size_t>(copies));
    for (int c = 0; c < copies; ++c) {
        payloads.emplace_back(host.payload.size());
        payloads.back().copy_from_host(host.payload.data(), host.payload.size());
        weights.push_back(host.device_weight(payloads.back().data()));
    }
    const std::vector<std::uint16_t> x_host = make_bf16(k, 978U, 1.0F / 256.0F);
    GuardedDeviceBuffer x_buffer(x_host.size() * sizeof(std::uint16_t));
    x_buffer.copy_from_host(x_host.data(), x_buffer.bytes());
    Tensor x(x_buffer.data(), DType::BF16, {k, 1});
    std::vector<GuardedDeviceBuffer> buffers;
    std::vector<Tensor> outputs;
    buffers.reserve(split.size());
    for (std::int32_t rows : split) { buffers.emplace_back(static_cast<std::size_t>(rows) * sizeof(std::uint16_t)); }
    for (std::size_t i = 0; i < split.size(); ++i) { outputs.push_back(Tensor(buffers[i].data(), DType::BF16, {split[i], 1})); }
    const std::string name(op);
    std::size_t capacity = 0;
    if (name == "linear_add") {
        capacity = ops::linear_add_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, 1);
    } else if (name == "gdn_input_proj") {
        capacity = ops::gdn_input_proj_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, 1);
    } else {
        capacity = ops::attn_input_proj_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, 1);
    }
    WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
    const float us = median_graph_us(
        [&](int copy, cudaStream_t stream) {
            const Weight& w = weights[static_cast<std::size_t>(copy)];
            if (name == "linear_add") {
                ops::linear_add(x, w, outputs[0], ops::LinearPolicy::AllowA4, workspace, stream);
            } else if (name == "gdn_input_proj") {
                project_gdn(x, w, outputs, workspace, stream);
            } else {
                project_attn(x, w, outputs, workspace, stream);
            }
        },
        copies);
    std::printf("BENCH op=%s n=%d k=%d route=%s us=%.2f gbps=%.1f workspace=%zu copies=%d\n", op, n, k, route(), us,
                static_cast<double>(host.payload.size()) / (us * 1e3), capacity, copies);
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (!nvfp4_device("fork NVFP4 generic GEMV")) { return 77; }
    std::printf("route %s (%s=%s)\n", route(), surogate_fork::kNvfp4GenericGemvFusedSwitch,
                std::getenv(surogate_fork::kNvfp4GenericGemvFusedSwitch) ? std::getenv(surogate_fork::kNvfp4GenericGemvFusedSwitch) : "unset");
    int failures = 0;
    failures += check_linear_add(4096, 4096, 911U);   // o (attention and GDN out)
    failures += check_linear_add(4096, 12288, 913U);  // down
    failures += check_linear_add(2048, 3840, 917U);   // a K of 3840: eight values per lane
    failures += check_gdn(12288, 4096, 8192, 919U);   // qkv | z
    failures += check_attn(10240, 4096, {4096, 1024, 4096, 1024}, 923U); // q | k | gate | v
    failures += check_linear_add(2048, 6144, 929U);   // 2B down: under 4096 rows, upstream's cuBLASLt
    failures += check_gdn(8192, 2048, 6144, 931U);    // 2B qkv | z
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        bench("linear_add", 4096, 4096, {4096});
        bench("linear_add", 4096, 12288, {4096});
        bench("gdn_input_proj", 12288, 4096, {8192, 4096});
        bench("attn_input_proj", 10240, 4096, {4096, 1024, 4096, 1024});
        bench("linear_add", 2048, 6144, {2048});
        bench("linear_add", 1024, 3584, {1024});
        bench("gdn_input_proj", 8192, 2048, {6144, 2048});
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " fork NVFP4 generic GEMV (" << route() << ")\n";
    return failures == 0 ? 0 : 1;
}
