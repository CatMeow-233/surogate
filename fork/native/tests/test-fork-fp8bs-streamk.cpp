// GPU cases for the stream-K twin of the sm_12x block-scaled FP8 GEMM's 128-token tile (ledger T141).
//
// With SUROGATE_FORK_SERVE_FP8BS_STREAMK set (ctest runs this binary with 0, 1 and force), every case runs
// ops::linear and ops::linear_add on a block-scaled FP8 weight of a Qwen3-8B prompt shape, twice eagerly and once as
// a replayed CUDA graph. A captured call keeps upstream's persistent kernel (the hook declines under capture), so the
// graph gives upstream's bits and the eager runs the twin's wherever surogate_fork/fp8bs_streamk.h takes the shape:
//   - the two eager runs are equal bit for bit (deterministic reduction);
//   - where the rule does not take the shape (switch 0, fewer than 512 tokens, whole waves, the heuristic's
//     data-parallel shapes), eager and graph are equal bit for bit;
//   - where it does, they may differ only by the FP32 reassociation of split tiles: every BF16 output within two
//     units in the last place of the larger of the two, and the error against a float64 reference on 4096 sampled
//     outputs (the activations quantised per token per 128 as the engine does) within upstream's test tolerance and
//     at most 1% above the graph's.
// Prints the mismatch count and share per case. Exit 77 without a CUDA device or the sm_12x kernel.
//
// With --bench it also times each case's eager ops::linear (20 launches between CUDA events, after 3 warm-up
// launches) and prints `BENCH <case> T=<tokens> n=<rows> k=<k> mode=<switch> split=<0|1> eager_us=<mean>`: run it once
// with the switch at 0 and once at 1 or force and compare eager_us per case (fork/card/experiments.toml T141-gemm-*).
// fork/native/cmake/fork_native.cmake builds it as sinfer_fp8bs_streamk_test beside sinfer_linear_fp8_block_test.

#include "api/ops/linear.h"
#include "api/ops/linear_add.h"
#include "ops/linear/fp8_block/fp8_block.h"
#include "ops/linear/fp8_block/fp8_block_sm120_gemm.h"
#include "surogate_fork/fp8bs_streamk.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                                                 \
    do {                                                                                                 \
        const cudaError_t status_ = (call);                                                              \
        if (status_ != cudaSuccess) {                                                                    \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(status_), __FILE__, __LINE__); \
            std::exit(2);                                                                                \
        }                                                                                                \
    } while (0)

namespace {
using namespace sinfer;
namespace sk = surogate_fork::fp8bs_streamk;

float e4m3_to_float(std::uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return static_cast<float>(v);
}
std::uint8_t float_to_e4m3(float value) { return __nv_fp8_e4m3(value).__x; }

float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &word, sizeof f);
    return f;
}

// One unit in the last place of a BF16 value of magnitude |v| (8 significant bits).
double bf16_ulp(double v) {
    const double a = std::fabs(v);
    if (a < 1e-30) { return 1e-30; }
    return std::ldexp(1.0, std::ilogb(a) - 7);
}

struct Case {
    const char* name;
    std::int32_t rows, k, tokens;
};

struct Outcome {
    std::size_t mismatches = 0;
    bool ok = true;
};

// Compares the eager result `got` with the graph's `want` under the rule.
Outcome compare(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& want, bool split) {
    Outcome o;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] == want[i]) { continue; }
        ++o.mismatches;
        const double a = bf16_value(got[i]), b = bf16_value(want[i]);
        if (!split || !std::isfinite(a) || !std::isfinite(b) ||
            std::fabs(a - b) > 2.0 * bf16_ulp(std::max(std::fabs(a), std::fabs(b)))) {
            o.ok = false;
        }
    }
    return o;
}

// One stream for every case: the twin keeps one workspace a stream (at most kMaxStreams of them).
int run(const Case& c, sk::Mode mode, int sms, bool bench, cudaStream_t stream) {
    std::mt19937 rng(static_cast<unsigned>(4321 + c.rows + 7 * c.k + 13 * c.tokens));
    std::uniform_real_distribution<float> uw(-1.0f, 1.0f), us(0.5f, 2.0f), ux(-3.0f, 3.0f), ur(-0.1f, 0.1f);
    const std::int32_t kb = c.k / 128;
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(c.rows) * c.k);
    std::vector<float> scales(static_cast<std::size_t>(c.rows / 128) * kb);
    std::vector<__nv_bfloat16> hx(static_cast<std::size_t>(c.k) * c.tokens);
    for (auto& v : codes) { v = float_to_e4m3(uw(rng)); }
    for (auto& v : scales) { v = us(rng) * 0.01f; }
    for (auto& v : hx) { v = __float2bfloat16(ux(rng)); }

    const std::size_t scale_off = (codes.size() + 255) / 256 * 256;
    void* d_payload = nullptr;
    CHECK_CUDA(cudaMalloc(&d_payload, scale_off + scales.size() * 4));
    CHECK_CUDA(cudaMemcpy(d_payload, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(static_cast<std::uint8_t*>(d_payload) + scale_off, scales.data(), scales.size() * 4,
                          cudaMemcpyHostToDevice));
    Weight w{};
    w.payload = d_payload; w.payload_bytes = scale_off + scales.size() * 4; w.qtype = QType::FP8_E4M3FN_BLK128_F32S;
    w.layout = QuantLayout::Fp8Block128; w.group_size = 128; w.group = 128; w.ndim = 2;
    w.qdata = d_payload; w.scales = static_cast<std::uint8_t*>(d_payload) + scale_off; w.scale_dtype = DType::FP32;
    w.scale_ne[0] = 128; w.scale_ne[1] = 128;
    w.n = c.rows; w.k = c.k; w.shape[0] = c.rows; w.shape[1] = c.k; w.padded_shape[0] = c.rows; w.padded_shape[1] = c.k;

    const std::size_t out_elems = static_cast<std::size_t>(c.rows) * c.tokens;
    __nv_bfloat16 *d_x = nullptr, *d_out = nullptr, *d_res = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, hx.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_out, out_elems * 2));
    CHECK_CUDA(cudaMalloc(&d_res, out_elems * 2));
    CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> res0(out_elems);
    for (auto& v : res0) { v = __float2bfloat16(ur(rng)); }
    Tensor xt(d_x, DType::BF16, {c.k, c.tokens});
    Tensor out(d_out, DType::BF16, {c.rows, c.tokens});
    Tensor res(d_res, DType::BF16, {c.rows, c.tokens});
    WorkspaceArena workspace(std::max(std::size_t{256}, ops::detail::fp8_block::workspace_bytes(c.k, c.tokens)));

    const auto download = [&](const void* p) {
        std::vector<std::uint16_t> v(out_elems);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(v.data(), p, out_elems * 2, cudaMemcpyDeviceToHost));
        return v;
    };
    const auto reset_residual = [&] {
        CHECK_CUDA(cudaMemcpyAsync(d_res, res0.data(), out_elems * 2, cudaMemcpyHostToDevice, stream));
    };
    const auto linear = [&] { ops::linear(xt, w, out, ops::LinearPolicy::A16Only, workspace, stream); };
    const auto linear_add = [&] { ops::linear_add(xt, w, res, workspace, stream); };

    // Eager twice, then the graph (upstream's kernel: the hook declines under capture).
    linear();
    const std::vector<std::uint16_t> eager1 = download(d_out);
    linear();
    const std::vector<std::uint16_t> eager2 = download(d_out);
    reset_residual();
    linear_add();
    const std::vector<std::uint16_t> add1 = download(d_res);
    reset_residual();
    linear_add();
    const std::vector<std::uint16_t> add2 = download(d_res);

    std::vector<std::uint16_t> graph_out, graph_add;
    for (int which = 0; which < 2; ++which) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        if (which == 1) { reset_residual(); CHECK_CUDA(cudaStreamSynchronize(stream)); }
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        which == 0 ? linear() : linear_add();
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        if (which == 1) { reset_residual(); }
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        (which == 0 ? graph_out : graph_add) = download(which == 0 ? d_out : d_res);
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));
    }

    const bool split = sk::takes_shape(mode, c.tokens, c.rows, c.k, sms);
    if (bench) {
        for (int i = 0; i < 3; ++i) { linear(); }
        cudaEvent_t start, stop;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
        constexpr int kLaunches = 20;
        CHECK_CUDA(cudaEventRecord(start, stream));
        for (int i = 0; i < kLaunches; ++i) { linear(); }
        CHECK_CUDA(cudaEventRecord(stop, stream));
        CHECK_CUDA(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
        std::printf("BENCH %s T=%d n=%d k=%d mode=%s split=%d eager_us=%.1f\n", c.name, c.tokens, c.rows, c.k,
                    sk::name(mode), split ? 1 : 0, 1000.0 * ms / kLaunches);
        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
    }
    bool ok = eager1 == eager2 && add1 == add2;
    const Outcome o_out = compare(eager1, graph_out, split);
    const Outcome o_add = compare(add1, graph_add, split);
    ok &= o_out.ok && o_add.ok;

    // float64 reference on sampled outputs, the activations quantised per token per 128 as the engine does.
    std::uniform_int_distribution<std::int32_t> pick_row(0, c.rows - 1), pick_token(0, c.tokens - 1);
    double err_eager = 0.0, err_graph = 0.0, norm = 0.0;
    std::vector<double> xq(c.k);
    for (int s = 0; s < 4096; ++s) {
        const std::int32_t r = pick_row(rng), t = pick_token(rng);
        for (std::int32_t b = 0; b < kb; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) {
                amax = std::fmax(amax, std::fabs(__bfloat162float(hx[static_cast<std::size_t>(t) * c.k + b * 128 + i])));
            }
            const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
            for (int i = 0; i < 128; ++i) {
                const float xv = __bfloat162float(hx[static_cast<std::size_t>(t) * c.k + b * 128 + i]);
                xq[b * 128 + i] = static_cast<double>(e4m3_to_float(float_to_e4m3(xv / scale))) * scale;
            }
        }
        double acc = 0.0;
        for (std::int32_t b = 0; b < kb; ++b) {
            double part = 0.0;
            for (int i = 0; i < 128; ++i) {
                part += static_cast<double>(e4m3_to_float(codes[static_cast<std::size_t>(r) * c.k + b * 128 + i])) *
                        xq[b * 128 + i];
            }
            acc += part * scales[static_cast<std::size_t>(r / 128) * kb + b];
        }
        const std::size_t at = static_cast<std::size_t>(t) * c.rows + r;
        err_eager += (bf16_value(eager1[at]) - acc) * (bf16_value(eager1[at]) - acc);
        err_graph += (bf16_value(graph_out[at]) - acc) * (bf16_value(graph_out[at]) - acc);
        norm += acc * acc;
    }
    const double rel_eager = std::sqrt(err_eager / std::fmax(norm, 1e-30));
    const double rel_graph = std::sqrt(err_graph / std::fmax(norm, 1e-30));
    ok &= rel_eager <= 6e-3 && rel_eager <= 1.01 * rel_graph + 1e-9;

    std::printf("  %-14s [%5d, %5d] T=%-5d %-5s tiles=%-6lld mismatches out %zu (%.4f%%) add %zu  rel_l2 eager %.3e "
                "graph %.3e  %s\n",
                c.name, c.rows, c.k, c.tokens, split ? "split" : "dp",
                static_cast<long long>(sk::wide_tiles(c.tokens, c.rows)), o_out.mismatches,
                100.0 * static_cast<double>(o_out.mismatches) / static_cast<double>(out_elems), o_add.mismatches,
                rel_eager, rel_graph, ok ? "ok" : "FAIL");
    CHECK_CUDA(cudaFree(d_payload));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out));
    CHECK_CUDA(cudaFree(d_res));
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("fp8bs streamk: no CUDA device, skipped\n");
        return 77;
    }
    if (!ops::detail::fp8_block::sm120_gemm_available()) {
        std::printf("fp8bs streamk: no sm_12x block-scaled FP8 kernel on this device, skipped\n");
        return 77;
    }
    const char* raw = std::getenv(sk::kSwitch);
    const sk::Mode mode = sk::parse(raw);
    if (mode == sk::Mode::Invalid) {
        std::printf("fp8bs streamk: %s=%s is not a value the engine accepts\n", sk::kSwitch, raw);
        return 1;
    }
    int device = 0, sms = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    std::printf("fp8bs streamk: %s=%s (%s), %d SMs\n", sk::kSwitch, raw != nullptr ? raw : "", sk::name(mode), sms);
    // Qwen3-8B prompt GEMMs (o, down, qkv, gate_up), a whole wave on 170 SMs, and a round below the threshold.
    const Case cases[] = {
        {"8b-o-2048", 4096, 4096, 2048},      {"8b-down-2048", 4096, 12288, 2048}, {"8b-qkv-1024", 6144, 4096, 1024},
        {"8b-o-4096", 4096, 4096, 4096},      {"8b-qkv-2048", 6144, 4096, 2048},   {"8b-gate_up-2048", 24576, 4096, 2048},
        {"8b-gate_up-4096", 24576, 4096, 4096}, {"8b-down-4096", 4096, 12288, 4096},
        {"whole-wave", 2176, 4096, 1280},     {"below-512", 4096, 4096, 256},
    };
    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    int failures = 0;
    for (const Case& c : cases) {
        failures += run(c, mode, sms, bench, stream);
    }
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("%s\n", failures == 0 ? "fp8bs streamk: all cases ok" : "fp8bs streamk: FAILURES");
    return failures == 0 ? 0 : 1;
}
