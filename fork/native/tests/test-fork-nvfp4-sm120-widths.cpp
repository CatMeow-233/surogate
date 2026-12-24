// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T98's GPU check: every CUTLASS tile `nvfp4_cutlass_gemm` offers against cuBLASLt at the token widths the SM 12.0
// tile table answers (every width of 2..128, which covers every token residue of a 128-token tile, and nine widths of
// 129..255, table255's two-token-tile band: see kWideWidths), on the GEMMs the engine runs for Qwen3.5-9B, Gemma 3 12B
// and Qwen3-8B (6144 x 4096 is its fused q|k|v, should the engine call it whole; the attention and GDN
// input projections as their segments, which is how nvfp4_attn_input_w4a4_launch and nvfp4_gdn_input_w4a4_launch
// call nvfp4_cublaslt_gemm on generic shapes). Upstream's sinfer_nvfp4_route_bench checks only T = 8, 32 and 128 and
// times the other widths unchecked; the table's measured rows come from those timings, so this test is what makes a
// wrong result at, say, T = 3 or 63 visible before the table is turned on.
//
// Every tile runs in both forms the engine uses: the store (out = W x, as the input projections call it, beta 0)
// and the in-place residual (out = out + W x with C == D, as nvfp4_linear_add_w4a4 calls it for o and down at
// verify widths, beta 1). The residual form is its own CUTLASS instantiation (launch<true, ...>: split-K stream-K
// accumulation onto C, and C's ColumnMajor layout under SwapAB), so a check of the store alone does not cover it.
// The residual is random BF16, not a constant, so a transposed or misplaced C shows, and it is drawn on the scale of
// the output (uniform in plus or minus the largest |W x| of the store form's reference at that width): the error
// measure divides by the largest |reference|, so a residual much smaller than W x would let a dropped, doubled or
// misplaced C pass just under the bound on the large down shapes. On the output's scale such a C errs by about the
// output's size; an error in the W x part is measured against at most twice its scale.
//
//   sinfer_fork_nvfp4_sm120_widths_test               the shapes below at T = 2..128 and kWideWidths
//   sinfer_fork_nvfp4_sm120_widths_test n k [n k ...] other shapes
//
// SUROGATE_FORK_NVFP4_CHECK_T=2,3,63 replaces the widths. The test pins SUROGATE_SERVE_NVFP4_CUTLASS=off so
// `nvfp4_cublaslt_gemm` is cuBLASLt itself (the reference); it does not read SUROGATE_SERVE_NVFP4_SM120_RULE. Each
// line names the tile table255 would pick on this card (surogate_fork/nvfp4_sm120_tile_rule.h; below 64 tokens the
// same as table's) with "<- table". A
// tile that declines a shape is not an error: nvfp4_cublaslt_gemm then runs cuBLASLt. A tile that runs and is past
// BF16 rounding of the reference (relative error above 1e-2, the route bench's bound) is WRONG, and so is the table's
// tile when a second run of it is not bit-identical to the first (stream-K's reduction order); the exit code is 1
// when any tile is WRONG, 77 without a usable device.

#include "core/arena.h"
#include "ops/linear/linear_test_common.h"
#include "ops/linear/nvfp4/nvfp4_cublaslt.h"
#include "ops/linear/nvfp4/nvfp4_w4a4_plan.h"
#include "ops/linear/w8a8/w4fp4_cutlass_gemm.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#include "surogate_fork/nvfp4_sm120_tile_rule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
using namespace sinfer::ops::detail;

namespace {

namespace table = surogate_fork::nvfp4_sm120;

struct Tile {
    const char* name;
    int index;
};

// `nvfp4_cutlass_gemm`'s tile indices, as upstream's route bench names them.
constexpr Tile kTiles[] = {
    {"cutlass_128", table::k128},
    {"cutlass_256", table::k256},
    {"cutlass_256sk", table::k256sk},
    {"cutlass_128sk", table::k128sk},
    {"cutlass_256swap", table::k256swap},
    {"cutlass_128swap", table::k128swap},
};

// (rows, K) of every generic NVFP4 GEMM of 2..63 tokens the engine runs on the two models: Qwen3.5-9B o, q, gate and
// z (4096 x 4096), k and v (1024 x 4096), GDN qkv (8192 x 4096), down (4096 x 12288), gate|up (24576 x 4096); Gemma 3
// 12B q (4096 x 3840), k/v (2048 x 3840), o (3840 x 4096), gate|up (30720 x 3840), down (3840 x 15360); Qwen3-8B
// shares the 4096 x 4096, 1024 x 4096, 24576 x 4096 and 4096 x 12288 calls and adds a fused q|k|v (6144 x 4096).
constexpr std::pair<int, int> kShapes[] = {
    {4096, 4096},
    {1024, 4096},
    {8192, 4096},
    {4096, 12288},
    {24576, 4096},
    {4096, 3840},
    {2048, 3840},
    {3840, 4096},
    {30720, 3840},
    {3840, 15360},
    {6144, 4096},
};

// table255's widths past one 128-token tile: both sides of the second tile's start, its middle, the widths whose
// derivation differs from 128 tokens (6144 and 8192 rows turn data-parallel), and the band's end.
constexpr int kWideWidths[] = {129, 130, 160, 191, 192, 200, 224, 254, 255};

std::vector<int> widths() {
    std::vector<int> out;
    if (const char* env = std::getenv("SUROGATE_FORK_NVFP4_CHECK_T"); env != nullptr && *env != '\0') {
        const std::string text(env);
        std::size_t at = 0;
        while (at < text.size()) {
            const std::size_t comma = text.find(',', at);
            out.push_back(std::atoi(text.substr(at, comma - at).c_str()));
            if (comma == std::string::npos) {
                break;
            }
            at = comma + 1;
        }
        return out;
    }
    for (int t = table::kMinTokens; t <= 128; ++t) {
        out.push_back(t);
    }
    out.insert(out.end(), std::begin(kWideWidths), std::end(kWideWidths));
    return out;
}

std::vector<float> read_bf16(const void* device, std::size_t count) {
    std::vector<std::uint16_t> bits(count);
    cuda_check(cudaMemcpy(bits.data(), device, count * 2, cudaMemcpyDeviceToHost), "read output");
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t widened = static_cast<std::uint32_t>(bits[i]) << 16U;
        std::memcpy(&out[i], &widened, sizeof(float));
    }
    return out;
}

/// Largest |a - b| over the largest |b| (the route bench's measure; non-finite output is infinite error).
double relative_error(const std::vector<float>& actual, const std::vector<float>& reference) {
    double worst = 0.0;
    double scale = 0.0;
    for (std::size_t i = 0; i < reference.size(); ++i) {
        if (!std::isfinite(actual[i])) {
            return INFINITY;
        }
        worst = std::max(worst, std::fabs(static_cast<double>(actual[i]) - reference[i]));
        scale = std::max(scale, std::fabs(static_cast<double>(reference[i])));
    }
    return scale == 0.0 ? worst : worst / scale;
}

struct Problem {
    std::int32_t n = 0;
    std::int32_t k = 0;
    DeviceBuffer payload;
    Weight weight{};
};

Problem make_problem(std::int32_t n, std::int32_t k) {
    Problem p;
    p.n = n;
    p.k = k;
    const quantized_weight::PackedWeight host = sinfer::test::linear::make_nvfp4_weight(n, k, 23U);
    p.payload = DeviceBuffer(host.payload.size());
    p.payload.copy_from_host(host.payload.data(), p.payload.bytes);
    p.weight = host.device_weight(p.payload.p);
    return p;
}

/// One width's operands: the BF16 activation, its W4A4 quantisation in the tiled scale layout every route reads,
/// an output plane, and the residual the in-place form starts the output from.
struct Operands {
    DeviceBuffer x_buffer;
    DeviceBuffer residual_buffer;
    DeviceArena workspace;
    Nvfp4W4a4Workspace quantised{};
    DeviceBuffer out_buffer;
    Tensor x;
    Tensor out;

    Operands(const Problem& p, int t)
        : x_buffer([&] {
              std::vector<float> values(static_cast<std::size_t>(p.k) * t);
              fill_uniform(values, 31U + static_cast<std::uint32_t>(t), -2.0F, 2.0F);
              return to_device_bf16(values);
          }()),
          residual_buffer(static_cast<std::size_t>(p.n) * t * 2),
          workspace(nvfp4_w4a4_workspace_capacity_bytes(t, p.k) + 4096),
          out_buffer(static_cast<std::size_t>(p.n) * t * 2),
          x(x_buffer.p, DType::BF16, {p.k, t}),
          out(out_buffer.p, DType::BF16, {p.n, t}) {
        quantised = allocate_nvfp4_w4a4_workspace(workspace, t, p.k);
        launch_nvfp4_w4a4_quantize(x, p.weight, quantised, nullptr, Nvfp4ScaleLayout::Tiled);
        cuda_check(cudaDeviceSynchronize(), "quantise");
    }

    /// Draws the residual uniform in [-amplitude, amplitude] (the store reference's largest |W x|; 1 when that is
    /// zero or not finite).
    void fill_residual(const Problem& p, double amplitude) {
        const int t = static_cast<int>(out.ne[1]);
        const float a = std::isfinite(amplitude) && amplitude > 0.0 ? static_cast<float>(amplitude) : 1.0F;
        std::vector<float> values(static_cast<std::size_t>(p.n) * t);
        fill_uniform(values, 977U + static_cast<std::uint32_t>(t), -a, a);
        residual_buffer = to_device_bf16(values);
    }

    /// The in-place form starts from the residual; the store form from poison it must overwrite.
    void prepare(const Problem& p, bool residual) {
        const std::size_t bytes = static_cast<std::size_t>(p.n) * out.ne[1] * 2;
        if (residual) {
            cuda_check(cudaMemcpy(out.data, residual_buffer.p, bytes, cudaMemcpyDeviceToDevice), "residual");
        } else {
            cuda_check(cudaMemset(out.data, 0xff, bytes), "poison");
        }
    }

    void cublaslt(const Problem& p, bool residual) {
        nvfp4_cublaslt_gemm(p.weight,
                            0,
                            p.n,
                            quantised.codes,
                            quantised.scales,
                            static_cast<__nv_bfloat16*>(out.data),
                            p.n,
                            out.ne[1],
                            residual ? 1.0F : 0.0F,
                            nullptr);
    }

    /// False when the tile declines the shape or throws (nvfp4_cublaslt_gemm then runs cuBLASLt).
    bool cutlass(const Problem& p, int tile, bool residual) {
        const float alpha = 1.0F / (p.weight.input_scale_divisor * p.weight.weight_scale_divisor);
        try {
            if (!nvfp4_cutlass_gemm(quantised.codes,
                                    quantised.scales,
                                    static_cast<const std::uint8_t*>(p.weight.qdata),
                                    static_cast<const std::uint8_t*>(p.weight.scales),
                                    alpha,
                                    residual ? out.data : nullptr,
                                    out.data,
                                    out.ne[1],
                                    p.n,
                                    p.k,
                                    tile,
                                    nullptr)) {
                return false;
            }
            cuda_check(cudaDeviceSynchronize(), "cutlass");
            return true;
        } catch (const std::exception&) {
            (void)cudaGetLastError();
            return false;
        }
    }
};

struct Counts {
    int checks = 0;
    int wrong = 0;
    int table_wrong = 0;
};

/// Returns the largest |reference| (for the store form: the scale the residual is drawn on).
double check(const Problem& p, int t, int sm_count, bool residual, Operands& o, Counts& counts) {
    const std::size_t count = static_cast<std::size_t>(p.n) * t;
    const char* form = residual ? "residual" : "store";
    o.prepare(p, residual);
    o.cublaslt(p, residual);
    cuda_check(cudaDeviceSynchronize(), "cuBLASLt");
    const std::vector<float> expected = read_bf16(o.out.data, count);
    double scale = 0.0;
    for (const float value : expected) {
        scale = std::max(scale, std::fabs(static_cast<double>(value)));
    }
    const int picked = table::table_tile(p.n, p.k, t, sm_count, table::kMaxTokensWide);
    for (const Tile& tile : kTiles) {
        const char* mark = tile.index == picked ? "  <- table" : "";
        o.prepare(p, residual);
        if (!o.cutlass(p, tile.index, residual)) {
            std::printf("n=%6d k=%6d T=%4d  %-8s %-16s declines%s\n", p.n, p.k, t, form, tile.name, mark);
            continue;
        }
        const std::vector<float> first = read_bf16(o.out.data, count);
        const double error = relative_error(first, expected);
        // The table's tile runs twice: a stream-K split must reduce in the same order every run (bit-identical),
        // or the engine's greedy outputs would change from run to run.
        bool repeat_differs = false;
        if (tile.index == picked) {
            o.prepare(p, residual);
            const bool ran = o.cutlass(p, tile.index, residual);
            const std::vector<float> second = ran ? read_bf16(o.out.data, count) : std::vector<float>{};
            repeat_differs = !ran || std::memcmp(second.data(), first.data(), count * sizeof(float)) != 0;
        }
        const bool bad = !(error <= 1e-2) || repeat_differs;
        ++counts.checks;
        if (bad) {
            ++counts.wrong;
            counts.table_wrong += tile.index == picked ? 1 : 0;
        }
        std::printf("n=%6d k=%6d T=%4d  %-8s %-16s relative error %.2e%s%s%s\n",
                    p.n,
                    p.k,
                    t,
                    form,
                    tile.name,
                    error,
                    !(error <= 1e-2) ? "  WRONG" : "",
                    repeat_differs ? "  WRONG (second run differs)" : "",
                    mark);
    }
    return scale;
}

}  // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    // Read once by the route; pinned before the first GEMM so `nvfp4_cublaslt_gemm` is cuBLASLt.
    setenv("SUROGATE_SERVE_NVFP4_CUTLASS", "off", 1);
    try {
        int device = 0;
        int sm_count = 0;
        cuda_check(cudaGetDevice(&device), "device");
        cuda_check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device), "SM count");
        nvfp4_cublaslt_prewarm();
        std::vector<std::pair<int, int>> shapes;
        for (int i = 1; i + 1 < argc; i += 2) {
            shapes.emplace_back(std::atoi(argv[i]), std::atoi(argv[i + 1]));
        }
        if (shapes.empty()) {
            shapes.assign(std::begin(kShapes), std::end(kShapes));
        }
        const std::vector<int> ts = widths();
        Counts counts;
        for (const auto& [n, k] : shapes) {
            const Problem p = make_problem(n, k);
            for (const int t : ts) {
                Operands o(p, t);
                o.fill_residual(p, check(p, t, sm_count, false, o, counts));
                check(p, t, sm_count, true, o, counts);
            }
        }
        std::printf("%s NVFP4 CUTLASS tiles against cuBLASLt (store and in-place residual) at %zu widths on %zu shapes, "
                    "%d SMs: %d of %d checks "
                    "wrong (%d of them the table's tile)\n",
                    counts.wrong == 0 ? "OK" : "FAIL",
                    ts.size(),
                    shapes.size(),
                    sm_count,
                    counts.wrong,
                    counts.checks,
                    counts.table_wrong);
        return counts.wrong == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "sinfer_fork_nvfp4_sm120_widths_test: %s\n", error.what());
        return 1;
    }
}
