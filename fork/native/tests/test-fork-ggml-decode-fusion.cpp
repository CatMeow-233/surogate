// GPU check of ledger T62 and T63 (surogate_fork/ggml_decode_fusion.h): every fused launch writes
// the bytes of the upstream launches it replaces. Built as sinfer_fork_ggml_decode_fusion_test by
// fork/native/cmake/fork_native.cmake (serve tests); exit 77 without a GPU.
//
//   T62  dense_decode_ranges_launch over 2-4 ranges (mixed Q4_K/Q5_K/Q6_K) against one
//        linear_prequantized_launch per range, on the same planes: outputs compared bit for bit.
//        Ranges outside the row-kernel domain must be refused (nothing launched).
//   T63  NormQ8Window + rmsnorm_q8 against ops::rmsnorm followed by quantize_q8_1_planes_launch
//        on its output: the BF16 output, the codes and the (d, d*sum) pairs compared bit for bit,
//        for every width class the fused norm takes, 1-8 tokens, plain and unit-offset gains;
//        the binding is visible inside the window only.
//   Call sites  the upstream functions the topics hook, run as the family runtime runs them
//        (window, norm, projection, close): ggml_linear_projections (mixed K-quants with an F16
//        projection in the middle, five quantised projections in a row, with and without a
//        workspace) and ggml_swiglu (a pair over swiglu_decode's 64 MiB limit at one token, which
//        takes the gate/up route, and pairs on the swiglu_decode route). The switches are read once per process, so the test runs itself
//        as a child for each setting 00, 10, 01 and 11 (T62 T63), and every output byte of each
//        setting must equal setting 00's; each child also reports how many fused launches it
//        made, so a setting that silently took the upstream path fails too.

#include "surogate_fork/ggml_decode_fusion.h"

#include "api/ops/rmsnorm.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ops/linear/ggml/ggml_blocks.h"
#include "ops/linear/ggml/ggml_dispatch.h"
#include "ops/linear/ggml/ggml_linear.h"
#include "ops/linear/ggml/ggml_q8_1.h"
#include "ops/linear/ggml/ggml_swiglu.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {

namespace gg     = sinfer::ops::detail::ggml;
namespace fusion = surogate_fork::ggml_decode_fusion;
using gg::GgmlType;

int failures = 0;

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        const cudaError_t status_ = (call);                                                       \
        if (status_ != cudaSuccess) {                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status_)); \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) { CHECK_CUDA(cudaMalloc(&p, bytes)); CHECK_CUDA(cudaMemset(p, 0, bytes)); }
    ~Device() { (void)cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

std::vector<std::uint8_t> download(const void* p, std::size_t bytes) {
    std::vector<std::uint8_t> out(bytes);
    CHECK_CUDA(cudaMemcpy(out.data(), p, bytes, cudaMemcpyDeviceToHost));
    return out;
}

std::uint16_t half_bits(float value) {
    const __half h = __float2half_rn(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

// Random superblocks with finite scales: random bytes, then the fp16 d (and dmin) set to small values.
std::vector<std::uint8_t> random_blocks(GgmlType type, int rows, int k, std::mt19937& rng) {
    const std::size_t block = gg::block_bytes(type);
    const std::size_t count = static_cast<std::size_t>(rows) * (k / gg::QK_K);
    std::vector<std::uint8_t> bytes(count * block);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(1e-4f, 4e-3f);
    for (auto& b : bytes) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (std::size_t i = 0; i < count; ++i) {
        std::uint8_t* base = bytes.data() + i * block;
        const std::uint16_t d = half_bits(scale(rng)), m = half_bits(scale(rng));
        if (type == GgmlType::Q6_K) {
            std::memcpy(base + offsetof(gg::block_q6_K, d), &d, 2);
        } else {
            std::memcpy(base, &d, 2);
            std::memcpy(base + 2, &m, 2);
        }
    }
    return bytes;
}

std::vector<__nv_bfloat16> random_bf16(std::size_t n, float spread, std::mt19937& rng) {
    std::normal_distribution<float> value(0.0f, spread);
    std::vector<__nv_bfloat16> out(n);
    for (auto& v : out) { v = __float2bfloat16_rn(value(rng)); }
    // A few all-zero 32-groups and signed zeros: the quantise's amax == 0 branch.
    for (std::size_t i = 0; i + 32 <= n && i < 64; ++i) { out[i] = __float2bfloat16_rn(i % 2 ? -0.0f : 0.0f); }
    return out;
}

void check_ranges(std::mt19937& rng) {
    struct Case {
        int k, tokens;
        std::vector<std::pair<GgmlType, int>> ranges;
        bool admitted;
    };
    const std::vector<Case> cases = {
        {4096, 1, {{GgmlType::Q4_K, 4096}, {GgmlType::Q4_K, 1024}, {GgmlType::Q6_K, 1024}}, true},
        {4096, 2, {{GgmlType::Q4_K, 4096}, {GgmlType::Q4_K, 1024}, {GgmlType::Q6_K, 1024}}, true},
        {5120, 1, {{GgmlType::Q4_K, 6144}, {GgmlType::Q4_K, 1024}, {GgmlType::Q6_K, 6144}, {GgmlType::Q5_K, 1024}}, true},
        {2048, 4, {{GgmlType::Q5_K, 2048}, {GgmlType::Q5_K, 512}, {GgmlType::Q5_K, 512}}, true},
        {2560, 3, {{GgmlType::Q6_K, 4096}, {GgmlType::Q4_K, 1024}}, true},
        {5120, 2, {{GgmlType::Q4_K, 17408}, {GgmlType::Q4_K, 17408}}, true}, // a 27B gate/up pair
        {4096, 3, {{GgmlType::Q4_K, 6144}, {GgmlType::Q4_K, 1024}}, false},  // 6144 rows at 3 tokens: tile route
        {4096, 1, {{GgmlType::Q8_0, 4096}, {GgmlType::Q4_K, 1024}}, false},  // not a K-quant
        // Odd lengths at one column: with T82's multi-row grid (SUROGATE_FORK_GGML_DECODE_ROWS) a block
        // holds rows of two ranges (at 1027 for 2, 4 and 8 rows) and the last block has idle
        // warps (1799 rows); the guard bytes below catch a store past a range.
        {4096, 1, {{GgmlType::Q4_K, 1027}, {GgmlType::Q6_K, 513}, {GgmlType::Q5_K, 259}}, true},
    };
    // Bytes after every fused output that no launch may write.
    constexpr std::size_t kGuard = 64;
    constexpr std::uint8_t kGuardByte = 0xA5;
    for (const Case& c : cases) {
        const std::size_t plane_bytes = gg::q8_1_bytes(c.k, c.tokens);
        Device planes(plane_bytes), x(static_cast<std::size_t>(c.k) * c.tokens * 2);
        const auto xs = random_bf16(static_cast<std::size_t>(c.k) * c.tokens, 1.0f, rng);
        CHECK_CUDA(cudaMemcpy(x.p, xs.data(), xs.size() * 2, cudaMemcpyHostToDevice));
        auto* codes = static_cast<std::int8_t*>(planes.p);
        auto* ds    = reinterpret_cast<__half2*>(codes + static_cast<std::size_t>(c.tokens) * c.k);
        gg::quantize_q8_1_planes_launch(static_cast<const __nv_bfloat16*>(x.p), c.k, c.tokens, codes, ds, nullptr);
        std::vector<std::unique_ptr<Device>> weights, upstream, fused;
        std::vector<fusion::ProjectionRange> ranges;
        for (const auto& [type, rows] : c.ranges) {
            const auto bytes = random_blocks(type, rows, c.k, rng);
            weights.push_back(std::make_unique<Device>(bytes.size()));
            CHECK_CUDA(cudaMemcpy(weights.back()->p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
            const std::size_t out_bytes = static_cast<std::size_t>(rows) * c.tokens * 2;
            upstream.push_back(std::make_unique<Device>(out_bytes));
            fused.push_back(std::make_unique<Device>(out_bytes + kGuard));
            CHECK_CUDA(cudaMemset(static_cast<std::uint8_t*>(fused.back()->p) + out_bytes, kGuardByte, kGuard));
            ranges.push_back({type, weights.back()->p, rows, static_cast<__nv_bfloat16*>(fused.back()->p)});
        }
        const bool ran = fusion::dense_decode_ranges_launch(ranges.data(), static_cast<int>(ranges.size()), c.k,
                                                            c.tokens, planes.p, plane_bytes, nullptr);
        expect(ran == c.admitted, "dense_decode_ranges_launch admits exactly the row-kernel domain");
        if (!ran) { continue; }
        for (std::size_t i = 0; i < ranges.size(); ++i) {
            gg::linear_prequantized_launch(ranges[i].type, ranges[i].blocks, ranges[i].rows, c.k, c.tokens,
                                           static_cast<__nv_bfloat16*>(upstream[i]->p), planes.p, plane_bytes,
                                           nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        for (std::size_t i = 0; i < ranges.size(); ++i) {
            const std::size_t out_bytes = static_cast<std::size_t>(ranges[i].rows) * c.tokens * 2;
            auto got = download(fused[i]->p, out_bytes + kGuard);
            const bool guard_kept = std::all_of(got.begin() + static_cast<std::ptrdiff_t>(out_bytes), got.end(),
                                                [](std::uint8_t b) { return b == kGuardByte; });
            got.resize(out_bytes);
            expect(download(upstream[i]->p, out_bytes) == got,
                   "fused range output equals linear_prequantized_launch bit for bit");
            expect(guard_kept, "the fused launch writes nothing past a range's output");
        }
    }
}

void check_norm(std::mt19937& rng) {
    // Widths: CTA 256 (1024, 2048 offset, 2560), CTA 512 (4096, 5120, 3840 and 5376 with a partial last
    // pass), CTA 128 (640, 1152), d2048 (2048 plain); 256 is declined (warp kernel).
    const int widths[] = {640, 1024, 1152, 2048, 2560, 3840, 4096, 5120, 5376, 256};
    for (const int d : widths) {
        for (int offset = 0; offset < 2; ++offset) {
            for (int tokens = 1; tokens <= fusion::kNormQ8MaxTokens; tokens += (tokens < 2 ? 1 : 3)) {
                const std::size_t n = static_cast<std::size_t>(d) * tokens;
                Device x(n * 2), w(static_cast<std::size_t>(d) * 2), out_up(n * 2), out_fused(n * 2);
                Device planes_up(gg::q8_1_bytes(d, tokens));
                const auto xs = random_bf16(n, 3.0f, rng);
                const auto ws = random_bf16(static_cast<std::size_t>(d), 0.5f, rng);
                CHECK_CUDA(cudaMemcpy(x.p, xs.data(), n * 2, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(w.p, ws.data(), static_cast<std::size_t>(d) * 2, cudaMemcpyHostToDevice));
                sinfer::Tensor tx(x.p, sinfer::DType::BF16, {d, tokens});
                sinfer::Tensor tw(w.p, sinfer::DType::BF16, {d});
                sinfer::Tensor to_up(out_up.p, sinfer::DType::BF16, {d, tokens});
                sinfer::Tensor to_fused(out_fused.p, sinfer::DType::BF16, {d, tokens});
                const float eps = 1e-6f;
                sinfer::ops::rmsnorm(tx, tw, eps, offset != 0, to_up, nullptr);
                auto* codes = static_cast<std::int8_t*>(planes_up.p);
                auto* ds    = reinterpret_cast<__half2*>(codes + n);
                gg::quantize_q8_1_planes_launch(static_cast<const __nv_bfloat16*>(out_up.p), d, tokens, codes, ds,
                                                nullptr);
                bool ran = false;
                {
                    fusion::NormQ8Window window(true);
                    ran = fusion::rmsnorm_q8(tx, tw, eps, offset != 0, to_fused, nullptr);
                    const auto* bound = fusion::bound_planes(out_fused.p, d, tokens);
                    expect(ran == (bound != nullptr), "a fused norm binds its planes inside the window");
                    expect(!fusion::rmsnorm_q8(tx, tw, eps, offset != 0, to_fused, nullptr),
                           "a window arms one norm only");
                    if (ran && bound != nullptr) {
                        CHECK_CUDA(cudaDeviceSynchronize());
                        expect(download(out_up.p, n * 2) == download(out_fused.p, n * 2),
                               "fused norm output equals ops::rmsnorm bit for bit");
                        expect(download(planes_up.p, gg::q8_1_bytes(d, tokens)) ==
                                   download(bound->scratch, gg::q8_1_bytes(d, tokens)),
                               "fused planes equal quantize_q8_1_planes_launch bit for bit");
                    }
                }
                expect(fusion::bound_planes(out_fused.p, d, tokens) == nullptr, "planes unbound after the window");
                expect(ran == (d != 256), "the fused norm takes exactly the CTA and d2048 widths");
            }
        }
    }
    {
        fusion::NormQ8Window closed(false);
        Device x(4096 * 2), w(4096 * 2), out(4096 * 2);
        sinfer::Tensor tx(x.p, sinfer::DType::BF16, {4096, 1});
        sinfer::Tensor tw(w.p, sinfer::DType::BF16, {4096});
        sinfer::Tensor to(out.p, sinfer::DType::BF16, {4096, 1});
        expect(!fusion::rmsnorm_q8(tx, tw, 1e-6f, false, to, nullptr), "a prefill window never fuses");
    }
}

// ----------------------------------------------------------------------------- call sites

sinfer::QType qtype_of(GgmlType type) {
    switch (type) {
    case GgmlType::Q4_K: return sinfer::QType::Q4_K;
    case GgmlType::Q5_K: return sinfer::QType::Q5_K;
    case GgmlType::Q6_K: return sinfer::QType::Q6_K;
    default: return sinfer::QType::F16;
    }
}

// Device-resident GGML weight [rows, k], built as the artifact loader builds a GgmlBlocks object.
struct GgmlWeight {
    std::unique_ptr<Device> blocks;
    sinfer::Weight w{};
    GgmlWeight(GgmlType type, int rows, int k, std::mt19937& rng) {
        std::vector<std::uint8_t> bytes;
        if (type == GgmlType::F16) {
            bytes.resize(static_cast<std::size_t>(rows) * k * 2);
            std::uniform_real_distribution<float> value(-0.05f, 0.05f);
            for (std::size_t i = 0; i < bytes.size(); i += 2) {
                const std::uint16_t h = half_bits(value(rng));
                std::memcpy(bytes.data() + i, &h, 2);
            }
        } else {
            bytes = random_blocks(type, rows, k, rng);
        }
        blocks = std::make_unique<Device>(bytes.size());
        CHECK_CUDA(cudaMemcpy(blocks->p, bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        const std::int32_t values = gg::block_values(type);
        w.payload         = blocks->p;
        w.payload_bytes   = bytes.size();
        w.qtype           = qtype_of(type);
        w.group_size      = static_cast<std::uint32_t>(values);
        w.ndim            = 2;
        w.qdata           = blocks->p;
        w.n               = rows;
        w.k               = k;
        w.group           = values;
        w.layout          = sinfer::QuantLayout::GgmlBlocks;
        w.scale_dtype     = sinfer::DType::FP16;
        w.shape[0]        = rows;
        w.shape[1]        = k;
        w.padded_shape[0] = rows;
        w.padded_shape[1] = k;
    }
};

// What every child writes, in order: the norm's output and each projection's.
std::vector<std::uint8_t> emitted;

void emit(const void* p, std::size_t bytes) {
    const auto host = download(p, bytes);
    emitted.insert(emitted.end(), host.begin(), host.end());
}

// The block input: residual -> norm (fused when the window arms it) -> h, as
// ResidualHooks::attention_norm / post_mixer_norm run it inside the runtime's window.
void block_norm(const sinfer::Tensor& residual, const sinfer::Tensor& gain, bool offset, sinfer::Tensor& h) {
    if (!fusion::rmsnorm_q8(residual, gain, 1e-6f, offset, h, nullptr)) {
        sinfer::ops::rmsnorm(residual, gain, 1e-6f, offset, h, nullptr);
    }
}

void call_projections(std::mt19937& rng) {
    struct Case {
        int k;
        bool offset;
        std::vector<std::pair<GgmlType, int>> projections;
    };
    const std::vector<Case> cases = {
        // q, k, an F16 projection, v and gate: two runs of K-quants either side of the F16 one.
        {4096, false, {{GgmlType::Q4_K, 4096}, {GgmlType::Q4_K, 1024}, {GgmlType::F16, 512},
                       {GgmlType::Q6_K, 1024}, {GgmlType::Q5_K, 1024}}},
        // Five K-quants in a row: one launch of kMaxRanges and the last on its own.
        {2560, true, {{GgmlType::Q6_K, 4096}, {GgmlType::Q4_K, 1024}, {GgmlType::Q4_K, 1024},
                      {GgmlType::Q5_K, 2048}, {GgmlType::Q6_K, 512}}},
    };
    for (const Case& c : cases) {
        std::vector<std::unique_ptr<GgmlWeight>> weights;
        for (const auto& [type, rows] : c.projections) { weights.push_back(std::make_unique<GgmlWeight>(type, rows, c.k, rng)); }
        const auto gains = random_bf16(static_cast<std::size_t>(c.k), 0.5f, rng);
        Device gain(static_cast<std::size_t>(c.k) * 2);
        CHECK_CUDA(cudaMemcpy(gain.p, gains.data(), gains.size() * 2, cudaMemcpyHostToDevice));
        for (const int tokens : {1, 2, 3, 4}) {
            for (const bool arena : {false, true}) {
                const std::size_t n = static_cast<std::size_t>(c.k) * tokens;
                const auto xs = random_bf16(n, 2.0f, rng);
                Device residual(n * 2), hidden(n * 2);
                CHECK_CUDA(cudaMemcpy(residual.p, xs.data(), n * 2, cudaMemcpyHostToDevice));
                sinfer::Tensor tr(residual.p, sinfer::DType::BF16, {c.k, tokens});
                sinfer::Tensor tg(gain.p, sinfer::DType::BF16, {c.k});
                sinfer::Tensor th(hidden.p, sinfer::DType::BF16, {c.k, tokens});
                std::vector<std::unique_ptr<Device>> outs;
                std::vector<sinfer::Tensor> out_tensors;
                for (const auto& [type, rows] : c.projections) {
                    (void)type;
                    outs.push_back(std::make_unique<Device>(static_cast<std::size_t>(rows) * tokens * 2));
                    out_tensors.emplace_back(outs.back()->p, sinfer::DType::BF16, std::initializer_list<std::int32_t>{rows, tokens});
                }
                std::vector<sinfer::ops::LinearProjection> projections;
                for (std::size_t i = 0; i < weights.size(); ++i) { projections.push_back({weights[i]->w, out_tensors[i]}); }
                sinfer::WorkspaceArena workspace(std::size_t{4} << 20);
                {
                    fusion::NormQ8Window window(true);
                    block_norm(tr, tg, c.offset, th);
                    gg::ggml_linear_projections(th, projections, arena ? &workspace : nullptr, nullptr);
                    window.close();
                }
                expect(fusion::bound_planes(hidden.p, c.k, tokens) == nullptr, "planes unbound after the projections' window");
                CHECK_CUDA(cudaDeviceSynchronize());
                emit(hidden.p, n * 2);
                for (std::size_t i = 0; i < outs.size(); ++i) {
                    emit(outs[i]->p, static_cast<std::size_t>(c.projections[i].second) * tokens * 2);
                }
            }
        }
    }
}

void call_swiglu(std::mt19937& rng) {
    struct Case {
        GgmlType type;
        int rows, k;
        std::vector<int> tokens;
    };
    const std::vector<Case> cases = {
        // 2 x 20480 x 2048 Q6_K is 68.8 MB, over swiglu_decode's 64 MiB at one token: there it takes
        // the gate/up route (T62's pair launch, T63's planes); at five tokens swiglu_decode.
        {GgmlType::Q6_K, 20480, 2048, {1, 5}},
        // A small pair: swiglu_decode, which reads T63's planes.
        {GgmlType::Q4_K, 4096, 2048, {1, 2, 4, 8}},
    };
    for (const Case& c : cases) {
        GgmlWeight weight(c.type, 2 * c.rows, c.k, rng);
        const auto gains = random_bf16(static_cast<std::size_t>(c.k), 0.5f, rng);
        Device gain(static_cast<std::size_t>(c.k) * 2);
        CHECK_CUDA(cudaMemcpy(gain.p, gains.data(), gains.size() * 2, cudaMemcpyHostToDevice));
        for (const int tokens : c.tokens) {
            const std::size_t n = static_cast<std::size_t>(c.k) * tokens;
            const auto xs = random_bf16(n, 2.0f, rng);
            Device residual(n * 2), hidden(n * 2), out(static_cast<std::size_t>(c.rows) * tokens * 2);
            CHECK_CUDA(cudaMemcpy(residual.p, xs.data(), n * 2, cudaMemcpyHostToDevice));
            sinfer::Tensor tr(residual.p, sinfer::DType::BF16, {c.k, tokens});
            sinfer::Tensor tg(gain.p, sinfer::DType::BF16, {c.k});
            sinfer::Tensor th(hidden.p, sinfer::DType::BF16, {c.k, tokens});
            sinfer::Tensor to(out.p, sinfer::DType::BF16, {c.rows, tokens});
            sinfer::WorkspaceArena workspace(std::size_t{16} << 20);
            bool ran = false;
            {
                fusion::NormQ8Window window(true);
                block_norm(tr, tg, false, th);
                ran = gg::ggml_swiglu(th, weight.w, to, workspace, nullptr);
                window.close();
            }
            expect(ran, "ggml_swiglu takes the GGUF pair");
            CHECK_CUDA(cudaDeviceSynchronize());
            emit(hidden.p, n * 2);
            emit(out.p, static_cast<std::size_t>(c.rows) * tokens * 2);
        }
    }
}

// Child: run the call sites under the switches it was started with and write every output.
int emit_call_sites(const char* path) {
    std::mt19937 rng(20261223);
    call_projections(rng);
    call_swiglu(rng);
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(emitted.data()), static_cast<std::streamsize>(emitted.size()));
    const fusion::LaunchCounts counts = fusion::launch_counts();
    std::printf("launches ranges=%llu norms=%llu\n", static_cast<unsigned long long>(counts.ranges),
                static_cast<unsigned long long>(counts.norms));
    return file.good() && failures == 0 ? 0 : 1;
}

struct ChildResult {
    bool ok = false;
    std::vector<std::uint8_t> bytes;
    unsigned long long ranges = 0, norms = 0;
};

// Runs this binary with --emit under one switch setting (environment otherwise inherited).
ChildResult run_child(const char* fused_projections, const char* norm_q8) {
    ChildResult result;
    char self[4096];
    const ssize_t length = readlink("/proc/self/exe", self, sizeof self - 1);
    if (length <= 0) { return result; }
    self[length] = '\0';
    const char* tmp = std::getenv("TMPDIR");
    std::string pattern_text = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") +
                               "/sinfer_fork_ggml_decode_fusion_XXXXXX";
    std::vector<char> pattern_storage(pattern_text.begin(), pattern_text.end());
    pattern_storage.push_back('\0');
    char* pattern = pattern_storage.data();
    const int fd = mkstemp(pattern);
    if (fd < 0) { return result; }
    close(fd);
    const std::string output = std::string(pattern) + ".log";
    std::vector<std::string> env_storage;
    for (char** e = environ; *e != nullptr; ++e) {
        if (std::strncmp(*e, "SUROGATE_FORK_GGML_FUSED_PROJECTIONS=", 37) != 0 &&
            std::strncmp(*e, "SUROGATE_FORK_GGML_NORM_Q8=", 27) != 0) {
            env_storage.emplace_back(*e);
        }
    }
    env_storage.push_back(std::string("SUROGATE_FORK_GGML_FUSED_PROJECTIONS=") + fused_projections);
    env_storage.push_back(std::string("SUROGATE_FORK_GGML_NORM_Q8=") + norm_q8);
    std::vector<char*> envp;
    for (auto& e : env_storage) { envp.push_back(e.data()); }
    envp.push_back(nullptr);
    std::string flag = "--emit", target = pattern;
    char* argv[] = {self, flag.data(), target.data(), nullptr};
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, 1, output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    pid_t pid = 0;
    const int spawned = posix_spawn(&pid, self, &actions, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&actions);
    int status = 0;
    if (spawned == 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::ifstream file(pattern, std::ios::binary);
        result.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        std::ifstream log(output);
        std::string word;
        while (log >> word) {
            std::sscanf(word.c_str(), "ranges=%llu", &result.ranges);
            std::sscanf(word.c_str(), "norms=%llu", &result.norms);
        }
        result.ok = !result.bytes.empty();
    }
    std::remove(pattern);
    std::remove(output.c_str());
    return result;
}

void check_call_sites() {
    const ChildResult off = run_child("0", "0");
    expect(off.ok, "the child with both switches off ran");
    expect(off.ranges == 0 && off.norms == 0, "both switches off: no fused launch");
    if (!off.ok) { return; }
    struct Setting { const char* t62; const char* t63; const char* name; };
    for (const Setting s : {Setting{"1", "0", "10"}, Setting{"0", "1", "01"}, Setting{"1", "1", "11"}}) {
        const ChildResult on = run_child(s.t62, s.t63);
        std::fprintf(stderr, "setting %s: ranges launches %llu, fused norms %llu\n", s.name, on.ranges, on.norms);
        expect(on.ok, "the child ran");
        expect(on.bytes == off.bytes, "call-site outputs equal setting 00 bit for bit");
        expect((on.ranges > 0) == (s.t62[0] == '1'), "T62 launches exactly when its switch is on");
        expect((on.norms > 0) == (s.t63[0] == '1'), "T63 fuses norms exactly when its switch is on");
    }
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("skipped: no CUDA device");
        return 77;
    }
    if (argc == 3 && std::strcmp(argv[1], "--emit") == 0) { return emit_call_sites(argv[2]); }
    // Read once per process by norm_q8_enabled(); set before the first window. The call-site
    // children get their own settings.
    setenv("SUROGATE_FORK_GGML_NORM_Q8", "1", 1);
    std::mt19937 rng(20261222);
    check_ranges(rng);
    check_norm(rng);
    check_call_sites();
    if (failures != 0) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::puts("ok");
    return 0;
}
