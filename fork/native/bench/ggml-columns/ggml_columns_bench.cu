// Column scaling of GGML K-quant decode on one card (ledger T58).
//
// For each weight shape and column count T it times the kernels a T-column decode step can run,
// and compares every column of their output with the T = 1 launch on that column alone:
//   upstream  what the engine launches with SUROGATE_SERVE_GGML_DECODE_COLUMNS unset: a plain
//             projection through linear_prequantized_launch (dense_decode_kernel, one warp per row
//             and column, at T <= 2 or T <= 4 with rows <= 4096; the int8 tile <16, 8> otherwise),
//             a gate/up pair through swiglu_decode_launch when swiglu_decode_admits it, else the
//             unfused fallback ggml_swiglu takes (quantise, two projections, silu_mul);
//   dense     upstream's dense_decode_kernel launched directly, as run_dense launches it, at every
//             T (projections only): it times the re-read route at T = 3 and 4 on shapes above
//             4096 rows, where upstream takes the tile, so upstream's own crossover is measured on
//             these shapes. The tile at T <= 2 is not timed: ggml_linear.cu keeps it internal;
//   lean1, lean4    the fork's lean column kernel, one or four rows a block;
//   plain1, plain4  the fork's plain column kernel (upstream's dense_k_dots widened to T);
//   mmvq      the llama.cpp-style mmvq_launch (kMmvqMaxColumns = 8), which the engine reaches only
//             through linear_launch_f32 (no caller); projections only. Its activation is block_q8_1.
//   rows2, rows4, rows8, rows4w48, rows8w48
//             ledger T82 at T = 1 (projections only): dense_decode_kernel's body in blocks of 2, 4
//             or 8 rows, bounded for 32 resident warps an SM (or 48, "w48"; 40 for Q6_K at 4 and 8
//             rows). The dense row at T = 1 reports upstream's own residency for comparison.
// Shapes of other formats (Q8_0, IQ4_NL, IQ4_XS, Q3_K, IQ3_S: the rest of the 27B UD-Q4_K_M file)
// run the upstream variant only, so the CSV answers whether their 2-4 column routes read the
// weight once (time and, with NCU=1, DRAM bytes against T = 1) and keep every column's bits.
// Weights are synthetic finite blocks (random codes, small scales), not checkpoint tensors; the
// time of a decode kernel does not depend on the values. Each kernel runs under a CUDA graph:
// cold flushes the L2 (256 MiB write) before every launch, outside the timed region; warm times 20
// back-to-back launches, so a matrix that fits the 96 MB L2 is served from it.
//
// Output: one CSV row per (shape, T, variant, cache) on stdout, the device on stderr. bitwise is 1
// when every output of every column equals the T = 1 launch's (the batch-invariance contract the
// engine's tests hold), mismatches counts the outputs that differ and max_abs_diff their largest
// difference. vs_upstream_T1 is the time over upstream's T = 1 time on the same shape and cache.
// blocks_per_sm and waves are the fork kernels' residency (cudaOccupancyMaxActiveBlocksPerMultiprocessor)
// and grid / (blocks_per_sm x SMs); the dense row at T = 1 gives upstream's dense_decode_kernel's
// (24 blocks of one warp on sm_120 is the block limit, not registers).
//
// Run it through fork/native/bench/ggml-columns/run.sh, which records the clocks and power limit.
#include "ops/linear/ggml/ggml_dense_decode.cuh"
#include "ops/linear/ggml/ggml_linear.h"
#include "ops/linear/ggml/ggml_mmvq.h"
#include "ops/linear/ggml/ggml_q8_1.h"
#include "ops/linear/ggml/ggml_swiglu.h"
#include "api/ops/silu_mul.h"
#include "sinfer_bench_common.h"
#include "surogate_fork/ggml_decode_columns.h"
#include "surogate_fork/ggml_decode_rows.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace sinfer;
namespace gg = sinfer::ops::detail::ggml;
namespace sf = surogate_fork;

namespace {

struct Shape {
    std::string name;
    bool swiglu = false; // a gate/up pair of `rows` rows each, fused
    gg::GgmlType type = gg::GgmlType::Q4_K;
    int rows = 0;
    int k = 0;
};

// The 27B shapes: hidden 5120, MLP 17408, attention output 6144 wide, vocabulary
// 248320 (Qwen3.x-27B; the UD-Q4_K_M file stores the head and the down projections in Q6_K).
// Then the one-column (T82) shapes the 27B's Q5_K layers and the 9B and 8B files add, and the
// 27B UD-Q4_K_M file's other formats (fork/native/bench/ggml-columns/occupancy_model.py lists
// each file's tensors).
std::vector<Shape> default_shapes() {
    using T = gg::GgmlType;
    return {{"down", false, T::Q6_K, 5120, 17408},
            {"head", false, T::Q6_K, 248320, 5120},
            {"gate_up", true, T::Q4_K, 17408, 5120},
            {"gate", false, T::Q4_K, 17408, 5120},
            {"o", false, T::Q4_K, 5120, 6144},
            {"o_q6", false, T::Q6_K, 5120, 6144},
            {"down_q5", false, T::Q5_K, 5120, 17408},    // 27B: 22 of 65 down projections
            {"ssm_out_q5", false, T::Q5_K, 5120, 6144},  // 27B: 33 of 48 GDN out projections
            {"down_9b", false, T::Q6_K, 4096, 12288},    // Qwen3.5-9B Q5_K_M
            {"o_8b", false, T::Q4_K, 4096, 4096},        // Llama-3-8B Q4_K_M q and o
            {"down_iq4xs", false, T::IQ4_XS, 5120, 17408},
            {"up_iq4xs", false, T::IQ4_XS, 17408, 5120},
            {"q_iq4xs", false, T::IQ4_XS, 12288, 5120},
            {"down_iq4nl", false, T::IQ4_NL, 5120, 17408},
            {"v_q8_0", false, T::Q8_0, 1024, 5120},
            {"up_q3k", false, T::Q3_K, 17408, 5120},
            {"down_iq3s", false, T::IQ3_S, 5120, 17408}};
}

bool k_quant(gg::GgmlType t) {
    return t == gg::GgmlType::Q4_K || t == gg::GgmlType::Q5_K || t == gg::GgmlType::Q6_K;
}

gg::GgmlType parse_type(const std::string& s) {
    using T = gg::GgmlType;
    for (auto t : {T::Q4_K, T::Q5_K, T::Q6_K, T::Q8_0, T::IQ4_NL, T::IQ4_XS, T::Q3_K, T::IQ3_S}) {
        if (s == gg::type_name(t)) { return t; }
    }
    throw std::invalid_argument("unsupported type (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, IQ4_XS, Q3_K or IQ3_S): " + s);
}

// name:linear|swiglu:TYPE:rows:k
Shape parse_shape(const std::string& spec) {
    std::vector<std::string> f;
    std::stringstream in(spec);
    for (std::string part; std::getline(in, part, ':');) { f.push_back(part); }
    if (f.size() != 5 || (f[1] != "linear" && f[1] != "swiglu")) {
        throw std::invalid_argument("--shape name:linear|swiglu:TYPE:rows:k, got " + spec);
    }
    Shape s{f[0], f[1] == "swiglu", parse_type(f[2]), std::stoi(f[3]), std::stoi(f[4])};
    if (s.rows <= 0 || s.k <= 0 || s.k % gg::QK_K) { throw std::invalid_argument("bad rows or k: " + spec); }
    if (s.swiglu && !k_quant(s.type)) { throw std::invalid_argument("swiglu shapes are K-quant only: " + spec); }
    return s;
}

std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    std::stringstream in(s);
    for (std::string part; std::getline(in, part, ',');) { v.push_back(std::stoi(part)); }
    return v;
}

template <class Block>
DeviceBuffer make_blocks(std::size_t count, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<Block> blocks(count);
    for (auto& block : blocks) {
        auto* bytes = reinterpret_cast<unsigned char*>(&block);
        for (std::size_t i = 0; i < sizeof(Block); ++i) { bytes[i] = rng() & 255; }
        const auto scale = __float2half_rn(0.0001f * (1 + rng() % 9));
        if constexpr (requires { block.dm; }) {
            block.dm = __halves2half2(scale, scale);
        } else {
            block.d = scale;
        }
    }
    DeviceBuffer result(count * sizeof(Block));
    result.copy_from_host(blocks.data(), result.bytes);
    return result;
}

DeviceBuffer make_weight(gg::GgmlType type, int rows, int k, unsigned seed) {
    const auto count = std::size_t(rows) * (k / gg::block_values(type));
    switch (type) {
    case gg::GgmlType::Q4_K: return make_blocks<gg::block_q4_K>(count, seed);
    case gg::GgmlType::Q5_K: return make_blocks<gg::block_q5_K>(count, seed);
    case gg::GgmlType::Q6_K: return make_blocks<gg::block_q6_K>(count, seed);
    case gg::GgmlType::Q8_0: return make_blocks<gg::block_q8_0>(count, seed);
    case gg::GgmlType::IQ4_NL: return make_blocks<gg::block_iq4_nl>(count, seed);
    case gg::GgmlType::IQ4_XS: return make_blocks<gg::block_iq4_xs>(count, seed);
    case gg::GgmlType::Q3_K: return make_blocks<gg::block_q3_K>(count, seed);
    case gg::GgmlType::IQ3_S: return make_blocks<gg::block_iq3_s>(count, seed);
    default: throw std::invalid_argument("unsupported format");
    }
}

DeviceBuffer make_activation(int k, int tokens, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<std::uint16_t> h(std::size_t(k) * tokens);
    for (auto& v : h) { v = bench::f32_to_bf16(normal(rng)); }
    DeviceBuffer d(h.size() * 2);
    d.copy_from_host(h.data(), d.bytes);
    return d;
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t u = std::uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Variant {
    std::string name;
    sf::GgmlDecodeColumnsKernel kernel = sf::GgmlDecodeColumnsKernel::Off; // Off: upstream or mmvq
    int rows_per_block = 1;
    bool mmvq = false;
    bool dense = false; // upstream's dense_decode_kernel at every T
    int decode_rows = 0; // T82 at T = 1: rows a block (0: not a T82 variant)
    int decode_warps = 32;
};

std::vector<Variant> all_variants() {
    using K = sf::GgmlDecodeColumnsKernel;
    return {{"upstream", K::Off, 1, false}, {"dense", K::Off, 1, false, true}, {"lean1", K::Lean, 1, false},
            {"lean4", K::Lean, 4, false},   {"plain1", K::Plain, 1, false},    {"plain4", K::Plain, 4, false},
            {"mmvq", K::Off, 1, true},
            {"rows2", K::Off, 1, false, false, 2, 32}, {"rows4", K::Off, 1, false, false, 4, 32},
            {"rows8", K::Off, 1, false, false, 8, 32}, {"rows4w48", K::Off, 1, false, false, 4, 48},
            {"rows8w48", K::Off, 1, false, false, 8, 48}};
}

struct Compare {
    bool bitwise = true;
    std::size_t mismatches = 0;
    double max_abs = 0.0;
};

Compare compare(const std::vector<std::uint16_t>& got, const std::vector<std::uint16_t>& ref) {
    Compare c;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
            c.bitwise = false;
            ++c.mismatches;
            c.max_abs = std::max(c.max_abs, std::fabs(double(bf16_value(got[i])) - bf16_value(ref[i])));
        }
    }
    return c;
}

class Bench {
public:
    Bench(const Shape& s, int repeat, bool run_cold, bool run_warm, int sms, DeviceBuffer& flush,
          cudaStream_t stream)
        : shape_(s), repeat_(repeat), cold_(run_cold), warm_(run_warm), sms_(sms), flush_(flush),
          stream_(stream) {
        gate_ = make_weight(s.type, s.rows, s.k, 41);
        if (s.swiglu) { up_ = make_weight(s.type, s.rows, s.k, 43); }
        row_bytes_ = std::size_t(s.k / gg::block_values(s.type)) * gg::block_bytes(s.type);
    }

    void run(int tokens, const std::vector<Variant>& variants, std::map<std::string, double>& t1) {
        const int rows = shape_.rows, k = shape_.k;
        x_       = make_activation(k, tokens, 1000 + tokens);
        planes_  = DeviceBuffer(gg::linear_workspace_bytes(rows, k, tokens) + 256);
        scratch_ = DeviceBuffer(gg::linear_workspace_bytes(rows, k, tokens) + 256);
        q81_     = DeviceBuffer(std::size_t(tokens) * (k / gg::QK8_1) * sizeof(gg::block_q8_1));
        out_     = DeviceBuffer(std::size_t(rows) * tokens * 2);
        gate_out_ = DeviceBuffer(std::size_t(rows) * tokens * 2);
        up_out_   = DeviceBuffer(std::size_t(rows) * tokens * 2);
        codes_ = static_cast<std::int8_t*>(planes_.p);
        ds_    = reinterpret_cast<__half2*>(codes_ + std::size_t(tokens) * k);
        gg::quantize_q8_1_planes_launch(static_cast<const __nv_bfloat16*>(x_.p), k, tokens, codes_, ds_, stream_);
        gg::quantize_q8_1_launch(static_cast<const __nv_bfloat16*>(x_.p), k, tokens,
                                 static_cast<gg::block_q8_1*>(q81_.p), stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        const auto reference = single_column_reference(tokens);
        for (const Variant& v : variants) {
            if (v.mmvq && (shape_.swiglu || tokens > gg::kMmvqMaxColumns)) { continue; }
            if (v.dense && shape_.swiglu) { continue; }
            if (!v.mmvq && v.kernel != sf::GgmlDecodeColumnsKernel::Off && tokens < 2) { continue; }
            if (v.decode_rows != 0 && (shape_.swiglu || tokens != 1)) { continue; }
            // Formats other than the three K-quants: upstream's route only.
            if (!k_quant(shape_.type) && v.name != "upstream") { continue; }
            const auto launch = [&] { launch_variant(v, tokens); };
            CUDA_CHECK(cudaMemsetAsync(out_.p, 0xff, out_.bytes, stream_));
            launch();
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::vector<std::uint16_t> got(std::size_t(rows) * tokens);
            out_.copy_to_host(got.data(), got.size() * 2);
            const Compare cmp = compare(got, reference);
            int per_sm = 0;
            long long grid = 0;
            if (!v.mmvq && v.kernel != sf::GgmlDecodeColumnsKernel::Off) {
                per_sm = shape_.swiglu
                             ? sf::ggml_decode_columns_swiglu_blocks_per_sm(v.kernel, v.rows_per_block, shape_.type, tokens)
                             : sf::ggml_decode_columns_blocks_per_sm(v.kernel, v.rows_per_block, shape_.type, tokens);
                grid = (rows + v.rows_per_block - 1) / v.rows_per_block;
            } else if (v.decode_rows != 0) {
                per_sm = sf::ggml_decode_rows_blocks_per_sm(v.decode_rows, v.decode_warps, shape_.type);
                grid   = (rows + v.decode_rows - 1) / v.decode_rows;
            } else if (v.dense && tokens == 1) {
                per_sm = dense_blocks_per_sm();
                grid   = rows;
            }
            for (bool cold : {true, false}) {
                if ((cold && !cold_) || (!cold && !warm_)) { continue; }
                const int inner = cold ? 1 : 20;
                bench::TimedGraph graph;
                graph.capture(stream_, [&](cudaStream_t) {
                    for (int j = 0; j < inner; ++j) { launch(); }
                });
                for (int j = 0; j < 3; ++j) { graph.launch(stream_); }
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                std::vector<double> samples;
                for (int j = 0; j < repeat_; ++j) {
                    if (cold) { bench::flush_l2(flush_, stream_); }
                    samples.push_back(graph.launch_timed(stream_) / inner);
                }
                const auto t = bench::summarize_timings(samples);
                const std::string key = std::string(cold ? "cold" : "warm");
                if (tokens == 1 && v.name == "upstream") { t1[key] = t.median_us; }
                const double bytes = double(row_bytes_) * rows * (shape_.swiglu ? 2 : 1);
                const auto base = t1.find(key);
                std::printf("%s,%s,%s,%d,%d,%d,%s,%s,%d,%.3f,%.3f,%.3f,%.1f,%s,%d,%zu,%.6g,",
                            shape_.name.c_str(), shape_.swiglu ? "swiglu" : "linear",
                            gg::type_name(shape_.type), rows, k, tokens, v.name.c_str(), key.c_str(),
                            repeat_, t.median_us, t.min_us, t.p95_us, bytes / (t.median_us * 1e3),
                            base == t1.end() ? "" : std::to_string(t.median_us / base->second).c_str(),
                            cmp.bitwise ? 1 : 0, cmp.mismatches, cmp.max_abs);
                if (per_sm > 0) {
                    std::printf("%d,%.2f\n", per_sm, double(grid) / (double(per_sm) * sms_));
                } else {
                    std::printf(",\n");
                }
                std::fflush(stdout);
            }
        }
    }

private:
    // Column c of the T = 1 launch on column c alone: the batch-invariance reference.
    std::vector<std::uint16_t> single_column_reference(int tokens) {
        const int rows = shape_.rows, k = shape_.k;
        std::vector<std::uint16_t> ref(std::size_t(rows) * tokens);
        DeviceBuffer one(std::size_t(rows) * 2), g(std::size_t(rows) * 2), u(std::size_t(rows) * 2);
        for (int c = 0; c < tokens; ++c) {
            // A one-column copy of the planes, at the 16-byte-aligned base a T = 1 launch gets.
            DeviceBuffer planes(gg::linear_workspace_bytes(rows, k, 1) + 256);
            auto* codes = static_cast<std::int8_t*>(planes.p);
            auto* ds    = reinterpret_cast<__half2*>(codes + k);
            CUDA_CHECK(cudaMemcpyAsync(codes, codes_ + std::size_t(c) * k, k, cudaMemcpyDeviceToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(ds, ds_ + std::size_t(c) * (k / 32), (k / 32) * sizeof(__half2),
                                       cudaMemcpyDeviceToDevice, stream_));
            if (shape_.swiglu) {
                gg::linear_prequantized_launch(shape_.type, gate_.p, rows, k, 1,
                                               static_cast<__nv_bfloat16*>(g.p), planes.p, planes.bytes, stream_);
                gg::linear_prequantized_launch(shape_.type, up_.p, rows, k, 1,
                                               static_cast<__nv_bfloat16*>(u.p), planes.p, planes.bytes, stream_);
                Tensor gt(g.p, DType::BF16, {rows, 1}), ut(u.p, DType::BF16, {rows, 1});
                Tensor ot(one.p, DType::BF16, {rows, 1});
                ops::silu_mul(gt, ut, ot, stream_);
            } else {
                gg::linear_prequantized_launch(shape_.type, gate_.p, rows, k, 1,
                                               static_cast<__nv_bfloat16*>(one.p), planes.p, planes.bytes, stream_);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            one.copy_to_host(ref.data() + std::size_t(c) * rows, std::size_t(rows) * 2);
        }
        return ref;
    }

    // Upstream's dense_decode_kernel residency on this device: the comparison for the T82 rows.
    int dense_blocks_per_sm() const {
        int blocks = 0;
        const auto query = [&]<class Codec>() {
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gg::dense_decode_kernel<Codec>, 32, 0));
        };
        switch (shape_.type) {
        case gg::GgmlType::Q4_K: query.template operator()<gg::GgmlQ4KPrefill>(); break;
        case gg::GgmlType::Q5_K: query.template operator()<gg::GgmlQ5KPrefill>(); break;
        case gg::GgmlType::Q6_K: query.template operator()<gg::GgmlQ6KPrefill>(); break;
        default: break;
        }
        return blocks;
    }

    void launch_variant(const Variant& v, int tokens) {
        const int rows = shape_.rows, k = shape_.k;
        auto* out = static_cast<__nv_bfloat16*>(out_.p);
        if (v.decode_rows != 0) {
            if (!sf::ggml_decode_rows_linear_with(v.decode_rows, v.decode_warps, shape_.type, gate_.p, rows, k,
                                                  codes_, ds_, out, false, stream_)) {
                throw std::runtime_error("T82 kernel refused " + shape_.name + " " + v.name);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (v.mmvq) {
            gg::mmvq_launch<__nv_bfloat16, false>(shape_.type, gate_.p, rows, k,
                                                  static_cast<const gg::block_q8_1*>(q81_.p), tokens, out, stream_);
            return;
        }
        if (v.dense) {
            const auto dense = [&]<class Codec>() {
                gg::dense_decode_kernel<Codec><<<dim3(rows, tokens), 32, 0, stream_>>>(
                    static_cast<const typename Codec::Block*>(gate_.p), codes_, ds_, rows, k, out, false);
            };
            switch (shape_.type) {
            case gg::GgmlType::Q4_K: dense.template operator()<gg::GgmlQ4KPrefill>(); break;
            case gg::GgmlType::Q5_K: dense.template operator()<gg::GgmlQ5KPrefill>(); break;
            case gg::GgmlType::Q6_K: dense.template operator()<gg::GgmlQ6KPrefill>(); break;
            default: throw std::invalid_argument("unsupported format");
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (v.kernel == sf::GgmlDecodeColumnsKernel::Off) {
            if (!shape_.swiglu) {
                gg::linear_prequantized_launch(shape_.type, gate_.p, rows, k, tokens, out, planes_.p,
                                               planes_.bytes, stream_);
            } else if (gg::swiglu_decode_admits(shape_.type, shape_.type, rows, k, tokens)) {
                gg::swiglu_decode_launch(shape_.type, gate_.p, shape_.type, up_.p, rows, k,
                                         static_cast<const __nv_bfloat16*>(x_.p), tokens, out,
                                         scratch_.p, scratch_.bytes, stream_);
            } else {
                // ggml_swiglu's unfused fallback.
                auto* codes = static_cast<std::int8_t*>(scratch_.p);
                gg::quantize_q8_1_planes_launch(static_cast<const __nv_bfloat16*>(x_.p), k, tokens, codes,
                                                reinterpret_cast<__half2*>(codes + std::size_t(tokens) * k), stream_);
                gg::linear_prequantized_launch(shape_.type, gate_.p, rows, k, tokens,
                                               static_cast<__nv_bfloat16*>(gate_out_.p), scratch_.p, scratch_.bytes, stream_);
                gg::linear_prequantized_launch(shape_.type, up_.p, rows, k, tokens,
                                               static_cast<__nv_bfloat16*>(up_out_.p), scratch_.p, scratch_.bytes, stream_);
                Tensor gt(gate_out_.p, DType::BF16, {rows, tokens}), ut(up_out_.p, DType::BF16, {rows, tokens});
                Tensor ot(out_.p, DType::BF16, {rows, tokens});
                ops::silu_mul(gt, ut, ot, stream_);
            }
            return;
        }
        bool launched = false;
        if (shape_.swiglu) {
            // As swiglu_decode_launch does: quantise, then the fused kernel.
            auto* codes = static_cast<std::int8_t*>(scratch_.p);
            auto* ds    = reinterpret_cast<__half2*>(codes + std::size_t(tokens) * k);
            gg::quantize_q8_1_planes_launch(static_cast<const __nv_bfloat16*>(x_.p), k, tokens, codes, ds, stream_);
            launched = sf::ggml_decode_columns_swiglu_with(v.kernel, v.rows_per_block, shape_.type, gate_.p,
                                                           shape_.type, up_.p, rows, k, codes, ds, tokens, out, stream_);
        } else {
            launched = sf::ggml_decode_columns_linear_with(v.kernel, v.rows_per_block, shape_.type, gate_.p,
                                                           rows, k, codes_, ds_, tokens, out, false, stream_);
        }
        if (!launched) { throw std::runtime_error("column kernel refused " + shape_.name + " " + v.name); }
    }

    Shape shape_;
    int repeat_;
    bool cold_, warm_;
    int sms_;
    DeviceBuffer& flush_;
    cudaStream_t stream_;
    DeviceBuffer gate_, up_, x_, planes_, scratch_, q81_, out_, gate_out_, up_out_;
    std::int8_t* codes_ = nullptr;
    __half2* ds_        = nullptr;
    std::size_t row_bytes_ = 0;
};

} // namespace

int main(int argc, char** argv) {
    try {
        int repeat = 31;
        std::vector<int> tokens{1, 2, 3, 4, 8};
        std::vector<Shape> shapes;
        std::vector<Variant> variants = all_variants();
        std::string cache = "both";
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (i + 1 == argc) { throw std::invalid_argument("missing value for " + arg); }
            const std::string value(argv[++i]);
            if (arg == "--repeat") { repeat = std::stoi(value); }
            else if (arg == "--tokens") { tokens = parse_list(value); }
            else if (arg == "--shape") { shapes.push_back(parse_shape(value)); }
            else if (arg == "--cache") { cache = value; }
            else if (arg == "--variants") {
                std::vector<Variant> chosen;
                std::stringstream in(value);
                for (std::string name; std::getline(in, name, ',');) {
                    const auto all = all_variants();
                    const auto it = std::find_if(all.begin(), all.end(), [&](const Variant& v) { return v.name == name; });
                    if (it == all.end()) { throw std::invalid_argument("unknown variant " + name); }
                    chosen.push_back(*it);
                }
                variants = chosen;
            } else { throw std::invalid_argument("unknown option " + arg); }
        }
        if (repeat < 1 || repeat > 10000 || (cache != "cold" && cache != "warm" && cache != "both")) {
            throw std::invalid_argument("--repeat 1..10000, --cache cold|warm|both");
        }
        for (int t : tokens) {
            if (t < 1 || t > sf::kGgmlDecodeColumnsLimit) { throw std::invalid_argument("--tokens values in 1..8"); }
        }
        if (std::find(tokens.begin(), tokens.end(), 1) == tokens.end()) { tokens.insert(tokens.begin(), 1); }
        std::sort(tokens.begin(), tokens.end());
        if (const char* mode = std::getenv("SUROGATE_SERVE_GGML_DECODE_COLUMNS");
            mode != nullptr && *mode != '\0' && std::strcmp(mode, "0") != 0) {
            throw std::invalid_argument("unset SUROGATE_SERVE_GGML_DECODE_COLUMNS: the upstream rows must be upstream's routes");
        }
        if (const char* mode = std::getenv("SUROGATE_FORK_GGML_DECODE_ROWS");
            mode != nullptr && *mode != '\0' && std::strcmp(mode, "0") != 0) {
            throw std::invalid_argument("unset SUROGATE_FORK_GGML_DECODE_ROWS: the upstream rows must be upstream's routes");
        }
        if (shapes.empty()) { shapes = default_shapes(); }
        DeviceContext device;
        char pci[32]{};
        CUDA_CHECK(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
        const int sms = device.props.multiProcessorCount;
        std::fprintf(stderr, "GPU=%s PCI=%s SMs=%d L2=%d repeat=%d; synthetic weights\n", device.props.name, pci,
                     sms, device.props.l2CacheSize, repeat);
        DeviceBuffer flush(std::size_t{256} << 20);
        std::puts("shape,kind,type,rows,k,tokens,variant,cache,repeat,median_us,min_us,p95_us,weight_GBps,"
                  "vs_upstream_T1,bitwise,mismatches,max_abs_diff,blocks_per_sm,waves");
        for (const Shape& shape : shapes) {
            Bench bench(shape, repeat, cache != "warm", cache != "cold", sms, flush, device.stream);
            std::map<std::string, double> t1;
            for (int t : tokens) { bench.run(t, variants, t1); }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
