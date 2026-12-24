// GPU cases for the prompt attention KV split (ledger T142).
//
// Every case fills an e4m3 paged cache with `history + width` keys (random codes in [-2, 2], pages scattered through the
// block table) and runs ops::gqa_attention_cached on a chunk of `width` queries at positions history .. history +
// width - 1 of Qwen3-8B's query group (128 wide, 32 query heads over 8) or Qwen3.5-9B's (256 wide, 16 over 4), first
// with the split off (upstream's launch, surogate_fork::prompt_kv_split::set_mode_for_tests(kOff)), then with the
// wave rule, eagerly and as a CUDA graph captured at a short history and replayed at the case's:
//   - the census (split_launches) moves by exactly the count the wave rule gives the shape on this card (choose_splits
//     on ceil(width / 64) x heads tiles and SM count x 2 slots: one eager and one captured split call where it splits,
//     none where it does not), so a split that silently declined (workspace, residency, attributes: the declines
//     census names the reason) fails instead of passing as upstream's bits;
//   - a history the device rule does not split (below max(4096, 4 x width) keys) gives upstream's bits exactly: piece
//     0 walks the whole range and writes the output, the other pieces and the combine return;
//   - a history it splits differs from upstream's bits somewhere (the device really split: the census only shows that
//     the host enqueued a split grid);
//   - a history it splits stays within the bound against attention in float64 over the cache's own keys and values
//     (sampled rows, the causal diagonal tile and the chunk's last row included): its largest error at most 1.5 x
//     upstream's plus 4e-3, its RMS error at most 1.1 x upstream's plus 1e-3 (the kernel's e4m3 queries and
//     probabilities dominate both; the split adds FP32 reassociation and rounds P against each piece's maximum);
//   - the graph replay equals the eager split bit for bit (the same pieces, the device decides from positions[0]).
// Prints one line a case; exit 77 without a CUDA device, 1 on any failure. --bench also times 20 eager calls of each
// case off and on and prints `BENCH <case> history=<h> width=<w> off_us=<mean> on_us=<mean>`
// (fork/card/experiments.toml T142-*). fork/native/cmake/fork_native.cmake builds it as sinfer_prompt_kv_split_test
// beside sinfer_gqa_long_context_test.

#include "api/ops/gqa_attention.h"
#include "api/ops/gqa_workspace.h"
#include "core/device.h"
#include "ops/op_tester.h"
#include "surogate_fork/prompt_kv_split.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;
namespace ks = surogate_fork::prompt_kv_split;

namespace {

void copy(const Tensor& tensor, const void* values) {
    CUDA_CHECK(cudaMemcpy(tensor.data, values, tensor.bytes(), cudaMemcpyHostToDevice));
}

float e4m3(std::uint8_t code) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return static_cast<float>(value);
}

struct Case {
    const char* name;
    int dim, heads, kv_heads, history, width;
};

struct Errors {
    double max = 0.0, sum2 = 0.0;
    long long count = 0;
    double rms() const { return count ? std::sqrt(sum2 / count) : 0.0; }
};

// CTAs a SM of the e4m3 Q K^T prompt kernel at head dim 128 and 256 (ptxas: at most 254 registers under
// __launch_bounds__(128, 2), at most 49,408 B of dynamic shared memory with the carveout at its maximum).
constexpr int kCtasPerSm = 2;
constexpr int kQueryTile = 64;  // kGqaPrefillBr

std::uint64_t declined() {
    std::uint64_t n = 0;
    for (const auto& d : ks::declines) n += d.load();
    return n;
}

int run_case(const Case& c, int sms, cudaStream_t stream, bool bench) {
    const int keys = c.history + c.width;
    const int pages = (keys + kPagedKVPageSize - 1) / kPagedKVPageSize;
    DeviceArena arena(std::size_t{1} << 30);
    Tensor q = arena.alloc(DType::BF16, {c.dim, c.heads, c.width, 1});
    Tensor positions = arena.alloc(DType::I32, {c.width, 1});
    Tensor rows = arena.alloc(DType::I32, {1});
    Tensor out = arena.alloc(DType::BF16, {c.dim, c.heads, c.width, 1});
    PagedKVBatchLayerView cache;
    cache.head_dim = c.dim;
    cache.num_kv_heads = c.kv_heads;
    cache.dtype = DType::FP8_E4M3FN;
    cache.k_pages = arena.alloc(DType::FP8_E4M3FN, {c.dim, kPagedKVPageSize, c.kv_heads, pages});
    cache.v_pages = arena.alloc(DType::FP8_E4M3FN, {c.dim, kPagedKVPageSize, c.kv_heads, pages});
    cache.block_tables = arena.alloc(DType::I32, {pages, 1});

    std::mt19937 rng(static_cast<std::uint32_t>(c.dim * 131 + c.history + c.width));
    // e4m3 codes of magnitude at most 2 (exponent field <= 8), either sign.
    std::uniform_int_distribution<int> mantissa(0, 7), exponent(0, 8), sign(0, 1);
    const auto code = [&] {
        return static_cast<std::uint8_t>((sign(rng) << 7) | (exponent(rng) << 3) | mantissa(rng));
    };
    std::vector<std::uint8_t> k_codes(cache.k_pages.numel()), v_codes(cache.v_pages.numel());
    for (auto& x : k_codes) x = code();
    for (auto& x : v_codes) x = code();
    copy(cache.k_pages, k_codes.data());
    copy(cache.v_pages, v_codes.data());
    std::vector<int> table(pages);
    for (int p = 0; p < pages; ++p) table[p] = p;
    std::shuffle(table.begin(), table.end(), rng);
    copy(cache.block_tables, table.data());
    const int row0 = 0;
    copy(rows, &row0);
    std::vector<float> qf(q.numel());
    fill_uniform(qf, 7u + c.dim, -2.0f, 2.0f);
    round_to_bf16(qf);
    std::vector<std::uint16_t> qb(qf.size());
    for (std::size_t i = 0; i < qf.size(); ++i) qb[i] = f32_to_bf16(qf[i]);
    copy(q, qb.data());

    const float scale = 1.0f / std::sqrt(static_cast<float>(c.dim));
    const ops::GqaExecutionEnvelope envelope{1, static_cast<std::uint32_t>(pages * kPagedKVPageSize)};
    WorkspaceArena scratch(std::max<std::size_t>(256, ops::gqa_attention_history_workspace_capacity_bytes(
                                                          c.dim, c.heads, c.kv_heads, cache.dtype, envelope, 1,
                                                          c.width, c.width)));
    const auto set_positions = [&](int base) {
        std::vector<int> pos(c.width);
        for (int i = 0; i < c.width; ++i) pos[i] = base + i;
        copy(positions, pos.data());
    };
    const auto run = [&] {
        ops::gqa_attention_cached(q, positions, Tensor{}, rows, scale, cache, envelope, scratch, out, stream);
    };
    const auto fetch = [&] {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::uint16_t> bits(out.numel());
        CUDA_CHECK(cudaMemcpy(bits.data(), out.data, out.bytes(), cudaMemcpyDeviceToHost));
        return bits;
    };

    int failures = 0;
    const bool splits_here = c.history >= std::max(ks::kMinHistoryKeys, ks::kHistoryPerWidth * c.width);
    // What the host rule takes for this shape on this card: one split call eager and one in the graph, or none.
    const long long tiles = static_cast<long long>((c.width + kQueryTile - 1) / kQueryTile) * c.heads;
    const long long slots = static_cast<long long>(sms) * kCtasPerSm;
    const int pieces = ks::choose_splits(ks::kAuto, tiles, slots, c.width, c.heads, c.dim);
    const std::uint64_t expected = pieces > 1 ? 1 : 0;
    // On the RTX 5090 (170 SMs) both models' 512-wide chunks behind 32K keys split: the cases the card measures.
    failures += sms == 170 && c.history == 32768 && c.width == 512 && expected != 1;
    const std::uint64_t declined_before = declined();
    set_positions(c.history);
    ks::set_mode_for_tests(ks::kOff);
    const std::uint64_t before_off = ks::split_launches.load();
    run();
    const auto upstream = fetch();
    failures += ks::split_launches.load() != before_off;

    ks::set_mode_for_tests(ks::kAuto);
    const std::uint64_t before_on = ks::split_launches.load();
    run();
    const auto split = fetch();
    const std::uint64_t eager_launches = ks::split_launches.load() - before_on;
    // The graph is captured at a history the device rule never splits and replayed at the case's.
    set_positions(0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    set_positions(c.history);
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    const auto replay = fetch();
    const std::uint64_t captured_launches = ks::split_launches.load() - before_on - eager_launches;
    const std::uint64_t declines_here = declined() - declined_before;
    failures += replay != split;
    failures += eager_launches != expected;
    failures += captured_launches != expected;
    failures += declines_here != 0;

    // Errors against float64 over the cache's keys, on sampled (token, head) rows.
    Errors up, sp;
    std::vector<int> sample_tokens;
    for (int t = 0; t < std::min(c.width, 64); t += 5) sample_tokens.push_back(t);
    sample_tokens.push_back(c.width - 1);
    sample_tokens.push_back(c.width / 2);
    const auto cell = [&](int key, int kv) {
        return (static_cast<std::size_t>(table[key / kPagedKVPageSize]) * c.kv_heads + kv) * kPagedKVPageSize +
               key % kPagedKVPageSize;
    };
    std::vector<double> scores(keys);
    for (int t : sample_tokens) {
        for (int h = 0; h < c.heads; h += 3) {
            const int kv = h / (c.heads / c.kv_heads);
            const int last = c.history + t;
            double top = -INFINITY;
            for (int j = 0; j <= last; ++j) {
                double dot = 0.0;
                const std::size_t base = cell(j, kv) * c.dim;
                for (int d = 0; d < c.dim; ++d) {
                    dot += static_cast<double>(qf[(static_cast<std::size_t>(t) * c.heads + h) * c.dim + d]) *
                           e4m3(k_codes[base + d]);
                }
                scores[j] = dot * scale;
                top = std::max(top, scores[j]);
            }
            std::vector<double> ref(c.dim, 0.0);
            double den = 0.0;
            for (int j = 0; j <= last; ++j) {
                const double p = std::exp(scores[j] - top);
                den += p;
                const std::size_t base = cell(j, kv) * c.dim;
                for (int d = 0; d < c.dim; ++d) ref[d] += p * e4m3(v_codes[base + d]);
            }
            for (int d = 0; d < c.dim; ++d) {
                const std::size_t i = (static_cast<std::size_t>(t) * c.heads + h) * c.dim + d;
                const double want = ref[d] / den;
                const double eu = std::fabs(bf16_to_f32(upstream[i]) - want);
                const double es = std::fabs(bf16_to_f32(split[i]) - want);
                up.max = std::max(up.max, eu);
                sp.max = std::max(sp.max, es);
                up.sum2 += eu * eu;
                sp.sum2 += es * es;
                ++up.count;
                ++sp.count;
            }
        }
    }
    bool ok_bits = true, ok_bound = true, ok_live = true;
    if (!splits_here || expected == 0) {
        ok_bits = split == upstream;
    } else {
        ok_bound = sp.max <= 1.5 * up.max + 4e-3 && sp.rms() <= 1.1 * up.rms() + 1e-3;
        // The device split (the pieces summed apart): upstream's bits on every output would mean it ran unsplit.
        ok_live = split != upstream;
    }
    failures += !ok_bits + !ok_bound + !ok_live;
    std::printf("%s history=%d width=%d pieces=%d (tiles=%lld slots=%lld) split_calls expected=%llu eager=%llu "
                "captured=%llu declines=%llu device_split=%d bits_equal=%d max_err off=%.3e on=%.3e rms off=%.3e "
                "on=%.3e replay_equal=%d %s\n",
                c.name, c.history, c.width, pieces, tiles, slots, static_cast<unsigned long long>(expected),
                static_cast<unsigned long long>(eager_launches), static_cast<unsigned long long>(captured_launches),
                static_cast<unsigned long long>(declines_here), splits_here ? 1 : 0, split == upstream ? 1 : 0,
                up.max, sp.max, up.rms(), sp.rms(), replay == split ? 1 : 0, failures ? "FAIL" : "ok");

    if (bench) {
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        double mean[2] = {0.0, 0.0};
        for (int on = 0; on < 2; ++on) {
            ks::set_mode_for_tests(on ? ks::kAuto : ks::kOff);
            for (int i = 0; i < 3; ++i) run();
            CUDA_CHECK(cudaEventRecord(start, stream));
            for (int i = 0; i < 20; ++i) run();
            CUDA_CHECK(cudaEventRecord(stop, stream));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            mean[on] = 1000.0 * ms / 20.0;
        }
        std::printf("BENCH %s history=%d width=%d off_us=%.1f on_us=%.1f\n", c.name, c.history, c.width, mean[0],
                    mean[1]);
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
    ks::set_mode_for_tests(ks::kInvalid - 1);
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return failures;
}

}  // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        return 77;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    try {
        // Parse the environment once (an invalid value throws, an on value prints the log line) before the hook.
        (void)ks::mode();
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        // One stream for every case: the split keeps a workspace a stream for at most kMaxStreams streams, so a
        // stream a case would stop splitting past that count.
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        int failures = 0;
        const Case cases[] = {
            {"qwen3-8b", 128, 32, 8, 1000, 512},    // short history: not split on the device, upstream's bits
            {"qwen3-8b", 128, 32, 8, 8192, 512},
            {"qwen3-8b", 128, 32, 8, 32768, 512},
            {"qwen3-8b", 128, 32, 8, 32768 + 100, 300},  // a partial last tile
            {"qwen3-8b", 128, 32, 8, 16384, 1024},
            {"qwen3-8b", 128, 32, 8, 8192, 4096},   // a cold-size chunk: the rule keeps one piece
            {"qwen3.5-9b", 256, 16, 4, 32768, 512},
            {"qwen3.5-9b", 256, 16, 4, 2048, 512},
        };
        for (const Case& c : cases) failures += run_case(c, sms, stream, bench);
        CUDA_CHECK(cudaStreamDestroy(stream));
        std::printf("prompt KV split: %s\n", failures ? "FAIL" : "PASS");
        return failures != 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
