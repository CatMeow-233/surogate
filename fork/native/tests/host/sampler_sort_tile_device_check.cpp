// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of the sampler's column-tiled sort (ledger T148), built and run by
// fork/patches/tests/native/test_sampler_sort_tile.py.
//
// The test cuts out of the sources, into sampler_sort_tile_device_extract.inc: upstream's sort and wide-draw path as
// it stands in csrc/src/serve/ops/kernel/sampling_sorted.cuh (sampling_stage_rows, sampling_for_each_unit,
// sampling_sort_tiles_kernel, sampling_merge_keys_kernel, sampling_resident_grid, sampling_sort_launch,
// sampling_sort_local, sampling_wide_kernel, with the helpers T42's extract carries), and the fork's tile loop
// (launch_tiles and launch in surogate_fork/sampler_sort_tile.cuh). Every `kernel<<<grid, ...>>>(args)` is rewritten
// to probe_launch(kernel, probe_grid(grid, ...), args): the grid's CTAs run one after another on 256 fibers
// (sampler_block_probe.h), with a resident grid of three CTAs, so the kernels' grid-stride walks are exercised.
//
// Reference: upstream's two launches as sample_batch_launch issues them (the test pins that text in sampling.cu): the
// sort over all B columns into key arrays of B columns, then sampling_wide_kernel over B blocks. Fork: launch_tiles
// with key arrays of T columns followed by canary words up to B columns. For every case: tokens and token_counts
// equal the reference's; at each tile's wide launch, the keys it reads equal the reference's keys of those columns for
// every wide column (so the support it draws from is the same); the launches are ceil(B / T) x (sort, merges, wide) in
// column order; and no canary word changed (the tile loop never writes past T columns). The reference itself is
// checked against a host oracle: each wide column's keys, formed as the sort tile forms them and sorted with std::sort.
// Every wide column of the reference must draw a token, so the comparison is never over untouched outputs.
//
// usage: sampler_sort_tile_device_check [quick]. Output: PASS/FAIL lines, MEASURED lines, DONE <passed>/<total>.

#include "sampler_block_probe.h"

#include "surogate_fork/sampler_fp32.h"  // T42's definitions in the shared extract need it

#include <tuple>

float surogate_fork::sampler::exp2_device(float x) {
    return std::exp2(x);  // T42's route is not launched here
}

// ---------------------------------------------------------------------------------------------- stand-ins
inline ProbeDim3 gridDim{1, 1, 1};
using cudaStream_t = void*;
inline int cudaGetLastError() {
    return 0;
}
#define CUDA_CHECK(expr) ((void)(expr))
// CUDA's max for 64-bit keys (sampling_merge_keys_kernel); the probe's int overload would truncate them.
inline unsigned long long max(unsigned long long a, unsigned long long b) {
    return a > b ? a : b;
}

namespace sinfer {
struct Tensor {
    void* data = nullptr;
    int dtype = 0;
    std::int32_t ne[4] = {1, 1, 1, 1};
    std::int64_t nb[4] = {0, 0, 0, 0};
};
}  // namespace sinfer

// Warp shuffles of sampling_stage_rows: one barrier of 32 fibers a warp.
inline surogate_fork::probe::FiberBarrier* g_warp_barrier[8];
inline long long g_shuffle[256];
template <class T>
T __shfl_up_sync(unsigned, T value, int delta) {
    surogate_fork::probe::FiberBarrier& bar = *g_warp_barrier[threadIdx.x / 32];
    bar.arrive_and_wait();  // every lane has read the previous exchange
    g_shuffle[threadIdx.x] = static_cast<long long>(value);
    bar.arrive_and_wait();
    const int lane = static_cast<int>(threadIdx.x & 31u);
    return lane >= delta ? static_cast<T>(g_shuffle[threadIdx.x - delta]) : value;
}

inline int g_resident = 3;  // CTAs the "device" keeps resident: few, so every CTA strides over many units
template <class Kernel>
int cooperative_capacity_per_device(Kernel*, int, std::size_t) {
    return g_resident;
}

struct Launch {
    const void* kernel;
    unsigned grid;
};
inline std::vector<Launch> g_launches;
// Called before a wide-kernel launch: its grid, the sorted keys it reads and the output it writes.
inline std::function<void(unsigned, const unsigned long long*, const std::int32_t*)> g_wide_hook;

// Only sampling_wide_kernel's arguments (logits, const keys, int32 out, configs, ...) match the first overload.
template <class L, class C, class... Rest>
void inspect(unsigned grid, L, const unsigned long long* sorted, std::int32_t* out, C, Rest...) {
    if (g_wide_hook) g_wide_hook(grid, sorted, out);
}
template <class... A>
void inspect(unsigned, A...) {}

template <class G>
unsigned probe_grid(G grid, int, int, cudaStream_t) {
    return static_cast<unsigned>(grid);
}
template <class Kernel, class... Args>
void probe_launch(Kernel* kernel, unsigned grid, Args... args) {
    g_launches.push_back({reinterpret_cast<const void*>(kernel), grid});
    inspect(grid, args...);
    gridDim = {grid, 1, 1};
    for (unsigned b = 0; b < grid; ++b) {
        run_block([&] { kernel(args...); }, {b, 0, 0});
    }
}

namespace surogate_fork::sampler {
template <class Kernel>
Kernel* select(Kernel* upstream) {  // T42 off: upstream's kernel
    return upstream;
}
}  // namespace surogate_fork::sampler

#define __shared__ static
#include "sampler_sort_tile_device_extract.inc"
#undef __shared__

namespace so = sinfer::ops;
namespace st = surogate_fork::sort_tile;
using so::SamplingConfig;

static constexpr int kPurpose = 1;
static constexpr unsigned long long kCanary = 0xC0DEC0DEC0DEC0DEull;

// ---------------------------------------------------------------------------------------------- cases
struct Case {
    std::string name;
    int domain = 0;
    int batch = 0;
    int tile = 0;
    bool no_wide_middle = false;  // columns [16, 32) greedy: a tile with nothing to sort
};

struct Inputs {
    int domain = 0, physical = 0, batch = 0;
    std::vector<float> logits;               // [physical x batch], BF16-rounded
    std::vector<SamplingConfig> configs;     // token_counts patched per run
    std::vector<std::vector<int>> counts;    // per column, for the penalty columns
    std::vector<std::int32_t> positions;
};

static Inputs make_inputs(const Case& c, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    Inputs in;
    in.domain = c.domain;
    in.physical = c.domain + 3;
    in.batch = c.batch;
    in.logits.assign(static_cast<std::size_t>(in.physical) * c.batch, 99.0f);  // padding past domain: never read
    in.configs.resize(c.batch);
    in.counts.resize(c.batch);
    in.positions.resize(c.batch);
    for (int col = 0; col < c.batch; ++col) {
        const int kind = col % 7;
        for (int v = 0; v < c.domain; ++v) {
            float x = 2.0f * gauss(rng);
            if (kind == 2) x = static_cast<float>(static_cast<int>(x * 2.0f)) * 0.5f;  // many ties
            in.logits[static_cast<std::size_t>(col) * in.physical + v] = probe_bf16(x);
        }
        if (kind == 4) {  // non-finite tokens
            for (int v = 3; v < c.domain; v += 41) in.logits[static_cast<std::size_t>(col) * in.physical + v] = -INFINITY;
        }
        SamplingConfig cfg{};
        cfg.seed = 1000003ull * static_cast<unsigned long long>(col) + seed;
        switch (kind) {
            case 0: cfg.temperature = 1.0f; cfg.top_k = 64; cfg.top_p = 0.95f; break;         // Gemma defaults
            case 1: cfg.temperature = 0.0f; break;                                             // greedy
            case 2: cfg.temperature = 0.6f; cfg.top_p = 0.9f; break;                           // Llama defaults
            case 3: cfg.temperature = 0.7f; cfg.top_k = 20; break;                             // candidate route
            case 4: cfg.temperature = 1.0f; cfg.top_k = 300; cfg.min_p = 0.02f; break;         // wide, min_p
            case 5: cfg.temperature = 1.0f; break;                                             // untruncated
            default:                                                                           // wide, penalties
                cfg.temperature = 0.8f; cfg.top_k = 1000; cfg.top_p = 0.97f;
                cfg.frequency_penalty = 0.3f; cfg.presence_penalty = 0.2f; cfg.repetition_penalty = 1.1f;
                in.counts[col].assign(c.domain, 0);
                for (int i = 0; i < 400; ++i) in.counts[col][static_cast<std::size_t>(rng() % c.domain)] += 1;
                break;
        }
        if (c.no_wide_middle && col >= 16 && col < 32) cfg = SamplingConfig{};
        in.configs[col] = cfg;
        in.positions[col] = static_cast<std::int32_t>(rng() % 100000);
    }
    return in;
}

struct Result {
    std::vector<std::int32_t> out;
    std::vector<std::vector<int>> counts;
    std::vector<unsigned long long> keys;  // reference: the final sorted keys of every column
    std::vector<Launch> launches;
    int key_mismatches = 0;    // fork: wide columns whose keys differ from the reference's at the draw
    int checked_columns = 0;
    int canary_hits = 0;
    int out_misses = 0;        // wide launches whose output does not start at the tile's first column
};

static so::SamplingWorkspace scratch_of(std::vector<unsigned long long>& a, std::vector<unsigned long long>& b) {
    so::SamplingWorkspace s{};
    s.sort_keys_a = a.data();
    s.sort_keys_b = b.data();
    return s;
}

static Result run(const Inputs& in, int tile, const std::vector<unsigned long long>* reference_keys,
                  bool through_launch = false) {
    Result r;
    const std::size_t words = static_cast<std::size_t>(in.domain) * in.batch;
    std::vector<unsigned long long> a(words, kCanary), b(words, kCanary);
    std::vector<SamplingConfig> configs = in.configs;
    r.counts = in.counts;
    for (int col = 0; col < in.batch; ++col) {
        if (!r.counts[col].empty()) configs[col].token_counts = r.counts[col].data();
    }
    r.out.assign(in.batch, -7);
    std::vector<float> logits = in.logits;
    sinfer::Tensor tensor;
    tensor.data = logits.data();
    tensor.ne[0] = in.physical;
    tensor.ne[1] = in.batch;
    g_launches.clear();
    g_wide_hook = nullptr;
    if (tile == 0) {
        // Upstream's launches as sample_batch_launch issues them (pinned by the test).
        const auto* sorted = so::sampling_sort_launch(tensor, in.domain, configs.data(), nullptr, nullptr, 1, in.batch,
                                                      scratch_of(a, b),
                                                      static_cast<size_t>(in.domain) * sizeof(unsigned long long), nullptr);
        probe_launch(so::sampling_wide_kernel, static_cast<unsigned>(in.batch),
                     static_cast<const float*>(tensor.data), sorted, r.out.data(), configs.data(), in.positions.data(),
                     kPurpose, in.domain, in.physical);
        r.keys.assign(sorted, sorted + words);
    } else {
        g_wide_hook = [&](unsigned grid, const unsigned long long* sorted, const std::int32_t* out) {
            const long first = out - r.out.data();
            if (first < 0 || first >= in.batch || first % tile != 0) {
                ++r.out_misses;
                return;
            }
            for (unsigned j = 0; j < grid && first + static_cast<long>(j) < in.batch; ++j) {
                const int col = static_cast<int>(first) + static_cast<int>(j);
                if (!so::sampling_filtered_wide(in.configs[col])) continue;
                ++r.checked_columns;
                const auto* mine = sorted + static_cast<std::size_t>(j) * in.domain;
                const auto* ref = reference_keys->data() + static_cast<std::size_t>(col) * in.domain;
                if (!std::equal(mine, mine + in.domain, ref)) ++r.key_mismatches;
            }
        };
        if (through_launch) {
            const bool ran = st::launch(tensor, r.out.data(), in.domain, configs.data(), in.positions.data(), kPurpose,
                                        in.batch, scratch_of(a, b), nullptr);
            if (!ran) r.out_misses += 1000;
        } else {
            st::launch_tiles(tile, tensor, r.out.data(), in.domain, configs.data(), in.positions.data(), kPurpose,
                             in.batch, scratch_of(a, b), nullptr);
        }
        const std::size_t booked = static_cast<std::size_t>(in.domain) * tile;
        for (std::size_t i = booked; i < words; ++i) {
            r.canary_hits += (a[i] != kCanary) + (b[i] != kCanary);
        }
        g_wide_hook = nullptr;
    }
    r.launches = g_launches;
    return r;
}

static int merges_of(int domain) {
    int n = 0;
    for (long long run = so::kSamplerSortTile; run < domain; run *= 2) ++n;
    return n;
}

static bool sequence_ok(const Result& r, int domain, int batch, int tile, std::string& why) {
    const auto* sort = reinterpret_cast<const void*>(&so::sampling_sort_tiles_kernel);
    const auto* merge = reinterpret_cast<const void*>(&so::sampling_merge_keys_kernel);
    const auto* wide = reinterpret_cast<const void*>(&so::sampling_wide_kernel);
    std::size_t i = 0;
    for (int first = 0; first < batch; first += tile) {
        const unsigned width = static_cast<unsigned>(std::min(tile, batch - first));
        if (i >= r.launches.size() || r.launches[i++].kernel != sort) { why = "no sort at column " + std::to_string(first); return false; }
        for (int m = 0; m < merges_of(domain); ++m) {
            if (i >= r.launches.size() || r.launches[i++].kernel != merge) { why = "merge missing"; return false; }
        }
        if (i >= r.launches.size() || r.launches[i].kernel != wide || r.launches[i].grid != width) {
            why = "wide launch of tile " + std::to_string(first);
            return false;
        }
        ++i;
    }
    if (i != r.launches.size()) { why = "extra launches"; return false; }
    return true;
}

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    for (auto& bar : g_warp_barrier) bar = new surogate_fork::probe::FiberBarrier(32);

    std::vector<Case> cases = {
        {"V4099_B17_T16", 4099, 17, 16},
        {"V4099_B40_T16", 4099, 40, 16, true},
        {"V5000_B128_T16", 5000, 128, 16},
        {"V5000_B65_T32", 5000, 65, 32},
        {"V5000_B128_T64", 5000, 128, 64},
        {"V33000_B40_T16", 33000, 40, 16},
    };
    if (!quick) {
        cases.push_back({"V151936_B24_T16", 151936, 24, 16});
        cases.push_back({"V248077_B20_T16", 248077, 20, 16});
    }

    int token_fail = 0, count_fail = 0, key_fail = 0, seq_fail = 0, canary_fail = 0, draws = 0, wide_draws = 0;
    int keyed_columns = 0, oracle_fail = 0, oracle_columns = 0;
    std::string token_first, key_first, seq_first, canary_first;
    for (std::size_t k = 0; k < cases.size(); ++k) {
        const Case& c = cases[k];
        const Inputs in = make_inputs(c, 7919 + k);
        const Result ref = run(in, 0, nullptr);
        // Oracle for the stand-ins: every wide column's keys, formed as the sort tile forms them and sorted on the host,
        // must be what upstream's tile sort and merge passes produced under the probe.
        for (int col = 0; col < c.batch; ++col) {
            if (!so::sampling_filtered_wide(in.configs[col])) continue;
            SamplingConfig cfg = in.configs[col];
            if (!in.counts[col].empty()) cfg.token_counts = const_cast<int*>(in.counts[col].data());
            std::vector<unsigned long long> keys(c.domain);
            for (int v = 0; v < c.domain; ++v) {
                const float x = so::sampling_adjusted_logit(in.logits[static_cast<std::size_t>(col) * in.physical + v], v,
                                                            cfg, nullptr, 0);
                keys[v] = std::isfinite(x) ? so::sampling_sort_key(x, v) : 0;
            }
            std::sort(keys.begin(), keys.end(), std::greater<unsigned long long>());
            ++oracle_columns;
            if (!std::equal(keys.begin(), keys.end(), ref.keys.begin() + static_cast<std::ptrdiff_t>(col) * c.domain)) {
                ++oracle_fail;
            }
        }
        const Result fork = run(in, c.tile, &ref.keys);
        for (int col = 0; col < c.batch; ++col) {
            ++draws;
            wide_draws += so::sampling_filtered_wide(in.configs[col]) ? 1 : 0;
        }
        bool drawn = true;  // the reference drew every wide column (a check over untouched outputs proves nothing)
        for (int col = 0; col < c.batch; ++col) {
            if (so::sampling_filtered_wide(in.configs[col]) && (ref.out[col] < 0 || ref.out[col] >= c.domain)) drawn = false;
        }
        if (fork.out != ref.out || fork.out_misses || !drawn) {
            ++token_fail;
            if (token_first.empty()) token_first = c.name;
        }
        if (fork.counts != ref.counts) ++count_fail;
        keyed_columns += fork.checked_columns;
        if (fork.key_mismatches) {
            ++key_fail;
            if (key_first.empty()) key_first = c.name + " (" + std::to_string(fork.key_mismatches) + " columns)";
        }
        std::string why;
        if (!sequence_ok(fork, c.domain, c.batch, c.tile, why)) {
            ++seq_fail;
            if (seq_first.empty()) seq_first = c.name + ": " + why;
        }
        if (fork.canary_hits) {
            ++canary_fail;
            if (canary_first.empty()) canary_first = c.name + " (" + std::to_string(fork.canary_hits) + " words)";
        }
        std::printf("MEASURED case %s launches upstream=%zu tiled=%zu\n", c.name.c_str(), ref.launches.size(),
                    fork.launches.size());
        std::fflush(stdout);
    }
    const std::string n = std::to_string(cases.size()) + " cases, " + std::to_string(draws) + " draws (" +
                          std::to_string(wide_draws) + " wide)";
    report("reference_sort_is_a_full_sort", oracle_fail == 0 && oracle_columns == wide_draws,
           std::to_string(oracle_columns) + " wide columns against std::sort, " + std::to_string(oracle_fail) + " differ");
    report("tiled_draw_is_upstreams_token", token_fail == 0, n + (token_first.empty() ? "" : ", first: " + token_first));
    report("tiled_draw_counts_like_upstream", count_fail == 0, std::to_string(count_fail) + " cases differ");
    report("each_tile_reads_upstreams_sorted_keys", key_fail == 0 && keyed_columns == wide_draws,
           std::to_string(keyed_columns) + " wide columns compared" + (key_first.empty() ? "" : ", first: " + key_first));
    report("launches_are_the_tiles_in_column_order", seq_fail == 0, seq_first);
    report("no_write_past_the_booked_tile", canary_fail == 0, canary_first);

    // The switch as sample_batch_launch reads it: SUROGATE_FORK_SERVE_SORT_TILE=16 before the first read.
    setenv(st::kSwitch, "16", 1);
    {
        const Case c{"V4099_B33_switch", 4099, 33, 16};
        const Inputs in = make_inputs(c, 31);
        const Result ref = run(in, 0, nullptr);
        const Result fork = run(in, 16, &ref.keys, true);
        std::string why;
        const bool ok = fork.out == ref.out && fork.out_misses == 0 && fork.key_mismatches == 0 &&
                        sequence_ok(fork, c.domain, c.batch, 16, why) && fork.canary_hits == 0;
        sinfer::Tensor t;
        t.ne[0] = 4099;
        t.ne[1] = 16;
        g_launches.clear();
        const bool narrow = st::launch(t, nullptr, 4099, nullptr, nullptr, kPurpose, 16, {}, nullptr);
        const bool small = st::launch(t, nullptr, 1024, nullptr, nullptr, kPurpose, 40, {}, nullptr);
        const bool none = g_launches.empty();
        report("launch_reads_the_switch", ok && !narrow && !small && none && st::sort_columns(128) == 16 &&
                                              st::sort_columns(16) == 16 && st::sort_columns(9) == 9,
               "B=33 tiled through launch(); B=16 and V=1024 left to upstream" + (why.empty() ? "" : ", " + why));
    }
    return finish_report();
}
