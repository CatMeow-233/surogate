// Host check for ledger T95 and T96 (decode attention on all SMs). Compiled by nvcc as host code
// (it includes the kernels' header, csrc/src/serve/ops/kernel/gqa_attention_decode.cuh, for the
// partition tables and the launch capacity the kernels and the launcher use) and run without a GPU
// by fork/patches/tests/native/test_gqa_decode_partitions.py. Cases (argv[1]):
//
//   switches     the two switch parsers and the device rule (surogate_fork/gqa_decode_partitions.h)
//   tables       every table tiles the keys: contiguous, 128-aligned, at most 2048 keys a partition
//                (the kernel's 64-entry page list and QSA's 512-block list), the tables agree where
//                the fork says they do
//   capacity     the launch capacity bounds every row's active partitions in its envelope
//   merge        a model of the partial kernel and the reducer (the kernel's per-tile online softmax,
//                P rounded to BF16, the reducer's in-order merge), against an fp64 oracle; batch
//                invariance (B=1 against B=8 with other rows and another split capacity); bits equal
//                across tables below 4096 keys
//   ring         the ring's schedule replayed against the plain loop (each iteration reads its own
//                tile, landed, from the slot it was staged into; no stage overwrites an unread
//                slot), its capability rule against the shared-memory sizes of the registered
//                decode shapes, its one-wave rule, and which bench launches it takes
//
// The model is not the device code: it shares the tables, the capacity and the merge order with it,
// not the MMA rounding. GPU bits and time are checked on the card (fork/card/experiments.toml).

#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "surogate_fork/gqa_decode_partitions.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace parts = surogate_fork::gqa_decode_partitions;
using sinfer::ops::gqa_key_partition_begin_in;
using sinfer::ops::gqa_key_partition_in;
using sinfer::ops::gqa_small_t_partition_capacity;

int g_failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

template <class F>
bool throws_naming(F&& f, const char* name) {
    try {
        f();
    } catch (const std::invalid_argument& error) {
        return std::strstr(error.what(), name) != nullptr;
    }
    return false;
}

// ------------------------------------------------------------------------------------- switches
void check_switches() {
    expect(parts::fine_switch_table(nullptr) == parts::kDefaultTable, "fine: unset");
    expect(parts::fine_switch_table("") == parts::kDefaultTable, "fine: empty");
    expect(parts::fine_switch_table("0") == parts::kDefaultTable, "fine: 0");
    expect(parts::fine_switch_table("1") == parts::kFineTable, "fine: 1");
    expect(parts::fine_switch_table("long") == parts::kLongTable, "fine: long");
    for (const char* bad : {"2", "yes", "true", "LONG", " 1", "1 "}) {
        expect(throws_naming([&] { (void)parts::fine_switch_table(bad); }, parts::kFineSwitch),
               std::string("fine: rejects ") + bad);
    }
    expect(!parts::ring_switch_value(nullptr), "ring: unset");
    expect(!parts::ring_switch_value(""), "ring: empty");
    expect(!parts::ring_switch_value("0"), "ring: 0");
    expect(parts::ring_switch_value("1"), "ring: 1");
    for (const char* bad : {"2", "on", "true", "long"}) {
        expect(throws_naming([&] { (void)parts::ring_switch_value(bad); }, parts::kRingSwitch),
               std::string("ring: rejects ") + bad);
    }
    for (int table : {0, 1, 2}) {
        expect(parts::device_table(9, 0, table) == parts::kFineTable, "Hopper keeps its fine table");
        expect(parts::device_table(12, 0, table) == table, "sm_120 follows the switch");
        expect(parts::device_table(12, 1, table) == table, "sm_121 follows the switch");
        expect(parts::device_table(8, 9, table) == parts::kDefaultTable, "sm_89 default");
        expect(parts::device_table(9, 1, table) == parts::kDefaultTable, "cc 9.1 default");
        expect(parts::device_table(10, 0, table) == parts::kDefaultTable, "sm_100 default");
    }
    // The host gate: the default table without a device, else the device rule for this device and
    // this process's switch; the upstream one-argument forms follow it.
    int device = 0;
    int expected = parts::kDefaultTable;
    if (cudaGetDevice(&device) == cudaSuccess) {
        int major = 0;
        int minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
        expected = parts::device_table(major, minor, parts::fine_switch());
    }
    const int table = sinfer::ops::detail::gqa_host_partition_table();
    expect(table == expected, "host gate");
    expect(sinfer::ops::gqa_key_partition(20000) == gqa_key_partition_in(20000, table) &&
               sinfer::ops::gqa_key_partition_begin(200) == gqa_key_partition_begin_in(200, table),
           "one-argument forms follow the host table");
}

// ------------------------------------------------------------------------------------- tables
constexpr int kMaxKey = 1 << 21;  // 2M keys

void check_tables() {
    for (int table : {0, 1, 2}) {
        const int last = gqa_key_partition_in(kMaxKey - 1, table);
        int previous_end = 0;
        int widest       = 0;
        for (int p = 0; p <= last; ++p) {
            const int begin = gqa_key_partition_begin_in(p, table);
            const int end   = gqa_key_partition_begin_in(p + 1, table);
            if (begin != previous_end || end <= begin || begin % 128 != 0 || end - begin > 2048) {
                expect(false, "table " + std::to_string(table) + " partition " + std::to_string(p) +
                                  " [" + std::to_string(begin) + ", " + std::to_string(end) + ")");
                break;
            }
            // Every key of [begin, end) maps back to p (probe both ends and the middle).
            for (int key : {begin, (begin + end) / 2, end - 1}) {
                if (gqa_key_partition_in(key, table) != p) {
                    expect(false, "table " + std::to_string(table) + " key " + std::to_string(key));
                }
            }
            widest       = end - begin > widest ? end - begin : widest;
            previous_end = end;
        }
        // Pages: a partition starting on a 32-key tile spans at most (2048 / 64) + 1 pages, inside
        // the kernel's 64-entry list; QSA: 2048 / 4 blocks inside its 512-entry list.
        expect(widest <= 2048 && widest / 64 + 1 <= 64 && widest / 4 <= 512, "partition width");
    }
    for (int key = 0; key < kMaxKey; key += 1) {
        const int d = gqa_key_partition_in(key, 0);
        const int f = gqa_key_partition_in(key, 1);
        const int l = gqa_key_partition_in(key, 2);
        if (key < 4096 && !(d == f && f == l)) { expect(false, "tables agree below 4096"); break; }
        if (key < 65536 && f != l) { expect(false, "fine and long agree below 64K"); break; }
        if (key >= 4096 && key < 16384 && d == f && key >= 4096 + 128) {
            // Default partitions are 512 keys here, fine ones 128: they must differ past the first.
            expect(false, "default and fine differ between 4K and 16K");
            break;
        }
    }
    // Upstream's Hopper table, value by value (from the upstream source before the fork).
    expect(gqa_key_partition_in(16383, 1) == 127 && gqa_key_partition_in(16384, 1) == 128 &&
               gqa_key_partition_in(65535, 1) == 319 && gqa_key_partition_in(65536, 1) == 320 &&
               gqa_key_partition_in(65536 + 2047, 1) == 320 &&
               gqa_key_partition_in(65536 + 2048, 1) == 321,
           "fine table is Hopper's");
    expect(gqa_key_partition_in(4095, 0) == 31 && gqa_key_partition_in(4096, 0) == 32 &&
               gqa_key_partition_in(16383, 0) == 55 && gqa_key_partition_in(16384, 0) == 56 &&
               gqa_key_partition_in(16384 + 2048, 0) == 57,
           "default table is upstream's");
    expect(gqa_key_partition_in(65536 + 511, 2) == 320 && gqa_key_partition_in(65536 + 512, 2) == 321,
           "long table: 512 past 64K");
}

// ------------------------------------------------------------------------------------- capacity
// The active partitions of a row whose tile spans [first_pos, last_pos]: the kernel's and the
// reducer's expression.
int active_partitions(int first_pos, int last_pos, int window, int table) {
    const int key_lo = window <= 0 ? 0 : (first_pos - window + 1 > 0 ? first_pos - window + 1 : 0);
    return gqa_key_partition_in(last_pos, table) + 1 - gqa_key_partition_in(key_lo, table);
}

// The launcher's envelope span (gqa_small_t_launch_capacity, BF16/e4m3).
std::uint32_t envelope_span(std::uint32_t max_visible, int window, int tokens) {
    if (window <= 0) { return max_visible; }
    const std::uint32_t windowed = static_cast<std::uint32_t>(window + tokens - 1 + 127);
    return windowed < max_visible ? windowed : max_visible;
}

void check_capacity() {
    std::mt19937 rng(95);
    for (int table : {0, 1, 2}) {
        for (int trial = 0; trial < 20000; ++trial) {
            const std::uint32_t max_visible = 1 + rng() % (trial % 3 == 0 ? 4096 : 1u << 20);
            const int window = trial % 4 == 0 ? static_cast<int>(1 + rng() % 8192) : 0;
            const int tokens = 1 + static_cast<int>(rng() % 6);
            const int capacity = gqa_small_t_partition_capacity(
                max_visible, envelope_span(max_visible, window, tokens), table);
            // Any row of this envelope: its last key is below max_visible.
            const int last_pos  = static_cast<int>(rng() % max_visible);
            const int first_pos = last_pos - (tokens - 1) < 0 ? 0 : last_pos - (tokens - 1);
            const int active    = active_partitions(first_pos, last_pos, window, table);
            if (active > capacity || active < 1) {
                expect(false, "capacity table " + std::to_string(table) + " max " +
                                  std::to_string(max_visible) + " window " + std::to_string(window) +
                                  " active " + std::to_string(active) + " > " +
                                  std::to_string(capacity));
                break;
            }
        }
    }
    // The split capacity at a few contexts, as the docs quote it.
    const int contexts[] = {4096, 8192, 16384, 32768, 65536, 131072};
    for (int table : {0, 1, 2}) {
        std::printf("capacity table %d:", table);
        for (int context : contexts) {
            std::printf(" %dK=%d", context / 1024,
                        gqa_small_t_partition_capacity(context, context, table));
        }
        std::printf("\n");
    }
}

// ------------------------------------------------------------------------------------- merge
float bf16_round(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    bits &= 0xffff0000u;
    float y;
    std::memcpy(&y, &bits, 4);
    return y;
}

struct Row {
    int head_dim;
    int first_pos;
    int last_pos;  // this model: one token, first_pos == last_pos
    int window;
    std::vector<float> q;     // [head_dim]
    std::vector<float> k, v;  // [keys][head_dim], BF16 values
};

struct Partial {
    std::vector<float> acc;
    float m, l;
};

// One partition of the partial kernel for one query row: 32-key tiles from the tile holding
// split_start, the kernel's masks, per-tile max, exp2 of the scaled scores, P rounded to BF16 for
// P V, l and acc rescaled with fma.
Partial partial_model(const Row& row, int split_start, int split_end, float scale) {
    const int D           = row.head_dim;
    constexpr float log2e = 1.4426950408889634074f;
    Partial out{std::vector<float>(D, 0.0f), -INFINITY, 0.0f};
    const int first_tile = (split_start / 32) * 32;
    for (int k0 = first_tile; k0 < split_end; k0 += 32) {
        float score[32];
        float bm = -INFINITY;
        for (int c = 0; c < 32; ++c) {
            const int key = k0 + c;
            const bool visible = key >= split_start && key < split_end && key <= row.last_pos &&
                                 (row.window <= 0 || row.last_pos - key < row.window);
            if (!visible) {
                score[c] = -INFINITY;
                continue;
            }
            float dot = 0.0f;
            for (int d = 0; d < D; ++d) { dot = std::fma(row.q[d], row.k[key * D + d], dot); }
            score[c] = dot * scale;
            bm       = std::fmax(bm, score[c]);
        }
        const float nm    = std::fmax(out.m, bm);
        const float alpha = out.m == -INFINITY ? 0.0f : std::exp2((out.m - nm) * log2e);
        const float beta  = bm == -INFINITY ? 0.0f : std::exp2((bm - nm) * log2e);
        float p[32];
        float bl = 0.0f;
        for (int c = 0; c < 32; ++c) {
            p[c] = (bm > -INFINITY && score[c] > -INFINITY) ? std::exp2((score[c] - bm) * log2e) : 0.0f;
            bl += p[c];
        }
        out.l = std::fma(out.l, alpha, bl * beta);
        out.m = nm;
        for (int d = 0; d < D; ++d) {
            float tile = 0.0f;
            for (int c = 0; c < 32; ++c) {
                const int key = k0 + c;
                if (p[c] != 0.0f) { tile = std::fma(bf16_round(p[c]), row.v[key * D + d], tile); }
            }
            out.acc[d] = std::fma(out.acc[d], alpha, tile * beta);
        }
    }
    return out;
}

// The decode of one row: partitions into slots [0, active) of a buffer of `capacity` slots, then the
// reducer's merge (head max; normalizer and numerators summed in slot order, the empty slots
// skipped), as gqa_attention_small_t_reduce_output_kernel does.
std::vector<float> decode_model(const Row& row, int table, int capacity, float scale) {
    const int key_lo = row.window <= 0 ? 0
                                       : (row.first_pos - row.window + 1 > 0
                                              ? row.first_pos - row.window + 1
                                              : 0);
    const int first_partition = gqa_key_partition_in(key_lo, table);
    const int active = std::min(capacity, gqa_key_partition_in(row.last_pos, table) + 1 - first_partition);
    std::vector<Partial> slots(capacity, Partial{std::vector<float>(row.head_dim, 7.0f), 99.0f, 99.0f});
    for (int split = 0; split < active; ++split) {
        const int start = gqa_key_partition_begin_in(first_partition + split, table);
        const int end   = std::min(gqa_key_partition_begin_in(first_partition + split + 1, table),
                                   row.last_pos + 1);
        slots[split] = start >= end
                           ? Partial{std::vector<float>(row.head_dim, 0.0f), -INFINITY, 0.0f}
                           : partial_model(row, start, end, scale);
    }
    float head_m = -INFINITY;
    for (int s = 0; s < active; ++s) { head_m = std::fmax(head_m, slots[s].m); }
    std::vector<float> out(row.head_dim, 0.0f);
    if (head_m == -INFINITY) { return out; }
    float sum = 0.0f;
    std::vector<float> weight(active, 0.0f);
    for (int s = 0; s < active; ++s) {
        weight[s] = slots[s].l > 0.0f ? std::exp(slots[s].m - head_m) : 0.0f;
        if (slots[s].l > 0.0f) { sum += slots[s].l * weight[s]; }
    }
    for (int d = 0; d < row.head_dim; ++d) {
        float numerator = 0.0f;
        for (int s = 0; s < active; ++s) {
            if (slots[s].l > 0.0f) { numerator += slots[s].acc[d] * weight[s]; }
        }
        out[d] = sum > 0.0f ? numerator / sum : 0.0f;
    }
    return out;
}

std::vector<double> oracle(const Row& row, float scale) {
    const int D = row.head_dim;
    std::vector<double> s;
    double m = -INFINITY;
    for (int key = 0; key <= row.last_pos; ++key) {
        if (row.window > 0 && row.last_pos - key >= row.window) {
            s.push_back(-INFINITY);
            continue;
        }
        double dot = 0.0;
        for (int d = 0; d < D; ++d) { dot += static_cast<double>(row.q[d]) * row.k[key * D + d]; }
        s.push_back(dot * scale);
        m = std::fmax(m, s.back());
    }
    std::vector<double> out(D, 0.0);
    double l = 0.0;
    for (int key = 0; key <= row.last_pos; ++key) {
        if (s[key] == -INFINITY) { continue; }
        const double p = std::exp(s[key] - m);
        l += p;
        for (int d = 0; d < D; ++d) { out[d] += p * row.v[key * D + d]; }
    }
    for (double& x : out) { x /= l; }
    return out;
}

Row make_row(std::mt19937& rng, int head_dim, int keys, int window, float spread) {
    std::normal_distribution<float> normal(0.0f, 1.0f);
    Row row{head_dim, keys - 1, keys - 1, window, {}, {}, {}};
    row.q.resize(head_dim);
    row.k.resize(static_cast<std::size_t>(keys) * head_dim);
    row.v.resize(static_cast<std::size_t>(keys) * head_dim);
    for (float& x : row.q) { x = bf16_round(normal(rng) * spread); }
    for (float& x : row.k) { x = bf16_round(normal(rng)); }
    for (float& x : row.v) { x = bf16_round(normal(rng)); }
    return row;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void check_merge() {
    std::mt19937 rng(9596);
    const int head_dim = 64;  // the model's cost grows with D; partitions do not depend on it
    const float scale  = 1.0f / std::sqrt(static_cast<float>(head_dim));
    struct Case {
        int keys;
        int window;
    };
    const Case cases[] = {{1, 0},      {127, 0},     {129, 0},     {4095, 0},  {4097, 0},
                          {9000, 0},   {16385, 0},   {20000, 0},   {40000, 0}, {66000, 0},
                          {70000, 0},  {9000, 1024}, {20000, 4096}, {70000, 512}};
    for (const Case& c : cases) {
        const Row row = make_row(rng, head_dim, c.keys, c.window, 2.0f);
        const std::vector<double> exact = oracle(row, scale);
        double worst[3]  = {0, 0, 0};
        std::vector<float> outs[3];
        for (int table : {0, 1, 2}) {
            const std::uint32_t span = envelope_span(c.keys, c.window, 1);
            const int capacity_b1    = gqa_small_t_partition_capacity(c.keys, span, table);
            outs[table]              = decode_model(row, table, capacity_b1, scale);
            for (int d = 0; d < head_dim; ++d) {
                const double err = std::fabs(outs[table][d] - exact[d]);
                worst[table]     = err > worst[table] ? err : worst[table];
            }
            // Batch invariance: the same row inside a B=8 launch whose envelope reaches 2x further
            // (another split capacity, other rows' lengths irrelevant to this row's slots).
            const std::uint32_t band = 2u * static_cast<std::uint32_t>(c.keys) + 300u;
            const int capacity_b8    = gqa_small_t_partition_capacity(band, envelope_span(band, c.window, 1), table);
            const std::vector<float> in_batch = decode_model(row, table, capacity_b8, scale);
            expect(same_bits(outs[table], in_batch),
                   "batch invariance, table " + std::to_string(table) + " keys " + std::to_string(c.keys));
        }
        // Tolerance from P in BF16 (relative 2^-9 per probability) on unit-variance V.
        for (int table : {0, 1, 2}) {
            expect(worst[table] < 2e-2, "fp64 oracle, table " + std::to_string(table) + " keys " +
                                            std::to_string(c.keys) + " err " + std::to_string(worst[table]));
        }
        const bool same01 = same_bits(outs[0], outs[1]);
        const bool same12 = same_bits(outs[1], outs[2]);
        int bf16_diff = 0;
        for (int d = 0; d < head_dim; ++d) { bf16_diff += bf16_round(outs[0][d]) != bf16_round(outs[1][d]); }
        if (c.keys <= 4096) {
            expect(same01 && same12, "bits equal below 4096 keys, keys " + std::to_string(c.keys));
        }
        if (c.keys <= 65536 && c.window == 0) { expect(same12, "fine == long below 64K"); }
        std::printf("merge keys %6d window %5d: max|err| default %.3e fine %.3e long %.3e; "
                    "default==fine %s (bf16 outputs differing %d of %d), fine==long %s\n",
                    c.keys, c.window, worst[0], worst[1], worst[2], same01 ? "yes" : "no", bf16_diff,
                    head_dim, same12 ? "yes" : "no");
    }
}

// ------------------------------------------------------------------------------------- ring
// The width-one decode tile the launcher picks (launch_tc_partial_bf16): the resident tile for
// 256-wide heads, two warps (or a warp per 16 query rows) otherwise; its shared memory from the
// kernel's own layout structs.
template <typename Geometry>
int decode_tile_smem() {
    constexpr int kGroup = Geometry::GroupSize;
    if constexpr (Geometry::HeadDim >= 256) {
        constexpr int kRowWarps = std::min((kGroup + 15) / 16, 4);
        return sinfer::ops::GqaSmallTTcResidentSmem<Geometry, kRowWarps>::kBytes;
    } else {
        constexpr int kWarps = std::max((kGroup + 15) / 16, 2);
        return sinfer::ops::GqaSmallTTcSmem<Geometry, kWarps>::kBytes;
    }
}

template <typename Geometry>
void ring_shape(const char* name) {
    if constexpr (Geometry::HeadDim > 256) {
        // The 512-wide resident tile (at least 80.25 KB) has no room for a second 64 KB slot.
        const int smem = sinfer::ops::GqaSmallTTcResidentSmem<Geometry, 1>::kBytes;
        expect(!parts::ring_capable(Geometry::HeadDim, true, false, 1, false, smem),
               std::string("no ring at 512: ") + name);
        std::printf("ring %-13s smem %6d, no ring\n", name, smem);
        return;
    }
    const int smem  = decode_tile_smem<Geometry>();
    const bool fits = parts::ring_capable(Geometry::HeadDim, true, false, 1, false, smem);
    expect(fits, std::string("ring fits ") + name);
    std::printf("ring %-13s smem %6d -> %6d bytes\n", name, smem,
                smem + parts::ring_slot_bytes(Geometry::HeadDim));
}

// The ring's schedule replayed against the plain loop, which stages and reads tile kb in iteration
// kb. `slot` and `outstanding` are the kernel's rules (parts::ring_slot, parts::ring_outstanding);
// the kernel's text is pinned to them by fork/patches/tests/native/test_gqa_decode_partitions.py.
// The replay holds two slots and the cp.async groups in issue order, waits as cp.async.wait_group
// does (every group but the newest `outstanding` complete), and checks that each iteration reads
// tile kb, complete, from the slot that tile was staged into, and that a stage never overwrites a
// slot whose tile is not read yet (iteration kb - 1's reads end at its barrier). `fill` is the slot
// a stage writes, `read` the slot an iteration scores; the kernel takes both from ring_slot (its
// ring_slot_k). An empty string is a valid schedule; otherwise the first violation.
using RingSlot        = int (*)(int);
using RingOutstanding = int (*)(int, int);

std::string replay_ring(int key_blocks, RingSlot fill, RingSlot read, RingOutstanding outstanding) {
    struct Group {
        int tile;
        int slot;
    };
    std::vector<Group> in_flight;
    int held[2]     = {-1, -1};  // the tile each slot was last staged with
    bool landed[2]  = {false, false};
    bool read_by[2] = {true, true};  // whether that tile was read already
    const auto stage = [&](int tile) -> std::string {
        const int s = fill(tile);
        if (s != 0 && s != 1) { return "tile " + std::to_string(tile) + " has no slot"; }
        if (!read_by[s]) {
            return "tile " + std::to_string(tile) + " overwrites unread tile " + std::to_string(held[s]);
        }
        held[s]    = tile;
        landed[s]  = false;
        read_by[s] = false;
        in_flight.push_back({tile, s});
        return "";
    };
    if (key_blocks > 0) {
        if (std::string e = stage(0); !e.empty()) { return e; }
    }
    for (int kb = 0; kb < key_blocks; ++kb) {
        const int allowed = outstanding(kb, key_blocks);
        if (allowed != 0 && allowed != 1) { return "iteration " + std::to_string(kb) + " waits for " + std::to_string(allowed); }
        if (allowed == 1) {
            if (kb + 1 >= key_blocks) { return "iteration " + std::to_string(kb) + " stages past the last tile"; }
            if (std::string e = stage(kb + 1); !e.empty()) { return e; }
        }
        while (static_cast<int>(in_flight.size()) > allowed) {
            landed[in_flight.front().slot] = true;
            in_flight.erase(in_flight.begin());
        }
        const int s = read(kb);
        if ((s != 0 && s != 1) || held[s] != kb) {
            return "iteration " + std::to_string(kb) + " reads a slot without tile " + std::to_string(kb);
        }
        if (!landed[s]) { return "iteration " + std::to_string(kb) + " reads tile " + std::to_string(kb) + " in flight"; }
        read_by[s] = true;  // the barrier ending iteration kb
    }
    for (int s = 0; s < 2; ++s) {
        if (!read_by[s]) { return "tile " + std::to_string(held[s]) + " staged and never read"; }
    }
    if (!in_flight.empty()) { return "groups left in flight"; }
    return "";
}

void check_ring_schedule() {
    for (int key_blocks = 0; key_blocks <= 66; ++key_blocks) {  // 66: a 2048-key partition is 64 tiles
        const std::string error =
            replay_ring(key_blocks, parts::ring_slot, parts::ring_slot, parts::ring_outstanding);
        expect(error.empty(), "ring schedule, " + std::to_string(key_blocks) + " tiles: " + error);
    }
    // The replay rejects the schedules a slip in the rules would give.
    const RingSlot one_slot        = [](int) { return 0; };
    const RingSlot shifted         = [](int kb) { return (kb + 1) & 1; };
    const RingOutstanding no_ahead = [](int, int) { return 0; };
    const RingOutstanding always   = [](int, int) { return 1; };
    const auto& slot = parts::ring_slot;
    expect(!replay_ring(3, one_slot, one_slot, parts::ring_outstanding).empty(), "replay: one slot");
    expect(replay_ring(3, shifted, shifted, parts::ring_outstanding).empty(), "replay: either slot first");
    expect(!replay_ring(3, slot, shifted, parts::ring_outstanding).empty(), "replay: reads the other slot");
    expect(!replay_ring(3, shifted, slot, parts::ring_outstanding).empty(), "replay: fills the other slot");
    expect(!replay_ring(3, slot, slot, always).empty(), "replay: stages past the last tile");
    expect(!replay_ring(3, slot, slot, no_ahead).empty(), "replay: never stages ahead");
    // The kernel's wait test, kb + 1 < key_blocks, is this rule.
    for (int n = 0; n <= 66; ++n) {
        for (int kb = 0; kb < n; ++kb) {
            expect(parts::ring_outstanding(kb, n) == (kb + 1 < n ? 1 : 0), "ring_outstanding");
        }
    }
}

// Which width-one bench launches (sinfer_causal_softmax_attention_bench --entry append, an exact
// envelope, so splits = the capacity at the context) take the ring on an RTX 5090. The co-resident
// CTAs are an estimate of what cudaOccupancyMaxActiveBlocksPerMultiprocessor answers on the card:
// 170 SMs, 100 KB of shared memory an SM with 1 KB reserved a block, 64K registers an SM at the
// 255 registers a thread ptxas gives the ring kernels (256 allocated, 8 warps an SM), 48 warps an
// SM. The card's query decides; fork/card/experiments.toml (T96-bench-*) quotes these lines.
constexpr int kRtx5090Sms = 170;

int ring_ctas_per_sm(int smem, int warps) {
    const int by_smem  = 102400 / (smem + 1024);
    const int by_regs  = 8 / warps;
    const int by_warps = 48 / warps;
    return std::min(std::min(by_smem, by_regs), std::min(by_warps, 32));
}

template <typename Geometry>
void ring_grids(const char* name, const char* bench) {
    constexpr bool kResident = Geometry::HeadDim >= 256;
    constexpr int kGroup     = Geometry::GroupSize;
    constexpr int kRowWarps  = std::min((kGroup + 15) / 16, 4);
    constexpr int kRowParts  = kResident ? (kGroup + 16 * kRowWarps - 1) / (16 * kRowWarps) : 1;
    constexpr int kWarps     = kResident ? kRowWarps * (Geometry::HeadDim / 128)
                                         : std::max((kGroup + 15) / 16, 2);
    const int smem       = decode_tile_smem<Geometry>() + parts::ring_slot_bytes(Geometry::HeadDim);
    const int co_resident = kRtx5090Sms * ring_ctas_per_sm(smem, kWarps);
    const int contexts[]  = {2048, 4096, 8192, 16384, 32768, 65536, 131072};
    for (int table : {0, 1}) {
        for (int batch : {1, 8}) {
            std::string line = std::string("ring grids ") + bench + " (" + name + ") table " +
                               std::to_string(table) + " B=" + std::to_string(batch) + ":";
            std::string taken;
            for (int context : contexts) {
                const int splits = gqa_small_t_partition_capacity(context, context, table);
                const std::int64_t ctas =
                    static_cast<std::int64_t>(Geometry::KVHeads) * kRowParts * splits * batch;
                const bool ring = parts::ring_takes(true, ctas, co_resident);
                line += " " + std::to_string(context / 1024) + "K=" + std::to_string(ctas) + (ring ? "*" : "");
                if (ring) { taken = std::to_string(context / 1024) + "K"; }
            }
            const int first_splits = gqa_small_t_partition_capacity(2048, 2048, table);
            const bool any = parts::ring_takes(
                true, static_cast<std::int64_t>(Geometry::KVHeads) * kRowParts * first_splits * batch,
                co_resident);
            std::printf("%s (one wave %d; ring %s)\n", line.c_str(), co_resident,
                        any ? ("2K to " + taken).c_str() : "none");
        }
    }
}

void check_ring() {
    using namespace sinfer::ops;
    check_ring_schedule();
    // The geometries of the T96 bench rows and of the quick profile's Qwen3-0.6B.
    ring_grids<Gqa256_16q2>("Gqa256_16q2", "d256-h16-kv2");
    ring_grids<Gqa256_24q4>("Gqa256_24q4", "d256-h24-kv4");
    ring_grids<Gqa128_32q8>("Gqa128_32q8", "d128-h32-kv8");
    ring_grids<Gqa128_16q8>("Gqa128_16q8", "d128-h16-kv8");
#define RING_SHAPE(Name) ring_shape<Name>(#Name);
    SINFER_GQA_FOR_EACH_GEOMETRY(RING_SHAPE)
#undef RING_SHAPE
    expect(!parts::ring_capable(256, false, false, 1, false, 41216), "no ring for e4m3");
    expect(!parts::ring_capable(256, true, true, 1, false, 41216), "no ring for QSA");
    expect(parts::ring_capable(256, true, false, 2, false, 41216), "ring at two columns");
    expect(!parts::ring_capable(256, true, false, 3, false, 41216), "no ring past two columns");
    expect(!parts::ring_capable(256, true, false, 1, true, 41216), "no ring for packed lanes");
    expect(parts::ring_takes(true, 170, 170) && !parts::ring_takes(true, 171, 170) &&
               !parts::ring_takes(false, 1, 170) && !parts::ring_takes(true, 1, 0),
           "one-wave rule");
}

} // namespace

int main(int argc, char** argv) {
    const std::string which = argc > 1 ? argv[1] : "all";
    bool ran                = false;
    const auto run          = [&](const char* name, void (*fn)()) {
        if (which == "all" || which == name) {
            fn();
            ran = true;
        }
    };
    run("switches", check_switches);
    run("tables", check_tables);
    run("capacity", check_capacity);
    run("merge", check_merge);
    run("ring", check_ring);
    if (!ran) {
        std::fprintf(stderr, "unknown case %s\n", which.c_str());
        return 2;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ok %s\n", which.c_str());
    return 0;
}
