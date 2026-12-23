// Host check of ledger T115's dQ tile mapping (fork/native/src/flash_intgrid/flash_intgrid_tile.h), built
// by fork/patches/tests/native/test_flash_intgrid.py with a C++ compiler against a fetched FlashAttention-2
// and CUTLASS copy (FA2's kernel traits are CuTe types, so they run on the host). For the kernel traits of
// each of the eight kernel units it runs, for every thread of the block and every element of its fragment:
//   epilogue: value value_coords(t)(i) of key block c, scaled by the grid of the value's own row, added as an
//             int32 at FA2's address accum_coords(t)(i) (head 1 of 2 heads, so the head offset is exercised)
//   convert:  address accum_coords(t)(i) read back as value value_coords(t)(i), with that row's scale
// and requires that every dQ element of the document's rows equals the direct per-element computation
// (same partials, same row grid, same conversion formula) bit for bit, that both partitions cover the tile
// exactly once, and that no add overflows. Rows have grids from 2^-20 to 2^126 (a zero-gradient row), and
// the last tile of a document is partial. It also runs the mapping the first version of the kernel used
// (scale by the address row, read the buffer row-major) and prints how many elements that gets wrong.
// Exit status 0 when every check passes.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kernel_traits.h"

#include "flash_intgrid_tile.h"
#include "surogate_fork/flash_intgrid_arith.h"

namespace fi = surogate_fork::flash_intgrid;

static int g_fail = 0;

static float bf16_round(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}

static std::int32_t rn_int(float v) {
    return static_cast<std::int32_t>(std::nearbyint(v));
}

static bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, 4) == 0;
}

struct Result {
    long wrong = 0, compared = 0, overflow = 0;
};

// One m-block tile of `rows` document rows (rows < kBlockM: a partial last tile) of head 1 of 2. `new_map`
// selects the kernel's mapping; false runs the first version's (address row scale, row-major read).
template <class KT>
static Result run_tile(int rows, int d, std::mt19937& rng, bool new_map) {
    using namespace cute;
    constexpr int M = KT::kBlockM, D = KT::kHeadDim, kThreads = KT::kNThreads;
    constexpr int kHeads = 2, kHead = 1, kBlocks = 3;
    const int stride = kHeads * D;  // accumulator row stride h * d_rounded (d_rounded == kHeadDim)
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> mag(-20, 20);
    // Row grids: from the arithmetic's own exponent rule on random row norms; one zero-gradient row.
    std::vector<float> scale(M, 0.0f);
    std::vector<float> row_mag(M, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const bool zero = (r == rows / 2);
        const float a = zero ? 0.0f : std::ldexp(1.0f, mag(rng));
        row_mag[r] = a;
        scale[r] = fi::row_scale(a * a, 1.0f, 1.0f);  // b = c = 1: the bound is 4a
    }
    // Partials per key block: |x| below the row's magnitude (0 for the zero row and past the document).
    std::vector<float> x(static_cast<size_t>(kBlocks) * M * D, 0.0f);
    for (int c = 0; c < kBlocks; ++c)
        for (int r = 0; r < rows; ++r)
            for (int k = 0; k < D; ++k) x[(static_cast<size_t>(c) * M + r) * D + k] = u(rng) * row_mag[r] / kBlocks;
    std::vector<std::int64_t> acc(static_cast<size_t>(M) * stride, 0);
    std::vector<int> value_seen(M * D, 0), addr_seen(M * D, 0);
    Result res;
    for (int c = 0; c < kBlocks; ++c) {
        for (int t = 0; t < kThreads; ++t) {
            const auto vc = fi::tile::value_coords<KT>(t);
            const auto ac = fi::tile::accum_coords<KT>(t);
            if (int(size(vc)) != int(size(ac))) {
                std::printf("FAIL: fragment sizes differ\n");
                ++g_fail;
                return res;
            }
            for (int i = 0; i < int(size(vc)); ++i) {
                const int rv = get<0>(vc(i)), cv = get<1>(vc(i)), ra = get<0>(ac(i)), ca = get<1>(ac(i));
                if (c == 0) {
                    ++value_seen[rv * D + cv];
                    ++addr_seen[ra * D + ca];
                }
                const float s = new_map ? scale[rv] : scale[ra];
                const float v = x[(static_cast<size_t>(c) * M + rv) * D + cv] * s;
                if (fi::scaled_out_of_range(v)) ++res.overflow;
                std::int64_t& slot = acc[static_cast<size_t>(ra) * stride + kHead * D + ca];
                slot += rn_int(v);
                if (slot >= 2147483648LL || slot < -2147483648LL) ++res.overflow;
            }
        }
    }
    for (int e = 0; e < M * D; ++e) {
        if (value_seen[e] != 1 || addr_seen[e] != 1) {
            std::printf("FAIL: element %d covered %d times by the values, %d by the addresses\n", e, value_seen[e],
                        addr_seen[e]);
            ++g_fail;
            return res;
        }
    }
    const float softmax_scale = 0.125f;
    std::vector<float> out(static_cast<size_t>(M) * D, 0.0f);
    if (new_map) {
        for (int t = 0; t < kThreads; ++t) {
            const auto vc = fi::tile::value_coords<KT>(t);
            const auto ac = fi::tile::accum_coords<KT>(t);
            for (int i = 0; i < int(size(vc)); ++i) {
                const int rv = get<0>(vc(i)), cv = get<1>(vc(i)), ra = get<0>(ac(i)), ca = get<1>(ac(i));
                const auto a = static_cast<std::int32_t>(acc[static_cast<size_t>(ra) * stride + kHead * D + ca]);
                out[static_cast<size_t>(rv) * D + cv] =
                    bf16_round(fi::convert_value(a, fi::inverse_scale(scale[rv]), softmax_scale));
            }
        }
    } else {
        for (int r = 0; r < M; ++r)
            for (int k = 0; k < D; ++k) {
                const auto a = static_cast<std::int32_t>(acc[static_cast<size_t>(r) * stride + kHead * D + k]);
                out[static_cast<size_t>(r) * D + k] = bf16_round(fi::convert_value(a, fi::inverse_scale(scale[r]), softmax_scale));
            }
    }
    // The direct computation of each element: its own partials on its own row grid.
    for (int r = 0; r < rows; ++r) {
        const float inv = fi::inverse_scale(scale[r]);
        for (int k = 0; k < d; ++k) {
            std::int32_t s = 0;
            for (int c = 0; c < kBlocks; ++c) s += rn_int(x[(static_cast<size_t>(c) * M + r) * D + k] * scale[r]);
            const float want = bf16_round(fi::convert_value(s, inv, softmax_scale));
            ++res.compared;
            if (!same_bits(out[static_cast<size_t>(r) * D + k], want)) ++res.wrong;
        }
    }
    // The other head's columns stay untouched.
    for (int r = 0; r < M; ++r)
        for (int k = 0; k < D; ++k)
            if (acc[static_cast<size_t>(r) * stride + k] != 0) {
                std::printf("FAIL: head 0 written at (%d,%d)\n", r, k);
                ++g_fail;
                return res;
            }
    return res;
}

template <class KT>
static void check_unit(const char* name, std::mt19937& rng) {
    constexpr int M = KT::kBlockM, D = KT::kHeadDim;
    long wrong = 0, compared = 0, overflow = 0, old_wrong = 0, old_compared = 0, old_overflow = 0;
    for (int rows : {M, 37, 1}) {
        for (int d : {D, D - 16}) {
            const Result r = run_tile<KT>(rows, d, rng, true);
            wrong += r.wrong;
            compared += r.compared;
            overflow += r.overflow;
            const Result o = run_tile<KT>(rows, d, rng, false);
            old_wrong += o.wrong;
            old_compared += o.compared;
            old_overflow += o.overflow;
        }
    }
    if (wrong != 0 || overflow != 0) {
        std::printf("FAIL %s: %ld of %ld dQ elements differ from the direct computation, %ld overflows\n", name, wrong,
                    compared, overflow);
        ++g_fail;
    }
    std::printf("tile %s (%dx%d, %d threads): %ld of %ld elements exact; first-version mapping wrong at %ld of %ld "
                "(%ld out-of-range adds)\n",
                name, M, D, KT::kNThreads, compared - wrong, compared, old_wrong, old_compared, old_overflow);
}

int main() {
    std::mt19937 rng(1151);
    using T = cutlass::bfloat16_t;
    // The traits of fork/native/src/flash_intgrid/flash_intgrid_bwd_hdim*_{causal,local}.cu.
    check_unit<Flash_bwd_kernel_traits<64, 64, 128, 8, 2, 4, 4, true, false, T>>("hdim64", rng);
    check_unit<Flash_bwd_kernel_traits<96, 64, 128, 8, 2, 4, 4, true, false, T>>("hdim96", rng);
    check_unit<Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, T>>("hdim128", rng);
    check_unit<Flash_bwd_kernel_traits<256, 64, 32, 8, 4, 1, 2, true, true, T>>("hdim256", rng);
    std::printf("%s (%d failures)\n", g_fail ? "TILE CHECK FAILED" : "TILE CHECK PASSED", g_fail);
    return g_fail ? 1 : 0;
}
