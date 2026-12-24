// Host check of ledger T115 (fork/native/include/surogate_fork/flash_intgrid_arith.h), built and run by
// fork/patches/tests/native/test_flash_intgrid.py. No GPU: it emulates the dQ part of FlashAttention-2's
// backward for one document and head the way the kernel decomposes it (per 64-key block, fp32 partials of
// bf16(dS) * K) and checks the integer-grid accumulation against an fp64 oracle:
//   1. the exponent helpers: x < 2^E(x), 2^e * 2^-e == 1, the scale is a power of two
//   2. every partial fits: sum_c |x_c| * 2^e < 2^30 / 1.96 for every row, so no int32 add overflows,
//      also for adversarial inputs that put dO along V and every |K| at its maximum
//   3. the integer sum equals the exact sum of the same partials within C/2 grid steps (the derived bound),
//      and the converted value (convert_value, the conversion kernel's formula) is within those C/2 steps
//      plus its own fp32 rounding of the exact partial sum times the softmax scale; this is the check that
//      constrains the integer path's output (a planted error of a few grid steps fails it), measured on
//      documents up to 1100 tokens on every row and on rows of a 16384-token document (C = 256)
//   4. the integer sum does not depend on the order of the adds (random permutations), while fp32 sums in
//      random orders differ (FA2's atomic path)
//   5. the bf16 dQ against the fp64 gradient: the worst row and the mean over all elements no worse than the
//      fp32 sum in order (both printed; FA2's own roundings dominate both, so this cannot tell a correct grid
//      from a slightly wrong one); and how often the bf16 dQ is more than one ulp from bf16 of the exact
//      partial sum (the grid is absolute, so small elements of a row with large |K| outliers are coarser)
//   6. special rows: dO = 0, NaN/Inf in dO, K or V, NaN in Q, bounds beyond 2^156
//   7. long documents (measured, not a pass/fail check; the test reads the lines): the mean error against fp64 of
//      the last rows of 4k-64k-token documents (head dims 128 and 256) with diffuse heads and two K channels 20x the others (RoPE/bias
//      channels of Qwen-style K), at the kernel's kBlockN for the head dim (64 for 128, 32 for 256). The grid
//      step follows max|K| over the whole document and all head dims, not the row's dQ, so its rounding over
//      C = L / kBlockN adds becomes the larger error there (ratio to the in-order fp32 sum several times 1)
// Exit status 0 when every check passes; the summary lines are read by the test.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "surogate_fork/flash_intgrid_arith.h"

namespace fi = surogate_fork::flash_intgrid;

static int g_fail = 0;
#define CHECK(cond, ...)                                  \
    do {                                                  \
        if (!(cond)) {                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                     \
            std::printf("\n");                            \
            ++g_fail;                                     \
        }                                                 \
    } while (0)

static float bf16_round(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return x;  // Inf/NaN unchanged
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float y;
    std::memcpy(&y, &u, 4);
    return y;
}

static bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, 4) == 0;
}

static std::int32_t rn_int(float v) {
    return static_cast<std::int32_t>(std::nearbyint(v));  // round half to even, as __float2int_rn
}

struct Problem {
    int L = 0, D = 0;
    std::vector<float> q, k, v, dout;  // [L, D], bf16 values
    float scale = 0.0f;
};

struct Partials {
    int C = 0;
    std::vector<int> rows;     // the emulated query rows (all rows, or a subset of a long document)
    std::vector<float> x;      // [rows, C, D] fp32 partials (0 where the block is masked)
    std::vector<double> grad;  // [rows, D] fp64 oracle of dQ (unscaled: sum_j dS_ij K_jd)
    std::vector<double> mag;   // [rows] a*b*c = ||dO_i|| max||V_j|| max|K_jd| (fp64): the scale of the row's arithmetic
    std::vector<float> do_sq;  // [rows] fp32 ||dO_i||^2 (the row-scale kernel's sum)
    float k_abs = 0.0f, v_sq = 0.0f;
};

static constexpr int kBlockN = 64;

// FA2's quantities: S in fp32 from bf16 Q and K, P = exp(S*scale - lse) in fp32, O = bf16(P V / l),
// D_i = fp32 dO_i . O_i, dP = fp32 dO_i . V_j, dS = bf16(P (dP - D)), partial_c = fp32 sum_j dS_ij K_jd.
// The oracle runs the same formulas in fp64 without any rounding (the true gradient of the bf16 inputs).
static Partials emulate(const Problem& p, std::vector<int> rows = {}) {
    const int L = p.L, D = p.D;
    Partials r;
    if (rows.empty()) {
        for (int i = 0; i < L; ++i) rows.push_back(i);
    }
    const int R = static_cast<int>(rows.size());
    r.rows = rows;
    r.C = (L + kBlockN - 1) / kBlockN;
    r.x.assign(static_cast<size_t>(R) * r.C * D, 0.0f);
    r.grad.assign(static_cast<size_t>(R) * D, 0.0);
    r.mag.assign(R, 0.0);
    r.do_sq.assign(R, 0.0f);
    std::vector<float> o(static_cast<size_t>(L) * D), lse(L);
    std::vector<double> o64(static_cast<size_t>(L) * D), lse64(L);
    for (const int i : rows) {
        double mx = -1e300;
        float mxf = -std::numeric_limits<float>::infinity();
        std::vector<double> s(i + 1);
        std::vector<float> sf(i + 1);
        for (int j = 0; j <= i; ++j) {
            double a = 0;
            float af = 0;
            for (int d = 0; d < D; ++d) {
                a += double(p.q[i * D + d]) * p.k[j * D + d];
                af = std::fma(p.q[i * D + d], p.k[j * D + d], af);
            }
            s[j] = a * p.scale;
            sf[j] = af * p.scale;
            mx = std::max(mx, s[j]);
            mxf = std::max(mxf, sf[j]);
        }
        double l = 0;
        float lf = 0;
        for (int j = 0; j <= i; ++j) {
            l += std::exp(s[j] - mx);
            lf += std::exp(sf[j] - mxf);
        }
        lse64[i] = mx + std::log(l);
        lse[i] = mxf + std::log(lf);
        for (int d = 0; d < D; ++d) {
            double acc = 0;
            float accf = 0;
            for (int j = 0; j <= i; ++j) {
                acc += std::exp(s[j] - lse64[i]) * p.v[j * D + d];
                accf += std::exp(sf[j] - lse[i]) * p.v[j * D + d];
            }
            o64[i * D + d] = acc;
            o[i * D + d] = bf16_round(accf);
        }
    }
    float kmax = 0, vmax = 0;
    for (int j = 0; j < L; ++j) {
        float vs = 0;
        for (int d = 0; d < D; ++d) {
            kmax = std::max(kmax, std::fabs(p.k[j * D + d]));
            vs = std::fma(p.v[j * D + d], p.v[j * D + d], vs);
        }
        vmax = std::max(vmax, vs);
    }
    r.k_abs = kmax;
    r.v_sq = vmax;
    for (int ri = 0; ri < R; ++ri) {
        const int i = rows[ri];
        float dsum = 0, dsq = 0;
        double dsum64 = 0;
        for (int d = 0; d < D; ++d) {
            dsum = std::fma(p.dout[i * D + d], o[i * D + d], dsum);
            dsum64 += double(p.dout[i * D + d]) * o64[i * D + d];
            dsq = std::fma(p.dout[i * D + d], p.dout[i * D + d], dsq);
        }
        r.do_sq[ri] = dsq;
        for (int j = 0; j <= i; ++j) {
            double s64 = 0, dp64 = 0;
            float sf = 0, dpf = 0;
            for (int d = 0; d < D; ++d) {
                s64 += double(p.q[i * D + d]) * p.k[j * D + d];
                sf = std::fma(p.q[i * D + d], p.k[j * D + d], sf);
                dp64 += double(p.dout[i * D + d]) * p.v[j * D + d];
                dpf = std::fma(p.dout[i * D + d], p.v[j * D + d], dpf);
            }
            const double P64 = std::exp(s64 * p.scale - lse64[i]);
            const float Pf = std::exp(sf * p.scale - lse[i]);
            const double ds64 = P64 * (dp64 - dsum64);
            const float dsf = bf16_round(Pf * (dpf - dsum));
            const int c = j / kBlockN;
            for (int d = 0; d < D; ++d) {
                r.grad[static_cast<size_t>(ri) * D + d] += ds64 * p.k[j * D + d];
                float& x = r.x[(static_cast<size_t>(ri) * r.C + c) * D + d];
                x = std::fma(dsf, p.k[j * D + d], x);
            }
        }
        r.mag[ri] = std::sqrt(double(dsq)) * std::sqrt(double(r.v_sq)) * double(r.k_abs);
    }
    return r;
}

static Problem make_problem(std::mt19937& rng, int L, int D, double spread, bool outliers) {
    Problem p;
    p.L = L;
    p.D = D;
    p.scale = 1.0f / std::sqrt(float(D));
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    auto fill = [&](std::vector<float>& t, float s) {
        t.resize(static_cast<size_t>(L) * D);
        for (auto& x : t) {
            float y = n(rng) * s;
            if (outliers && u(rng) < 0.002f) y *= 30.0f;
            x = bf16_round(y);
        }
    };
    fill(p.q, 1.0f);
    fill(p.k, 1.0f);
    fill(p.v, 1.0f);
    fill(p.dout, 1e-3f);
    // Rows of very different gradient size (loss-masked rows are zero).
    for (int i = 0; i < L; ++i) {
        const float f = static_cast<float>(std::pow(10.0, -spread * u(rng)));
        const bool zero = u(rng) < 0.05f;
        for (int d = 0; d < D; ++d) p.dout[i * D + d] = zero ? 0.0f : bf16_round(p.dout[i * D + d] * f);
    }
    return p;
}

struct Stats {
    double worst_fit = 0;       // max over rows of sum|x| * 2^e / 2^30
    double worst_ratio = 0;     // max over rows of sum|x| / (a*b*c)
    double worst_grid = 0;      // max |int*2^-e - exact sum of partials| / (C/2 * 2^-e)
    double worst_conv = 0;      // max |convert_value - exact * scale| / (C/2 grid steps * scale + fp32 rounding)
    long bf16_equal = 0;        // bf16 dQ equal to bf16(exact partial sum * scale)
    long bf16_one_ulp = 0;      // ... or one bf16 ulp away
    long bf16_far = 0;          // farther: the value cancels below the grid step (within the convert bound)
    long bf16_far_f32 = 0;      // the same for the fp32 sum in order (FA2's split path with one split)
    double sum_err_int = 0, sum_err_f32 = 0;  // sum over elements of |bf16 dQ - fp64 oracle|
    int max_blocks = 0;         // largest C a checked row reached
    double err_int = 0, err_f32 = 0, err_f32r = 0;  // max |bf16 dQ - fp64| / mag per row, worst row
    double diff_int_f32 = 0;                       // max |dQ_int - dQ_f32| / mag (the two bf16 outputs)
    long f32_order_flips = 0, elems = 0;
};

static double bf16_ulp(float x) {
    int ex = 0;
    std::frexp(std::fabs(x), &ex);
    return std::ldexp(1.0, ex - 8);  // 8 significand bits: ulp of |x| in [2^(ex-1), 2^ex)
}

static void run_problem(const Problem& p, std::mt19937& rng, Stats& st, std::vector<int> rows = {}) {
    const Partials r = emulate(p, std::move(rows));
    const int D = p.D, C = r.C;
    std::vector<int> order(C);
    for (int ri = 0; ri < static_cast<int>(r.rows.size()); ++ri) {
        const int i = r.rows[ri];
        int e = 0;
        const bool ok = fi::row_exponent(r.do_sq[ri], r.v_sq, r.k_abs, &e);
        CHECK(ok, "row %d: no exponent for finite inputs", i);
        if (!ok) continue;
        const float s = fi::pow2(e);
        const float inv = fi::inverse_scale(s);
        CHECK(s * inv == 1.0f, "scale 2^%d is not inverted exactly", e);
        // Errors are measured against a*b*c, the scale of the row's arithmetic: FA2's own rounding (bf16 O
        // inside D_i, bf16 dS) is of that order and does not shrink with a gradient that cancels to ~0.
        const double rowmax = r.mag[ri];
        double row_err_int = 0, row_err_f32 = 0, row_err_f32r = 0;
        const int Ci = i / kBlockN + 1;  // blocks a causal row reaches
        st.max_blocks = std::max(st.max_blocks, Ci);
        for (int d = 0; d < D; ++d) {
            double abs_sum = 0, exact = 0;
            std::int64_t isum = 0;
            std::int32_t isum32 = 0;
            float f32 = 0;
            for (int c = 0; c < C; ++c) {
                const float x = r.x[(static_cast<size_t>(ri) * C + c) * D + d];
                abs_sum += std::fabs(double(x));
                exact += x;
                const float v = x * s;
                CHECK(!fi::scaled_out_of_range(v), "row %d: scaled partial %g out of range", i, double(v));
                isum += rn_int(v);
                isum32 = static_cast<std::int32_t>(static_cast<std::uint32_t>(isum32) + static_cast<std::uint32_t>(rn_int(v)));
                f32 += x;
                CHECK(std::fabs(double(isum)) < 2147483648.0, "row %d: running int sum overflows", i);
            }
            CHECK(isum == isum32, "row %d: int32 wrapped", i);
            st.worst_fit = std::max(st.worst_fit, abs_sum * double(s) / 1073741824.0);
            if (r.mag[ri] > 0) st.worst_ratio = std::max(st.worst_ratio, abs_sum / r.mag[ri]);
            const double got = double(isum) * double(inv);
            const double grid = 0.5 * Ci * double(inv);
            if (grid > 0) st.worst_grid = std::max(st.worst_grid, std::fabs(got - exact) / grid);
            // Order: random permutations of the adds.
            for (int t = 0; t < 3; ++t) {
                for (int c = 0; c < C; ++c) order[c] = c;
                std::shuffle(order.begin(), order.end(), rng);
                std::int64_t is2 = 0;
                float f2 = 0;
                for (int c : order) {
                    const float x = r.x[(static_cast<size_t>(ri) * C + c) * D + d];
                    is2 += rn_int(x * s);
                    f2 += x;
                }
                CHECK(is2 == isum, "row %d: integer sum depends on the order", i);
                st.f32_order_flips += (std::memcmp(&f2, &f32, 4) != 0);
                if (t == 0) {
                    const float dq_r = bf16_round(f2 * p.scale);
                    row_err_f32r = std::max(row_err_f32r, std::fabs(dq_r - r.grad[static_cast<size_t>(ri) * D + d] * p.scale));
                }
            }
            ++st.elems;
            // The conversion kernel's value before bf16, against the exact partial sum times the scale: C/2
            // grid steps (the integer sum) plus the rounding of int -> fp32 and of the two fp32 products.
            const float conv = fi::convert_value(isum32, inv, p.scale);
            const double want = exact * double(p.scale);
            const double allowed = 0.5 * Ci * double(inv) * double(p.scale) + std::fabs(want) * std::ldexp(1.0, -22) + 1e-300;
            st.worst_conv = std::max(st.worst_conv, std::fabs(double(conv) - want) / allowed);
            const float dq_int = bf16_round(conv);
            const float dq_exact = bf16_round(static_cast<float>(want));
            if (same_bits(dq_int, dq_exact)) {
                ++st.bf16_equal;
            } else if (std::fabs(double(dq_int) - double(dq_exact)) <= bf16_ulp(dq_exact) * 1.0000001) {
                ++st.bf16_one_ulp;
            } else {
                ++st.bf16_far;  // a value that cancels below the grid step (bounded by the convert check above)
            }
            {
                const float dq_f = bf16_round(f32 * p.scale);  // the same classification for the fp32 sum in order
                if (!same_bits(dq_f, dq_exact) && std::fabs(double(dq_f) - double(dq_exact)) > bf16_ulp(dq_exact) * 1.0000001) {
                    ++st.bf16_far_f32;
                }
            }
            const float dq_f32 = bf16_round(f32 * p.scale);
            row_err_int = std::max(row_err_int, std::fabs(dq_int - r.grad[static_cast<size_t>(ri) * D + d] * p.scale));
            if (rowmax > 0) st.diff_int_f32 = std::max(st.diff_int_f32, std::fabs(double(dq_int) - dq_f32) / (rowmax * p.scale));
            row_err_f32 = std::max(row_err_f32, std::fabs(dq_f32 - r.grad[static_cast<size_t>(ri) * D + d] * p.scale));
            {
                const double oracle = r.grad[static_cast<size_t>(ri) * D + d] * p.scale;
                st.sum_err_int += std::fabs(double(dq_int) - oracle);
                st.sum_err_f32 += std::fabs(double(dq_f32) - oracle);
            }
        }
        if (rowmax > 0) {
            const double m = rowmax * p.scale;
            st.err_int = std::max(st.err_int, row_err_int / m);
            st.err_f32 = std::max(st.err_f32, row_err_f32 / m);
            st.err_f32r = std::max(st.err_f32r, row_err_f32r / m);
        }
    }
}

// Adversarial: the largest sum_c |x_c| the bound allows in exact arithmetic is a*b*c (sum_j |dS_ij| is
// the mean absolute deviation of dP over P, at most max|dP| <= a*b). Reached here: every score is 0 (Q
// orthogonal to the all-ones keys), so P is uniform; V_j = +-2 * ones alternates so dP = +-a*b and D ~ 0;
// K_j = +-3 * ones has the sign of dS_ij, so every term of every block has the same sign.
static Problem adversarial(int L, int D) {
    Problem p;
    p.L = L;
    p.D = D;
    p.scale = 1.0f / std::sqrt(float(D));
    p.q.assign(static_cast<size_t>(L) * D, 0.0f);
    p.k.assign(static_cast<size_t>(L) * D, 0.0f);
    p.v.assign(static_cast<size_t>(L) * D, 0.0f);
    p.dout.assign(static_cast<size_t>(L) * D, bf16_round(0.5f));
    for (int j = 0; j < L; ++j) {
        const float sgn = (j % 2) ? -1.0f : 1.0f;
        for (int d = 0; d < D; ++d) {
            p.v[j * D + d] = bf16_round(2.0f * sgn);
            p.k[j * D + d] = bf16_round(3.0f * sgn);
            p.q[j * D + d] = bf16_round((d % 2) ? 0.25f : -0.25f);
        }
    }
    return p;
}

static void special_rows() {
    int e = 0;
    // dO = 0: the bound collapses; the exponent is clamped, the scale finite.
    CHECK(fi::row_exponent(0.0f, 4.0f, 2.0f, &e) && e > 80, "zero row: e=%d", e);
    CHECK(fi::row_exponent(0.0f, 0.0f, 0.0f, &e) && e == fi::kMaxExp, "all-zero inputs: e=%d (clamped)", e);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(std::isnan(fi::row_scale(nan, 1.0f, 1.0f)), "NaN dO must give a NaN scale");
    CHECK(std::isnan(fi::row_scale(1.0f, inf, 1.0f)), "Inf V must give a NaN scale");
    CHECK(std::isnan(fi::row_scale(1.0f, 1.0f, nan)), "NaN K must give a NaN scale");
    CHECK(std::isnan(fi::row_scale(3e38f, 3e38f, 3e38f)), "a bound above 2^156 must give a NaN scale");
    CHECK(std::isnan(fi::inverse_scale(nan)), "NaN scale must convert to NaN");
    CHECK(std::isnan(fi::inverse_scale(0.0f)), "an unwritten (0) scale must convert to NaN");
    // A poisoned scale (the kernel ORs the NaN bits into 2^e) is NaN.
    for (int k = fi::kMinExp; k <= fi::kMaxExp; ++k) {
        const float s = fi::pow2(k);
        CHECK(std::isnan(fi::float_of(fi::bits_of(s) | fi::kNaNBits)), "poisoned 2^%d is not NaN", k);
        CHECK(s * fi::inverse_scale(s) == 1.0f, "2^%d * 2^-%d != 1", k, k);
    }
    // A NaN or Inf partial is out of range (the kernel then poisons the row instead of adding).
    CHECK(fi::scaled_out_of_range(nan) && fi::scaled_out_of_range(inf) && fi::scaled_out_of_range(-inf), "non-finite");
    CHECK(fi::scaled_out_of_range(2147483648.0f) && !fi::scaled_out_of_range(2147483520.0f), "2^31 edge");
}

static void exponent_helpers(std::mt19937& rng) {
    std::uniform_int_distribution<std::uint32_t> bits(0u, 0x7f7fffffu);
    for (int t = 0; t < 200000; ++t) {
        const float x = fi::float_of(bits(rng));
        const int E = fi::ceil_exponent(x);
        CHECK(double(x) < std::ldexp(1.0, E), "x=%a E=%d", double(x), E);
        if (std::isnormal(x)) CHECK(double(x) >= std::ldexp(1.0, E - 2), "E too loose for %a", double(x));
    }
    for (int s = -400; s <= 400; ++s) {
        CHECK(fi::ceil_half(s) == static_cast<int>(std::ceil(s / 2.0)), "ceil_half(%d)", s);
    }
    // The bound inequality itself on random positive inputs: 2^e * 4 * a * b * c < 2^30.
    std::uniform_real_distribution<double> lg(-60.0, 60.0);
    for (int t = 0; t < 200000; ++t) {
        const float a2 = static_cast<float>(std::exp2(lg(rng))), b2 = static_cast<float>(std::exp2(lg(rng)));
        const float c = static_cast<float>(std::exp2(lg(rng) / 2));
        int e = 0;
        if (!fi::row_exponent(a2, b2, c, &e)) continue;
        const double bound = 4.0 * std::sqrt(double(a2)) * std::sqrt(double(b2)) * double(c);
        CHECK(std::ldexp(bound, e) < 1073741824.0, "2^e * bound >= 2^30 (a2=%g b2=%g c=%g e=%d)", a2, b2, c, e);
        if (e < fi::kMaxExp) CHECK(std::ldexp(bound, e) >= 1073741824.0 / 16.0, "grid more than 4 bits coarse");
    }
}

// Section 7: one document of L tokens, head dim D, keys in blocks of bn; channels 3 and D/2+3 of K scaled by kout.
// FA2's decomposition as emulate() (fp32 LSE and P, D_i from bf16 O, bf16 dS, fp32 partials per key block), for the
// last `rows` rows; the integer path is rint(partial * 2^e) summed exactly, then convert_value; the comparison is
// the in-order fp32 sum of the same partials; both against the fp64 gradient.
static void long_document(int L, int D, int bn, float kout, int rows) {
    std::mt19937 rng(1234u);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::vector<float> K(static_cast<std::size_t>(L) * D), V(static_cast<std::size_t>(L) * D);
    for (std::size_t i = 0; i < K.size(); ++i) {
        const int d = static_cast<int>(i % static_cast<std::size_t>(D));
        float y = n01(rng);
        if (d == 3 || d == D / 2 + 3) y *= kout;
        K[i] = bf16_round(y);
    }
    for (float& x : V) x = bf16_round(n01(rng));
    float k_abs = 0.0f, v_sq = 0.0f;
    for (float x : K) k_abs = std::max(k_abs, std::fabs(x));
    for (int j = 0; j < L; ++j) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc = std::fmaf(V[static_cast<std::size_t>(j) * D + d], V[static_cast<std::size_t>(j) * D + d], acc);
        v_sq = std::max(v_sq, acc);
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    double err_int = 0.0, err_f32 = 0.0, mag = 0.0;
    long elems = 0;
    std::int64_t acc_max = 0;  // the largest |int sum| of the row (int64 here; the kernel keeps int32)
    for (int r = 0; r < rows; ++r) {
        const int i = L - 1 - r * 37;
        const int blocks = (i + 1 + bn - 1) / bn;
        std::vector<float> q(D), go(D);
        for (int d = 0; d < D; ++d) {
            q[static_cast<std::size_t>(d)] = bf16_round(n01(rng) * 0.3f);
            go[static_cast<std::size_t>(d)] = bf16_round(n01(rng) * 1e-6f);
        }
        std::vector<double> s(static_cast<std::size_t>(i) + 1), P(s.size()), dP(s.size());
        double mx = -1e300;
        for (int j = 0; j <= i; ++j) {
            double a = 0.0;
            for (int d = 0; d < D; ++d) a += static_cast<double>(q[d]) * K[static_cast<std::size_t>(j) * D + d];
            s[static_cast<std::size_t>(j)] = a * scale;
            mx = std::max(mx, s[static_cast<std::size_t>(j)]);
        }
        double l = 0.0, Dd = 0.0;
        for (int j = 0; j <= i; ++j) l += std::exp(s[static_cast<std::size_t>(j)] - mx);
        std::vector<double> O(static_cast<std::size_t>(D), 0.0), ref(static_cast<std::size_t>(D), 0.0);
        for (int j = 0; j <= i; ++j) {
            const std::size_t u = static_cast<std::size_t>(j);
            P[u] = std::exp(s[u] - mx) / l;
            double a = 0.0;
            for (int d = 0; d < D; ++d) {
                a += static_cast<double>(go[d]) * V[u * D + d];
                O[static_cast<std::size_t>(d)] += P[u] * V[u * D + d];
            }
            dP[u] = a;
            Dd += P[u] * a;
        }
        for (int j = 0; j <= i; ++j) {
            const std::size_t u = static_cast<std::size_t>(j);
            const double ds = P[u] * (dP[u] - Dd);
            for (int d = 0; d < D; ++d) ref[static_cast<std::size_t>(d)] += ds * K[u * D + d];
        }
        const float lse = static_cast<float>(mx + std::log(l));
        float Df = 0.0f, do_sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            Df = std::fmaf(go[d], bf16_round(static_cast<float>(O[static_cast<std::size_t>(d)])), Df);
            do_sq = std::fmaf(go[d], go[d], do_sq);
        }
        int e = 0;
        if (!fi::row_exponent(do_sq, v_sq, k_abs, &e)) continue;
        const float sc = fi::pow2(e);
        std::vector<std::int64_t> acc(static_cast<std::size_t>(D), 0);
        std::vector<float> f32(static_cast<std::size_t>(D), 0.0f);
        for (int cb = 0; cb < blocks; ++cb) {
            std::vector<float> x(static_cast<std::size_t>(D), 0.0f);
            for (int j = cb * bn; j < std::min(i + 1, (cb + 1) * bn); ++j) {
                const std::size_t u = static_cast<std::size_t>(j);
                float sf = 0.0f, dp = 0.0f;
                for (int d = 0; d < D; ++d) sf = std::fmaf(q[d], K[u * D + d], sf);
                const float p = std::exp2f(sf * scale * 1.4426950408889634f - lse * 1.4426950408889634f);
                for (int d = 0; d < D; ++d) dp = std::fmaf(go[d], V[u * D + d], dp);
                const float ds = bf16_round(p * (dp - Df));
                for (int d = 0; d < D; ++d) x[static_cast<std::size_t>(d)] = std::fmaf(ds, K[u * D + d], x[static_cast<std::size_t>(d)]);
            }
            for (int d = 0; d < D; ++d) {
                acc[static_cast<std::size_t>(d)] += rn_int(x[static_cast<std::size_t>(d)] * sc);
                f32[static_cast<std::size_t>(d)] += x[static_cast<std::size_t>(d)];
            }
        }
        for (int d = 0; d < D; ++d) {
            const std::size_t u = static_cast<std::size_t>(d);
            acc_max = std::max(acc_max, acc[u] < 0 ? -acc[u] : acc[u]);
            const float vi = bf16_round(fi::convert_value(static_cast<std::int32_t>(acc[u]), fi::inverse_scale(sc), scale));
            const float vf = bf16_round(f32[u] * scale);
            const double exact = ref[u] * scale;
            err_int += std::fabs(vi - exact);
            err_f32 += std::fabs(vf - exact);
            mag += std::fabs(exact);
            ++elems;
        }
    }
    std::printf("long document L=%d D=%d kBlockN=%d K channels x%.0f: mean |dQ - oracle| intgrid %.4g, fp32 in order "
                "%.4g (ratio %.2f); %.2f%% and %.2f%% of mean |dQ|; largest |int sum| %.4g of 2^31\n",
                L, D, bn, kout, err_int / elems, err_f32 / elems, err_int / err_f32, 100.0 * err_int / mag,
                100.0 * err_f32 / mag, static_cast<double>(acc_max) / 2147483648.0);
}

int main() {
    std::mt19937 rng(115);
    exponent_helpers(rng);
    special_rows();

    Stats st;
    const struct { int L, D; double spread; bool outliers; } cases[] = {
        {200, 64, 0.0, false}, {333, 128, 3.0, true}, {700, 128, 1.0, false}, {1100, 64, 2.0, true},
    };
    for (const auto& c : cases) {
        const Problem p = make_problem(rng, c.L, c.D, c.spread, c.outliers);
        run_problem(p, rng, st);
    }
    // A long document: rows that reach C = 256 key blocks (a 16k-token document at kBlockN = 64).
    {
        const Problem p = make_problem(rng, 16384, 64, 2.0, true);
        run_problem(p, rng, st, {16383, 16000, 12345, 8191});
    }
    Stats adv;
    run_problem(adversarial(300, 64), rng, adv);
    st.worst_fit = std::max(st.worst_fit, adv.worst_fit);

    CHECK(st.worst_fit < 1.0 / 1.96, "a partial sum uses %.4f of 2^30 (bound 1/1.96)", st.worst_fit);
    CHECK(std::max(st.worst_ratio, adv.worst_ratio) <= 2.04, "sum|x| / (a*b*c) = %.4f above the 2.04 the bound assumes",
          std::max(st.worst_ratio, adv.worst_ratio));
    CHECK(adv.worst_ratio > 0.9, "the adversarial case reaches only %.3f of a*b*c", adv.worst_ratio);
    CHECK(st.worst_grid <= 1.0, "integer sum off by %.3f x the C/2 grid-step bound", st.worst_grid);
    CHECK(st.worst_conv <= 1.0, "converted value off by %.3f x (C/2 grid steps + fp32 rounding)", st.worst_conv);
    CHECK(st.sum_err_int <= 1.01 * st.sum_err_f32, "mean error against fp64: intgrid %.4g above 1.01 x fp32 in order %.4g",
          st.sum_err_int / st.elems, st.sum_err_f32 / st.elems);
    CHECK(st.max_blocks >= 256, "the longest checked row reaches only %d key blocks", st.max_blocks);
    CHECK(st.f32_order_flips > 0, "fp32 sums in random orders never differed (the emulation is too small)");
    // bf16 output: the integer grid must not be the larger error source.
    // Against the oracle the integer grid adds at most C * 2^-26 * a*b*c, far below the error both sums
    // share (bf16 O in D_i, bf16 dS, fp32 P), so the two errors agree to a few percent.
    CHECK(st.err_int <= 1.10 * st.err_f32 + 1e-6, "intgrid error %.3g above the in-order fp32 sum's %.3g", st.err_int,
          st.err_f32);
    std::printf("fit: max sum|x|*2^e = %.4f of 2^30 (adversarial %.4f); limit 1/1.96 = %.4f\n", st.worst_fit,
                adv.worst_fit, 1.0 / 1.96);
    std::printf("adversarial: max sum|x| / (a*b*c) = %.4f (exact-arithmetic maximum 1, the bound assumes 2.04)\n",
                adv.worst_ratio);
    std::printf("grid: max |int sum - exact partial sum| = %.3f x (C/2 grid steps), rows up to C = %d\n", st.worst_grid,
                st.max_blocks);
    std::printf("convert: max |dQ before bf16 - exact partial sum * scale| = %.3f x (C/2 grid steps + fp32 rounding)\n",
                st.worst_conv);
    std::printf("bf16: dQ equals bf16(exact partial sum * scale) in %ld of %ld elements, one ulp away in %ld, "
                "farther in %ld (cancelled below the grid step; fp32 in order: farther in %ld)\n",
                st.bf16_equal, st.elems, st.bf16_one_ulp, st.bf16_far, st.bf16_far_f32);
    std::printf("order: fp32 sums in random orders differed in %ld of %ld x3 elements; int sums never\n",
                st.f32_order_flips, st.elems);
    std::printf("fp64: worst row max|dQ - oracle| / a*b*c: intgrid %.3g, fp32 in order %.3g, fp32 shuffled %.3g\n",
                st.err_int, st.err_f32, st.err_f32r);
    std::printf("fp64: mean |dQ - oracle| over all elements: intgrid %.4g, fp32 in order %.4g (ratio %.4f)\n",
                st.sum_err_int / st.elems, st.sum_err_f32 / st.elems, st.sum_err_int / st.sum_err_f32);
    std::printf("bf16 outputs: max |dQ_intgrid - dQ_fp32| / a*b*c %.3g\n", st.diff_int_f32);
    long_document(4096, 128, 64, 20.0f, 4);
    long_document(16384, 128, 64, 20.0f, 4);
    long_document(32768, 128, 64, 20.0f, 4);
    long_document(65536, 128, 64, 20.0f, 4);
    long_document(32768, 128, 64, 1.0f, 4);
    long_document(16384, 256, 32, 20.0f, 4);
    long_document(32768, 256, 32, 20.0f, 4);
    long_document(65536, 256, 32, 20.0f, 4);
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL CHECKS PASSED", g_fail);
    return g_fail ? 1 : 0;
}
