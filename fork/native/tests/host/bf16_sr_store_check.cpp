// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// CPU checks of the stochastic BF16 master store of the flash 8-bit AdamW (fork ledger T70):
// fork/native/include/surogate_fork/bf16_sr_store.cuh, the header the kernels in
// csrc/src/runtime/optimizers/flash_adamw_8bit.cu call, compiled here with the host compiler. Built and run by
// fork/patches/tests/native/test_adamw8_sr_master.py.
//
//   bf16_sr_store_check                 run every check; prints "ok <name>" or "FAIL <name>: <why>", exit status = failures
//   bf16_sr_store_check dump FILE       evaluate the requests in FILE for the Python emulation, one per line:
//                                         noise SEED SALT STEP ELEM   -> element_noise({SEED, SALT, 0}, STEP, ELEM)
//                                         sr X R16                     -> bf16_bits_stochastic(X, R16), X a hex float
//                                         salt NAME                    -> name_salt(NAME)
//   bf16_sr_store_check sim N STEPS LR...  the realised-displacement simulation (see simulate() below); one line per
//                                         learning rate: "lr <lr> rn <f> sr <f> changed_rn <f> changed_sr <f>
//                                         error_rn <f> error_sr <f>"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "surogate_fork/bf16_sr_store.cuh"

namespace sr = surogate_fork::bf16_sr;

namespace {

int g_failures = 0;

void check(const char* name, const std::function<std::string()>& body) {
    const std::string why = body();
    if (why.empty()) {
        std::printf("ok %s\n", name);
    } else {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++g_failures;
    }
    std::fflush(stdout);
}

std::string fmt(const char* format, ...) __attribute__((format(printf, 1, 2)));
std::string fmt(const char* format, ...) {
    char buf[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buf, sizeof(buf), format, args);
    va_end(args);
    return buf;
}

float from_bits(uint32_t b) {
    float x;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

float bf16_value(uint16_t h) {
    return from_bits(static_cast<uint32_t>(h) << 16);
}

/// Round to nearest even, as __float2bfloat16_rn (the RN store of upstream's kernels) does for finite values.
uint16_t bf16_bits_rn(float x) {
    const uint32_t b = sr::float_bits(x);
    if ((b & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>((b >> 16) | ((b & 0x007FFFFFu) ? 0x40u : 0u));
    return static_cast<uint16_t>((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

/// Floats of every kind the kernels store: weights of all scales, both signs, binade edges, subnormals.
std::vector<float> sample_floats(size_t count, uint32_t seed) {
    std::mt19937 gen(seed);
    std::uniform_int_distribution<uint32_t> bits(0, 0xFFFFFFFFu);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> out;
    out.reserve(count + 64);
    for (size_t i = 0; i < count; ++i) {
        switch (i % 4) {
            case 0: out.push_back(normal(gen) * 0.02f); break;  // weights
            case 1: out.push_back(std::ldexp(normal(gen), static_cast<int>(bits(gen) % 200) - 100)); break;
            case 2: {  // any finite pattern
                uint32_t b;
                do
                    b = bits(gen);
                while ((b & 0x7F800000u) == 0x7F800000u);
                out.push_back(from_bits(b));
                break;
            }
            default: out.push_back(from_bits((bits(gen) & 0x807FFFFFu)));  // subnormals
        }
    }
    for (int e = -130; e < 120; e += 7) {  // just below and at powers of two
        out.push_back(std::nextafter(std::ldexp(1.0f, e), 0.0f));
        out.push_back(-std::nextafter(std::ldexp(1.0f, e), 0.0f));
    }
    return out;
}

constexpr float kLargestBf16 = 3.38953139e38f;  // 0x7F7F0000

// ------------------------------------------------------------------------------------------------ simulation
// The realised displacement of a BF16 master against an FP32 master: n weights N(0, 0.02), `steps` AdamW steps
// (beta1 0.9, beta2 0.999, eps 1e-8, no decay) on noisy gradients g = bias + N(0, 1) with a persistent per-weight
// bias N(0, 1). The moments are FP32 and identical for the three masters, so only the master store is under test
// (the 8-bit moment codec of the kernel does not change the store and is left out). Each master starts from the
// BF16-rounded initial weights; "realised" is the projection of a master's displacement onto the FP32 master's
// displacement, <d, d32> / <d32, d32>, "error" the relative distance ||d - d32|| / ||d32|| (SR trades the RN stall
// for zero-mean noise of at most one ulp per weight), and "changed" the fraction of weights that moved at all.
struct SimResult {
    double rn, sr, changed_rn, changed_sr, err_rn, err_sr;
};

SimResult simulate(size_t n, int steps, float lr, uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> w32(n), bias(n), m(n, 0.0f), v(n, 0.0f);
    std::vector<uint16_t> w_rn(n), w_sr(n), w0(n);
    for (size_t i = 0; i < n; ++i) {
        w0[i] = bf16_bits_rn(normal(gen) * 0.02f);
        w32[i] = bf16_value(w0[i]);
        w_rn[i] = w_sr[i] = w0[i];
        bias[i] = normal(gen);
    }
    const sr::MasterSrKey key{seed, sr::name_salt("simulation"), 0};
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    for (int t = 1; t <= steps; ++t) {
        const float c1 = 1.0f - std::pow(b1, static_cast<float>(t));
        const float c2 = 1.0f - std::pow(b2, static_cast<float>(t));
        const uint32_t word = sr::step_word(key.seed, key.salt, static_cast<uint32_t>(t));
        for (size_t i = 0; i < n; ++i) {
            const float g = bias[i] + normal(gen);
            m[i] = b1 * m[i] + (1.0f - b1) * g;
            v[i] = b2 * v[i] + (1.0f - b2) * g * g;
            const float upd = lr * (m[i] / c1) / (std::sqrt(v[i] / c2) + eps);
            w32[i] -= upd;
            w_rn[i] = bf16_bits_rn(bf16_value(w_rn[i]) - upd);
            w_sr[i] = sr::bf16_bits_stochastic(bf16_value(w_sr[i]) - upd, sr::noise16(word, key.elem_base + i));
        }
    }
    double ref = 0, dot_rn = 0, dot_sr = 0, e_rn = 0, e_sr = 0;
    size_t moved_rn = 0, moved_sr = 0;
    for (size_t i = 0; i < n; ++i) {
        const double start = bf16_value(w0[i]);
        const double d32 = w32[i] - start, drn = bf16_value(w_rn[i]) - start, dsr = bf16_value(w_sr[i]) - start;
        ref += d32 * d32;
        dot_rn += drn * d32;
        dot_sr += dsr * d32;
        e_rn += (drn - d32) * (drn - d32);
        e_sr += (dsr - d32) * (dsr - d32);
        moved_rn += w_rn[i] != w0[i];
        moved_sr += w_sr[i] != w0[i];
    }
    return {dot_rn / ref,
            dot_sr / ref,
            double(moved_rn) / n,
            double(moved_sr) / n,
            std::sqrt(e_rn / ref),
            std::sqrt(e_sr / ref)};
}

// ------------------------------------------------------------------------------------------------ checks
void run_checks() {
    const std::vector<float> xs = sample_floats(200000, 70);

    check("fnv1a_known_answers", [] {
        if (sr::name_salt("") != 0x811C9DC5u) return fmt("'' -> %08x", sr::name_salt(""));
        if (sr::name_salt("a") != 0xE40C292Cu) return fmt("'a' -> %08x", sr::name_salt("a"));
        if (sr::name_salt("foobar") != 0xBF9CF968u) return fmt("'foobar' -> %08x", sr::name_salt("foobar"));
        return std::string();
    });

    check("mix32_is_a_bijection_on_a_window", [] {
        // lowbias32 is invertible (xorshifts and odd multipliers); no two of 2^22 consecutive inputs may collide.
        std::vector<uint32_t> out;
        out.reserve(1u << 22);
        for (uint32_t i = 0; i < (1u << 22); ++i)
            out.push_back(sr::mix32(i * 0x9E3779B1u));
        std::sort(out.begin(), out.end());
        for (size_t i = 1; i < out.size(); ++i)
            if (out[i] == out[i - 1]) return fmt("collision at %08x", out[i]);
        return std::string();
    });

    check("sr_returns_one_of_the_two_neighbours", [&] {
        std::mt19937 gen(1);
        for (const float x : xs) {
            const uint32_t b = sr::float_bits(x);
            const uint16_t lo = static_cast<uint16_t>(b >> 16);
            const uint32_t r = gen() & 0xFFFFu;
            const uint16_t got = sr::bf16_bits_stochastic(x, r);
            if (got != lo && got != static_cast<uint16_t>(lo + 1))
                return fmt("x=%a r=%u -> %04x, neighbours %04x %04x", x, r, got, lo, lo + 1);
            if ((b & 0xFFFFu) == 0 && got != lo) return fmt("representable x=%a moved", x);
        }
        return std::string();
    });

    check("sr_never_moves_a_bf16_value", [] {
        for (uint32_t h = 0; h < 0x10000u; ++h) {
            if (((h << 16) & 0x7F800000u) == 0x7F800000u) continue;  // inf/NaN: checked below
            const float x = bf16_value(static_cast<uint16_t>(h));
            for (uint32_t r = 0; r < 0x10000u; r += 4099)
                if (sr::bf16_bits_stochastic(x, r) != h) return fmt("%04x r=%u", h, r);
            if (sr::bf16_bits_stochastic(x, 0xFFFFu) != h) return fmt("%04x r=65535", h);
        }
        return std::string();
    });

    check("sr_expectation_over_all_noise_values_is_exactly_x", [&] {
        // E over r uniform on {0..65535}: count the r that round up. Exact in double (8-bit mantissas, 2^16 terms).
        for (size_t i = 0; i < xs.size(); i += 7) {
            const float x = xs[i];
            if (std::fabs(x) > kLargestBf16) continue;  // rounds towards inf: no finite expectation
            const uint16_t lo = static_cast<uint16_t>(sr::float_bits(x) >> 16);
            uint32_t up = 0;
            for (uint32_t r = 0; r < 0x10000u; ++r)
                up += sr::bf16_bits_stochastic(x, r) != lo;
            const double mean =
                (double(0x10000u - up) * bf16_value(lo) + double(up) * bf16_value(static_cast<uint16_t>(lo + 1))) /
                65536.0;
            if (mean != static_cast<double>(x)) return fmt("x=%a E=%a (up %u)", x, mean, up);
            if (up != (sr::float_bits(x) & 0xFFFFu))
                return fmt("x=%a: %u round-ups, low bits %u", x, up, sr::float_bits(x) & 0xFFFFu);
        }
        return std::string();
    });

    check("inf_and_nan_are_kept", [] {
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (uint32_t r = 0; r < 0x10000u; r += 257) {
            if (sr::bf16_bits_stochastic(inf, r) != 0x7F80u) return fmt("+inf r=%u", r);
            if (sr::bf16_bits_stochastic(-inf, r) != 0xFF80u) return fmt("-inf r=%u", r);
            if (!std::isnan(bf16_value(sr::bf16_bits_stochastic(nan, r)))) return fmt("nan r=%u", r);
            if (!std::isnan(bf16_value(sr::bf16_bits_stochastic(from_bits(0x7F800001u), r)))) return fmt("snan %u", r);
        }
        return std::string();
    });

    check("noise_is_uniform_in_both_bytes", [] {
        // Chi-square over 256 bins of the high and of the low byte, 2^21 elements, for several keys and steps:
        // 255 degrees of freedom, mean 255, sd 22.6; fail above mean + 6 sd.
        const sr::MasterSrKey keys[] = {{0, sr::name_salt("model.layers.0.self_attn.q_proj.weight"), 0},
                                        {12345, sr::name_salt("model.embed_tokens.weight"), 1u << 20},
                                        {0, sr::kLoraSalt ^ sr::mix32(7), 0}};
        for (const auto& key : keys) {
            for (uint32_t step : {1u, 2u, 1000u}) {
                std::vector<double> hi(256, 0), lo(256, 0);
                const uint32_t n = 1u << 21;
                for (uint32_t e = 0; e < n; ++e) {
                    const uint32_t r = sr::element_noise(key, step, e);
                    hi[r >> 8] += 1;
                    lo[r & 0xFF] += 1;
                }
                double chi_hi = 0, chi_lo = 0;
                const double expected = n / 256.0;
                for (int b = 0; b < 256; ++b) {
                    chi_hi += (hi[b] - expected) * (hi[b] - expected) / expected;
                    chi_lo += (lo[b] - expected) * (lo[b] - expected) / expected;
                }
                if (chi_hi > 391 || chi_lo > 391)
                    return fmt("seed %u step %u: chi2 %g / %g", key.seed, step, chi_hi, chi_lo);
            }
        }
        return std::string();
    });

    check("noise_is_uncorrelated_across_steps_elements_salts_and_seeds", [] {
        // Pearson correlation of the centred noise, 2^21 pairs (sd of r under independence: 1/sqrt(2^21) = 6.9e-4);
        // fail above 6 sd. Also the equal-value rate, expected 2^-16 (32 of 2^21), fail above 3x.
        const uint32_t n = 1u << 21;
        const sr::MasterSrKey a{0, sr::name_salt("w"), 0};
        const sr::MasterSrKey b{0, sr::name_salt("w2"), 0};
        const sr::MasterSrKey c{1, sr::name_salt("w"), 0};
        struct Pair {
            const char* what;
            std::function<uint32_t(uint32_t)> x, y;
        };
        const Pair pairs[] = {
            {"step 1 vs 2",
             [&](uint32_t e) { return sr::element_noise(a, 1, e); },
             [&](uint32_t e) {
                 return sr::element_noise(a, 2, e);
             }},
            {"step 7 vs 8000",
             [&](uint32_t e) { return sr::element_noise(a, 7, e); },
             [&](uint32_t e) {
                 return sr::element_noise(a, 8000, e);
             }},
            {"element e vs e+1",
             [&](uint32_t e) { return sr::element_noise(a, 3, e); },
             [&](uint32_t e) {
                 return sr::element_noise(a, 3, e + 1);
             }},
            {"element e vs e+32",
             [&](uint32_t e) { return sr::element_noise(a, 3, e); },
             [&](uint32_t e) {
                 return sr::element_noise(a, 3, e + 32);
             }},
            {"salt",
             [&](uint32_t e) { return sr::element_noise(a, 3, e); },
             [&](uint32_t e) {
                 return sr::element_noise(b, 3, e);
             }},
            {"seed",
             [&](uint32_t e) { return sr::element_noise(a, 3, e); },
             [&](uint32_t e) {
                 return sr::element_noise(c, 3, e);
             }},
            {"lora tensor 0 vs 1",
             [&](uint32_t e) { return sr::noise16(sr::step_word(0, sr::tensor_salt(sr::kLoraSalt, 0), 5), e); },
             [&](uint32_t e) {
                 return sr::noise16(sr::step_word(0, sr::tensor_salt(sr::kLoraSalt, 1), 5), e);
             }},
        };
        for (const auto& p : pairs) {
            double sxy = 0, sxx = 0, syy = 0;
            uint32_t equal = 0;
            for (uint32_t e = 0; e < n; ++e) {
                const uint32_t xi = p.x(e), yi = p.y(e);
                const double x = xi - 32767.5, y = yi - 32767.5;
                sxy += x * y;
                sxx += x * x;
                syy += y * y;
                equal += xi == yi;
            }
            const double r = sxy / std::sqrt(sxx * syy);
            if (std::fabs(r) > 6 / std::sqrt(double(n))) return fmt("%s: r = %g", p.what, r);
            if (equal > 96) return fmt("%s: %u equal values", p.what, equal);
        }
        return std::string();
    });

    check("hashed_noise_gives_an_unbiased_mean", [&] {
        // The exact expectation above assumes r uniform; with the hash: mean over 2^20 steps of one element and
        // over 2^22 elements of one step, for values with every fraction of an ulp. Fail beyond 5 sd of the
        // Bernoulli mean, sd = ulp * sqrt(p (1-p) / N).
        const sr::MasterSrKey key{0, sr::name_salt("bias"), 0};
        std::mt19937 gen(5);
        std::normal_distribution<float> normal(0.0f, 0.02f);
        for (int k = 0; k < 24; ++k) {
            const float x = normal(gen);
            const uint16_t lo = static_cast<uint16_t>(sr::float_bits(x) >> 16);
            const double ulp = double(bf16_value(lo + 1)) - double(bf16_value(lo));
            const double p = (sr::float_bits(x) & 0xFFFFu) / 65536.0;
            const uint32_t elem = gen();
            double sum_steps = 0;
            const uint32_t steps = 1u << 20;
            for (uint32_t s = 1; s <= steps; ++s)
                sum_steps += bf16_value(sr::bf16_bits_stochastic(x, sr::element_noise(key, s, elem)));
            const double bias_steps = sum_steps / steps - double(x);
            const double sd_steps = std::fabs(ulp) * std::sqrt(p * (1 - p) / steps);
            if (std::fabs(bias_steps) > 5 * sd_steps + 1e-30)
                return fmt("x=%a over steps: bias %g, sd %g", x, bias_steps, sd_steps);
            double sum_elems = 0;
            const uint32_t elems = 1u << 22;
            for (uint32_t e = 0; e < elems; ++e)
                sum_elems += bf16_value(sr::bf16_bits_stochastic(x, sr::element_noise(key, 17, e)));
            const double bias_elems = sum_elems / elems - double(x);
            const double sd_elems = std::fabs(ulp) * std::sqrt(p * (1 - p) / elems);
            if (std::fabs(bias_elems) > 5 * sd_elems + 1e-30)
                return fmt("x=%a over elements: bias %g, sd %g", x, bias_elems, sd_elems);
        }
        return std::string();
    });

    check("element_key_does_not_depend_on_the_partition", [] {
        // ZeRO-1 slices and ZeRO-3 shards pass the offset of their first element: element i of a slice at
        // offset o draws what element o + i of the whole master draws.
        const sr::MasterSrKey whole{9, sr::name_salt("model.layers.3.mlp.down_proj.weight"), 0};
        for (uint64_t offset : {uint64_t{0}, uint64_t{4096}, uint64_t{1} << 31, (uint64_t{1} << 33) + 5}) {
            sr::MasterSrKey slice = whole;
            slice.elem_base = offset;
            for (uint32_t i = 0; i < 100000; i += 13)
                if (sr::element_noise(slice, 42, i) != sr::element_noise(whole, 42, offset + i))
                    return fmt("offset %llu i %u", (unsigned long long)offset, i);
        }
        return std::string();
    });

    check("resume_draws_what_the_uninterrupted_run_draws", [] {
        // The store has no state: run 40 steps of the simulated update, or 17 steps, a "checkpoint" (copy of the
        // BF16 master and moments), and 23 steps from the copy. The masters must match bit for bit. Negative
        // control: noise keyed on a launch counter that a checkpoint does not hold (the T24 graph generation)
        // diverges after the resume.
        const size_t n = 4096;
        auto run = [&](int from,
                       int to,
                       std::vector<uint16_t>& w,
                       std::vector<float>& m,
                       std::vector<float>& v,
                       bool counter,
                       uint32_t& launches) {
            const sr::MasterSrKey key{3, sr::name_salt("resume"), 0};
            for (int t = from; t <= to; ++t) {
                const uint32_t step_key = counter ? launches : static_cast<uint32_t>(t);
                ++launches;
                for (size_t i = 0; i < n; ++i) {
                    const float g = std::sin(0.37f * float(i) + 0.11f * float(t));
                    m[i] = 0.9f * m[i] + 0.1f * g;
                    v[i] = 0.999f * v[i] + 0.001f * g * g;
                    const float upd = 1e-5f * m[i] / (std::sqrt(v[i]) + 1e-8f);
                    w[i] = sr::bf16_bits_stochastic(bf16_value(w[i]) - upd, sr::element_noise(key, step_key, i));
                }
            }
        };
        for (bool counter : {false, true}) {
            std::vector<uint16_t> w(n), w2;
            for (size_t i = 0; i < n; ++i)
                w[i] = bf16_bits_rn(0.02f * std::cos(float(i)));
            std::vector<float> m(n, 0), v(n, 0);
            w2 = w;
            std::vector<float> m2 = m, v2 = v;
            uint32_t launches = 0, launches2 = 0;
            run(1, 40, w, m, v, counter, launches);
            run(1, 17, w2, m2, v2, counter, launches2);
            launches2 = 0;  // a resumed process starts its counters again; the checkpoint holds w, m, v, step
            run(18, 40, w2, m2, v2, counter, launches2);
            const bool same = w == w2;
            if (!counter && !same) return std::string("step-keyed noise: the resumed master differs");
            if (counter && same) return std::string("negative control: a counter-keyed resume matched");
        }
        return std::string();
    });

    check("simulation_sr_realises_the_fp32_displacement", [] {
        // Short version of the `sim` mode (the test runs the full one): at lr 1e-6, 100 steps, 20000 weights.
        const SimResult r = simulate(20000, 100, 1e-6f, 11);
        if (!(r.sr > 0.85 && r.sr < 1.15)) return fmt("SR realised %g", r.sr);
        if (!(r.rn < 0.2)) return fmt("RN realised %g (expected the stall)", r.rn);
        return std::string();
    });
}

int dump(const char* path) {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream is(line);
        std::string op;
        is >> op;
        if (op == "noise") {
            unsigned long long seed, salt, step, elem;
            is >> seed >> salt >> step >> elem;
            std::printf("%u\n", sr::element_noise({uint32_t(seed), uint32_t(salt), 0}, uint32_t(step), elem));
        } else if (op == "sr") {
            std::string xs;
            unsigned r;
            is >> xs >> r;
            std::printf("%u\n", sr::bf16_bits_stochastic(std::strtof(xs.c_str(), nullptr), r));
        } else if (op == "salt") {
            std::string name;
            is >> name;
            std::printf("%u\n", sr::name_salt(name));
        } else {
            std::fprintf(stderr, "unknown request: %s\n", line.c_str());
            return 2;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "dump") == 0) return dump(argv[2]);
    if (argc >= 5 && std::strcmp(argv[1], "sim") == 0) {
        const size_t n = std::strtoull(argv[2], nullptr, 10);
        const int steps = std::atoi(argv[3]);
        for (int i = 4; i < argc; ++i) {
            const float lr = std::strtof(argv[i], nullptr);
            const SimResult r = simulate(n, steps, lr, 0);
            std::printf("lr %g rn %.4f sr %.4f changed_rn %.4f changed_sr %.4f error_rn %.4f error_sr %.4f\n",
                        lr,
                        r.rn,
                        r.sr,
                        r.changed_rn,
                        r.changed_sr,
                        r.err_rn,
                        r.err_sr);
        }
        return 0;
    }
    run_checks();
    return g_failures;
}
