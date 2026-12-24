// Host check of ledger T146 (surogate_fork/trtllm_moe_chain_policy.h and, when compiled with CUDA's and
// CUTLASS's headers, surogate_fork/trtllm_moe_fold.cuh): the switch values, the finalize kernel's
// elements per thread with the folded output element, a float64 oracle of "round to BF16 to nearest
// even, then widen" against the policy's bit model, and the fold's real converter
// (cutlass::NumericArrayConverter<Bf16Widened, float, 8>) against upstream's two steps
// (NumericArrayConverter<__nv_bfloat16, float, 8>, then __bfloat162float) over every FP32 pattern.
// Run by fork/patches/tests/native/test_trtllm_moe_chain.py with one case name per run.

#include "surogate_fork/trtllm_moe_chain_policy.h"

#if defined(SUROGATE_FORK_T146_CUTLASS)
#include "surogate_fork/trtllm_moe_fold.cuh"
#endif

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace chain = surogate_fork::trtllm_moe_chain;

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

float from_bits(std::uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

std::uint32_t to_bits(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

void switch_values() {
    chain::Mode mode{true, true};
    expect(chain::parse_mode(nullptr, mode) && !mode.any(), "unset is off");
    mode = chain::Mode{true, false};
    expect(chain::parse_mode("", mode) && !mode.any(), "empty is off");
    mode = chain::Mode{false, true};
    expect(chain::parse_mode("0", mode) && !mode.any(), "\"0\" is off");
    expect(chain::parse_mode("1", mode) && mode.pdl && !mode.fold, "\"1\" is pdl only");
    expect(chain::parse_mode("2", mode) && !mode.pdl && mode.fold, "\"2\" is fold only");
    expect(chain::parse_mode("3", mode) && mode.pdl && mode.fold, "\"3\" is both");
    for (const char* bad : {"4", "on", "true", "pdl", "fold", "1 ", " 1", "01", "-1", "3x", "12", "/"}) {
        mode = chain::Mode{true, false};
        expect(!chain::parse_mode(bad, mode) && mode.pdl && !mode.fold,
               "any other value is refused, mode untouched");
    }
}

void elements_per_thread() {
    // Upstream's unfused finalize: BF16 out, BF16 GEMM out; the fold: 32-bit out, BF16 GEMM out.
    expect(chain::finalize_elements_per_thread(16, 16) == 8, "upstream finalize: 8 elements per thread");
    expect(chain::finalize_elements_per_thread(32, 16) == 8, "folded finalize: still 8 elements per thread");
    expect(chain::finalize_elements_per_thread(32, 32) == 4, "an FP32 GEMM output would halve them");
}

/// Round-to-nearest-even onto BF16 computed in float64 from the value, not from its bits: BF16 keeps
/// FP32's exponent range and 8 significand bits, so the spacing at |x| in [2^e, 2^(e+1)) is 2^(e-7),
/// and 2^-133 below 2^-126 (BF16 subnormals). x / spacing is exact in float64; nearbyint rounds half
/// to even under FE_TONEAREST. Above the largest BF16 (0x7f7f) the result is infinite.
std::uint32_t oracle(std::uint32_t bits) {
    const float x = from_bits(bits);
    if (std::isnan(x)) { return 0x7fff0000u; }
    if (std::isinf(x) || x == 0.0f) { return bits & 0xffff0000u; }
    const double value = static_cast<double>(x);
    int exponent       = 0;
    (void)std::frexp(value, &exponent);   // value = m * 2^exponent, m in [0.5, 1)
    const int e         = exponent - 1;   // |value| in [2^e, 2^(e+1))
    const double ulp    = std::ldexp(1.0, (e < -126 ? -126 : e) - 7);
    const double result = std::nearbyint(value / ulp) * ulp;
    const double max_bf16 = static_cast<double>(from_bits(0x7f7f0000u));
    if (std::fabs(result) > max_bf16) { return (bits & 0x80000000u) | 0x7f800000u; }
    const std::uint32_t out = to_bits(static_cast<float>(result));
    // A value that rounds to zero keeps its sign, as the conversion does.
    return result == 0.0 ? (bits & 0x80000000u) : out;
}

void model_against_float64() {
    std::fesetround(FE_TONEAREST);
    // Every pattern whose low half sits on or next to a rounding boundary, and a stride through the rest.
    std::uint64_t checked = 0;
    int reported          = 0;
    for (std::uint64_t high = 0; high <= 0xffffu; ++high) {
        for (const std::uint32_t low : {0x0000u, 0x0001u, 0x7ffeu, 0x7fffu, 0x8000u, 0x8001u, 0xfffeu, 0xffffu}) {
            const std::uint32_t bits = static_cast<std::uint32_t>(high << 16) | low;
            ++checked;
            if (chain::bf16_widened_bits(bits) != oracle(bits) && reported++ < 8) {
                std::printf("FAIL model %08x: %08x, float64 oracle %08x\n", bits, chain::bf16_widened_bits(bits),
                            oracle(bits));
                ++failures;
            }
        }
    }
    for (std::uint64_t bits = 0; bits <= 0xffffffffu; bits += 9973u) {
        ++checked;
        const auto b = static_cast<std::uint32_t>(bits);
        if (chain::bf16_widened_bits(b) != oracle(b) && reported++ < 8) {
            std::printf("FAIL model %08x: %08x, float64 oracle %08x\n", b, chain::bf16_widened_bits(b), oracle(b));
            ++failures;
        }
    }
    expect(checked > 900000, "the sweep covered the boundary patterns and the stride");
}

#if defined(SUROGATE_FORK_T146_CUTLASS)
void fold_converter() {
    // The folded finalize's conversion (8 elements per thread) against upstream's finalize conversion
    // followed by the widen kernel's, on every FP32 pattern, eight at a time.
    using Folded = chain::Bf16Widened;
    cutlass::NumericArrayConverter<Folded, float, 8> fold;
    cutlass::NumericArrayConverter<__nv_bfloat16, float, 8> narrow;
    cutlass::Array<float, 8> source;
    int reported = 0;
    for (std::uint64_t base = 0; base <= 0xffffffffu; base += 8) {
        for (int i = 0; i < 8; ++i) { source[i] = from_bits(static_cast<std::uint32_t>(base + i)); }
        const cutlass::Array<Folded, 8> folded       = fold(source);
        const cutlass::Array<__nv_bfloat16, 8> staged = narrow(source);
        for (int i = 0; i < 8; ++i) {
            const std::uint32_t got  = to_bits(folded[i].value);
            const std::uint32_t want = to_bits(__bfloat162float(staged[i]));
            if (got != want && reported++ < 8) {
                std::printf("FAIL fold %08x: %08x, upstream %08x\n", static_cast<std::uint32_t>(base + i), got, want);
                ++failures;
            }
            // And the policy's model, which the float64 oracle checks, describes the same function.
            if (!std::isnan(source[i]) && got != chain::bf16_widened_bits(static_cast<std::uint32_t>(base + i)) &&
                reported++ < 8) {
                std::printf("FAIL fold vs model %08x\n", static_cast<std::uint32_t>(base + i));
                ++failures;
            }
        }
    }
}
#endif

} // namespace

int main(int argc, char** argv) {
    const char* only = argc > 1 ? argv[1] : nullptr;
    const auto run   = [&](const char* name, void (*fn)()) {
        if (only == nullptr || std::strcmp(only, name) == 0) {
            fn();
            std::printf("case %s\n", name);
        }
    };
    run("switch_values", switch_values);
    run("elements_per_thread", elements_per_thread);
    run("model_against_float64", model_against_float64);
#if defined(SUROGATE_FORK_T146_CUTLASS)
    run("fold_converter", fold_converter);
#endif
    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
