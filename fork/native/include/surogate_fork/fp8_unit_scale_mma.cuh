// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// The sm_120 block-scaled FP8 matrix instruction with constant unit scales, as a CuTe MMA atom (fork ledger T110).
//
// On GeForce Blackwell (RTX 5090, sm_120a) the plain FP8 instruction with float accumulation,
//   mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.<a>.<b>.f32        (SASS QMMA.16832.F32.<A>.<B>)
// issues at half the rate of the block-scaled form,
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.<a>.<b>.f32.ue8m0
// (fork/docs/perf-roadmap/train-native.md section 0, item 13). With every UE8M0 scale byte 0x7F (2^0) the
// block-scaled form multiplies the same codes by 1.0: the result is the plain product. This atom is a drop-in
// replacement for cute::SM120_16x8x32_TN<A, B, float> (same fragment layouts, same registers, same traits): the
// scales are immediates in registers, so no scale-factor tensor exists in memory and the collective mainloop is
// the plain FP8 one (sm120_mma_tma.hpp), unchanged.
//
// Every byte of the 32-bit scale registers is 0x7F, so the byte selector (bid) and the thread selector (tid) the
// instruction applies cannot pick anything but 1.0.
#pragma once

#include <cstdint>

#include "cute/arch/mma_sm120.hpp"
#include "cute/atom/mma_traits_sm120.hpp"
#include "cutlass/numeric_types.h"

namespace surogate_fork::fp8_bs {

/// All four bytes 0x7F: UE8M0 2^0, the unit scale of every 32-wide K block.
inline constexpr std::uint32_t kUnitScaleWord = 0x7F7F7F7Fu;

template <class AType, class BType>
struct UnitScaleOp;  // only the specializations below exist

#if defined(CUTE_ARCH_MXF8F6F4_MMA_ENABLED)
#define SUROGATE_FORK_FP8_BS_ASM(TYPES)                                                                                \
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32." TYPES ".f32.ue8m0 " \
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, "      \
                 "{%18, %19};\n"                                                                                       \
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)                                                              \
                 : "r"(a0),                                                                                            \
                   "r"(a1),                                                                                            \
                   "r"(a2),                                                                                            \
                   "r"(a3),                                                                                            \
                   "r"(b0),                                                                                            \
                   "r"(b1),                                                                                            \
                   "f"(c0),                                                                                            \
                   "f"(c1),                                                                                            \
                   "f"(c2),                                                                                            \
                   "f"(c3),                                                                                            \
                   "r"(kUnitScaleWord),                                                                                \
                   "h"(uint16_t(0)),                                                                                   \
                   "h"(uint16_t(0)),                                                                                   \
                   "r"(kUnitScaleWord),                                                                                \
                   "h"(uint16_t(0)),                                                                                   \
                   "h"(uint16_t(0)))
#else
#define SUROGATE_FORK_FP8_BS_ASM(TYPES) \
    CUTE_INVALID_CONTROL_PATH("surogate_fork::fp8_bs::UnitScaleOp needs CUTE_ARCH_MXF8F6F4_MMA_ENABLED (sm_120a)")
#endif

#define SUROGATE_FORK_FP8_BS_OP(A, B, TYPES)                 \
    template <>                                              \
    struct UnitScaleOp<A, B> {                               \
        using DRegisters = float[4];                         \
        using ARegisters = uint32_t[4];                      \
        using BRegisters = uint32_t[2];                      \
        using CRegisters = float[4];                         \
        CUTE_HOST_DEVICE static void fma(float& d0,          \
                                         float& d1,          \
                                         float& d2,          \
                                         float& d3,          \
                                         uint32_t const& a0, \
                                         uint32_t const& a1, \
                                         uint32_t const& a2, \
                                         uint32_t const& a3, \
                                         uint32_t const& b0, \
                                         uint32_t const& b1, \
                                         float const& c0,    \
                                         float const& c1,    \
                                         float const& c2,    \
                                         float const& c3) {  \
            SUROGATE_FORK_FP8_BS_ASM(TYPES);                 \
        }                                                    \
    };

SUROGATE_FORK_FP8_BS_OP(cutlass::float_e4m3_t, cutlass::float_e4m3_t, "e4m3.e4m3")
SUROGATE_FORK_FP8_BS_OP(cutlass::float_e4m3_t, cutlass::float_e5m2_t, "e4m3.e5m2")
SUROGATE_FORK_FP8_BS_OP(cutlass::float_e5m2_t, cutlass::float_e4m3_t, "e5m2.e4m3")

#undef SUROGATE_FORK_FP8_BS_OP
#undef SUROGATE_FORK_FP8_BS_ASM

/// The atom for (A, B): kUnitScale selects the block-scaled instruction above, otherwise CuTe's plain one
/// (the probe builds both from the same kernel template to compare the two instructions and nothing else).
template <class AType, class BType, bool kUnitScale>
using MmaOp = cute::conditional_t<kUnitScale, UnitScaleOp<AType, BType>, cute::SM120_16x8x32_TN<AType, BType, float>>;

}  // namespace surogate_fork::fp8_bs

namespace cute {

// Same thread/value layouts as the plain atom: the block-scaled m16n8k32 instruction takes A, B, C and D in the
// fragments of mma.sync m16n8k32 (PTX ISA, "Matrix fragments for mma.m16n8k32 with .kind::mxf8f6f4").
template <class AType, class BType>
struct MMA_Traits<surogate_fork::fp8_bs::UnitScaleOp<AType, BType>>
    : MMA_Traits<SM120_16x8x32_TN<AType, BType, float>> {};

}  // namespace cute
