#pragma once

// Programmatic dependent launch (PDL) of the one-token NVFP4 GEMVs (ledger T145; extends T89's
// chain, surogate_fork/decode_pdl.h, to the NVFP4 A16 decode route).
//
// Switch: SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL, read once per process, default off.
//   unset, "" or "0"  off: every hook returns false and upstream's plain launch runs
//   "1"               the twins below, launched as programmatic dependents, wait first
//   "2"               as "1", and before the wait each warp issues prefetch.global.L2 for the
//                     code bytes of the weight rows it is about to read
// Any other value is refused (std::invalid_argument) at the first hook call, which the engine makes
// when it warms up or captures its first decode graph, before it serves a request. The switch is also off when upstream's
// sinfer::pdl::pdl_supported() is false (SUROGATE_SERVE_NO_PDL set, or a device below sm_90). One
// line on stderr when it is set to 1 or 2 says which mode runs (or that PDL is unavailable).
//
// On, these launches (all at one token: the callers are the decode routes) run as fork twins:
//   nvfp4_gemv_kernel<G, S, E, O>        launch_exact and launch_generic (ops/linear/nvfp4/nvfp4_gemv.cu),
//                                        nvfp4_attn_input_decode.cu, nvfp4_gdn_input_decode.cu,
//                                        nvfp4_gdn_snapshot_decode.cu, nvfp4_linear_add_decode.cu
//   nvfp4_linear_swiglu_decode_kernel    nvfp4_linear_swiglu_decode.cu
// A twin is the upstream kernel's body unchanged behind one prologue (surogate_fork/nvfp4_decode_pdl.cuh):
// in mode 2 the weight prefetch, then griddepcontrol.wait and griddepcontrol.launch_dependents
// (decode_pdl::enter<true>, T89's). The twins are templates instantiated in the upstream translation
// units, because three of the Output policies they take are local to those files.
//
// Why the outputs are the plain launches' bits: T89's rules R1 and R2 (decode_pdl.h), checked on the
// SASS by fork/tools/pdl_sass_check.py. R1 allows L2 prefetches (CCTL.*.PF*) before the wait, and
// only those: a prefetch returns no value to a register and writes nothing, and L2 is the point of
// coherence of device memory, so a later load still sees what the predecessor writes before its
// completion; nothing is filled into L1 before the wait. The source keeps the prefetch to the weight
// codes (the twins' extra parameter prefetch_codes, which the hooks fill with the same `codes`
// pointer; test_nvfp4_decode_pdl.py checks it), which nothing writes while the engine serves, so the
// prefetch also never pulls a line its predecessor is still writing. A twin
// behind a predecessor that never triggers (cuBLASLt, CUTLASS, the gated norm, attention, every
// unconverted kernel) is scheduled when that kernel's blocks have exited, as T89 states.
//
// Where it can help: behind T89's norm twins (SUROGATE_FORK_SERVE_DECODE_PDL=1), which trigger as
// their first statement: the GEMV's blocks become resident while the norm's few blocks run, and in
// mode 2 the first wave's weight lines stream into L2 meanwhile. Behind a GEMV twin (gate|up -> down)
// the successor's blocks only fit in the predecessor's tail. With T89 off the GEMV twins' main
// predecessors launch plainly and never trigger, so little is hidden. Speed is unmeasured (pending
// RTX 5090 measurement), so the switch is off by default; outputs are bit-identical by construction,
// confirmed on a GPU only by sinfer_fork_nvfp4_decode_pdl_test.

#include "surogate_fork/nvfp4_decode_pdl_policy.h"

#include <cstdint>

namespace surogate_fork::nvfp4_decode_pdl {

/// The mode SUROGATE_FORK_SERVE_NVFP4_DECODE_PDL selects, Off when sinfer::pdl::pdl_supported() is
/// false; read once per process (throws std::invalid_argument for a value parse_mode refuses).
[[nodiscard]] Mode mode();

/// Dependent launches the calling thread has made, per Kind and per mode (index 0: Wait, 1:
/// Prefetch): what the GPU test reads to see that the switch really took the twins.
struct LaunchCounts {
    std::uint64_t by_kind[kKinds][2] = {};
};
[[nodiscard]] LaunchCounts launch_counts() noexcept;
void count(Kind kind, Mode mode) noexcept;

} // namespace surogate_fork::nvfp4_decode_pdl
