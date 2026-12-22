#pragma once

// The device side of ledger T89 (surogate_fork/decode_pdl.h): the prologue every dependent kernel
// of the decode chain runs as its first statement, before any memory access and before any early
// return. fork/tools/pdl_sass_check.py checks the compiled kernels for exactly this: no global or
// generic memory instruction and no EXIT on any path that has not passed griddepcontrol.wait
// (SASS ACQBULK), and a griddepcontrol.launch_dependents (SASS PREEXIT) on every path to EXIT.

#include "core/pdl.cuh"

namespace surogate_fork::decode_pdl {

/// Wait for the kernel this launch depends on to complete, then let the next dependent launch be
/// scheduled. With Dependent false (the plain instantiation) it compiles to nothing.
template <bool Dependent>
__device__ __forceinline__ void enter() {
    if constexpr (Dependent) {
        sinfer::pdl::wait_for_dependencies();
        sinfer::pdl::trigger_dependents();
    }
}

} // namespace surogate_fork::decode_pdl
