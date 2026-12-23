// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T98: the device side of the SM 12.0 NVFP4 tile table (surogate_fork/nvfp4_sm120_tile_rule.h) for
// nvfp4_cutlass_tile_for and nvfp4_cublaslt_prewarm (csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp). Header
// only: SUROGATE_SERVE_NVFP4_SM120_RULE and the current device's compute capability and SM count are read once per
// process, at the first call (the rule upstream's device_is_gb10 follows).

#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#include "surogate_fork/nvfp4_sm120_tile_rule.h"

namespace surogate_fork::nvfp4_sm120 {

/// The SM count when the table is on and the device is SM 12.0 (GB10, 12.1, keeps its own rule), else 0.
inline int table_sm_count() noexcept {
    static const int sms = [] {
        if (parse_rule(std::getenv(kSwitch)) != Rule::Table) {
            return 0;
        }
        int device = 0, major = 0, minor = 0, count = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        const bool on = major == 12 && minor == 0 && count > 0;
        std::fprintf(stderr,
                     "[fork T98] %s=table: %s (cc %d.%d, %d SMs, %s rows)\n",
                     kSwitch,
                     on ? "2-63 token NVFP4 GEMMs take the SM 12.0 tile table" : "not an SM 12.0 card, rows rule kept",
                     major,
                     minor,
                     count,
                     on && count == kTableSmCount ? "measured and derived" : "derived");
        return on ? count : 0;
    }();
    return sms;
}

/// The table's tile for this call, or kNoChoice (the caller's rule then stands).
inline int rule_tile(int rows, int k, int tokens) noexcept {
    const int sms = table_sm_count();
    return sms > 0 ? table_tile(rows, k, tokens, sms) : kNoChoice;
}

}  // namespace surogate_fork::nvfp4_sm120
