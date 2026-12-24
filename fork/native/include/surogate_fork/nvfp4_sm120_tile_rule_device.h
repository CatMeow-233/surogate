// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// T98: the device side of the SM 12.0 NVFP4 tile table (surogate_fork/nvfp4_sm120_tile_rule.h) for
// nvfp4_cutlass_tile_for and nvfp4_cublaslt_prewarm (csrc/src/serve/ops/linear/nvfp4/nvfp4_cublaslt.cpp). Header
// only: SUROGATE_SERVE_NVFP4_SM120_RULE and the current device's compute capability and SM count are read once per
// process, at the first call (the rule upstream's device_is_gb10 follows). A value other than unset, empty, rows,
// table or table255 is refused there: std::invalid_argument from nvfp4_cublaslt_prewarm (which the engine calls before
// its first capture) or from the first NVFP4 GEMM, at every call until the value is fixed.

#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "surogate_fork/nvfp4_sm120_tile_rule.h"

namespace surogate_fork::nvfp4_sm120 {

struct TableState {
    int sm_count = 0;         // 0: the table is off (rows rule, or not an SM 12.0 card)
    std::int32_t last = 0;    // the last token count the table answers (kMaxTokens or kMaxTokensWide)
};

/// The switch and the card, read once. Throws std::invalid_argument for a value parse_rule calls Invalid.
inline const TableState& table_state() {
    static const TableState state = [] {
        const char* raw = std::getenv(kSwitch);
        const Rule rule = parse_rule(raw);
        if (rule == Rule::Invalid) {
            throw std::invalid_argument(std::string(kSwitch) + "=" + raw + ": expected rows, table or table255");
        }
        if (rule == Rule::Rows) {
            return TableState{};
        }
        int device = 0, major = 0, minor = 0, count = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return TableState{};
        }
        const bool on = major == 12 && minor == 0 && count > 0;
        const bool wide = rule == Rule::Table255;
        std::fprintf(stderr,
                     "[fork T98] %s=%s: %s (cc %d.%d, %d SMs, %s rows)\n",
                     kSwitch,
                     wide ? "table255" : "table",
                     !on   ? "not an SM 12.0 card, rows rule kept"
                     : wide ? "2-255 token NVFP4 GEMMs take the SM 12.0 tile table"
                            : "2-63 token NVFP4 GEMMs take the SM 12.0 tile table",
                     major,
                     minor,
                     count,
                     on && count == kTableSmCount ? "measured and derived" : "derived");
        return on ? TableState{count, max_tokens(rule)} : TableState{};
    }();
    return state;
}

/// The SM count when the table is on and the device is SM 12.0 (GB10, 12.1, keeps its own rule), else 0.
inline int table_sm_count() {
    return table_state().sm_count;
}

/// The table's tile for this call, or kNoChoice (the caller's rule then stands).
inline int rule_tile(int rows, int k, int tokens) {
    const TableState& state = table_state();
    return state.sm_count > 0 ? table_tile(rows, k, tokens, state.sm_count, state.last) : kNoChoice;
}

}  // namespace surogate_fork::nvfp4_sm120
