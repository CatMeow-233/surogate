// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host check of ledger T98's device glue (surogate_fork/nvfp4_sm120_tile_rule_device.h) as nvfp4_cutlass_tile_for and
// nvfp4_cublaslt_prewarm compile it, against the CUDA stand-in in nvfp4_sm120_cuda_stub/cuda_runtime.h. Run by
// fork/patches/tests/native/test_nvfp4_sm120_table.py, one process per switch value (the glue reads the switch and
// the device once per process). For each call order of the engine (prewarm first, then the GEMMs of a decode round
// at 1, 2, 63, 64, 128, 192, 255, 256 and 2048 tokens on the Qwen3-8B shapes) it prints
//   SMS <table_sm_count()>
//   TILE <rows> <k> <tokens> <rule_tile(...)>
//   QUERIES <CUDA runtime calls made>
// or, when the glue refuses the value, REFUSED <message> (twice: the refusal stands at every call).

#include "surogate_fork/nvfp4_sm120_tile_rule_device.h"

#include <cstdio>
#include <stdexcept>

namespace t = surogate_fork::nvfp4_sm120;

int main() {
    for (int attempt = 0; attempt < 2; ++attempt) {
        try {
            std::printf("SMS %d\n", t::table_sm_count());  // nvfp4_cublaslt_prewarm, before the first capture
        } catch (const std::invalid_argument& error) {
            std::printf("REFUSED %s\n", error.what());
            if (attempt == 1) {
                std::printf("QUERIES %d\n", nvfp4_stub_queries);
                return 0;
            }
            continue;
        }
        break;
    }
    const int shapes[][2] = {{6144, 4096}, {4096, 4096}, {24576, 4096}, {4096, 12288}, {1024, 4096}};
    for (const auto& shape : shapes) {
        for (int tokens : {1, 2, 63, 64, 128, 192, 255, 256, 2048}) {
            std::printf("TILE %d %d %d %d\n", shape[0], shape[1], tokens, t::rule_tile(shape[0], shape[1], tokens));
        }
    }
    std::printf("QUERIES %d\n", nvfp4_stub_queries);
    return 0;
}
