// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// A CUDA-free stand-in for <cuda_runtime.h>, for fork/native/tests/host/nvfp4_sm120_tile_rule_device_check.cpp only:
// the four runtime calls surogate_fork/nvfp4_sm120_tile_rule_device.h makes, answering from a device the check sets
// (compute capability and SM count from SUROGATE_FORK_STUB_CC_MAJOR, _MINOR and _SMS) and counting the queries, so
// the check can show that the rows rule never asks the device.

#pragma once

#include <cstdlib>

enum cudaError_t { cudaSuccess = 0, cudaErrorNoDevice = 100 };
enum cudaDeviceAttr {
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrMultiProcessorCount = 16,
};

inline int nvfp4_stub_queries = 0;

inline int nvfp4_stub_env(const char* name, int fallback) {
    const char* raw = std::getenv(name);
    return raw != nullptr ? std::atoi(raw) : fallback;
}

inline cudaError_t cudaGetDevice(int* device) {
    ++nvfp4_stub_queries;
    *device = 0;
    return nvfp4_stub_env("SUROGATE_FORK_STUB_NO_DEVICE", 0) != 0 ? cudaErrorNoDevice : cudaSuccess;
}

inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int) {
    ++nvfp4_stub_queries;
    switch (attr) {
        case cudaDevAttrComputeCapabilityMajor: *value = nvfp4_stub_env("SUROGATE_FORK_STUB_CC_MAJOR", 12); break;
        case cudaDevAttrComputeCapabilityMinor: *value = nvfp4_stub_env("SUROGATE_FORK_STUB_CC_MINOR", 0); break;
        case cudaDevAttrMultiProcessorCount: *value = nvfp4_stub_env("SUROGATE_FORK_STUB_SMS", 170); break;
    }
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() {
    return cudaSuccess;
}
