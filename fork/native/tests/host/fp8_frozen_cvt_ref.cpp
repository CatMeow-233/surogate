// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0
//
// NVIDIA's host implementation of the E4M3 conversion (cuda_fp8.h), linked into fp8_frozen_check when the CUDA
// headers are found (fork/patches/tests/native/test_fp8_frozen_weights.py), so that the check's own conversion model
// is compared with the conversion the kernels run. A separate translation unit: fp8_frozen_check.cpp defines its
// own CUDA stubs, which would collide with the toolkit headers.

#include <cuda_fp8.h>

unsigned char nvidia_e4m3_satfinite(float x) {
    return static_cast<unsigned char>(
        __nv_cvt_float_to_fp8(x, __nv_saturation_t::__NV_SATFINITE, __nv_fp8_interpretation_t::__NV_E4M3));
}
