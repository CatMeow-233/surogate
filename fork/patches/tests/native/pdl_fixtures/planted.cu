// Planted mistakes for fork/tools/pdl_sass_check.py (ledger T89). Each kernel's name says what the
// checker must report: pdl_ok_* passes every rule, pdl_bad_r<N>_* fails rule R<N> (R3 only under
// --require-trigger). planted.sm_120a.sass next to this file is its cuobjdump -sass output for
// sm_120a (nvcc 13.5, -O3), so the checker's results are tested without nvcc as well;
// fork/patches/tests/native/test_decode_pdl.py rebuilds it when nvcc is found and compares the results.
#include <cuda_runtime.h>

#define WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")

// The twins' shape: wait, trigger, then everything else.
__global__ void pdl_ok_basic(const float* x, float* y, int n) {
    WAIT();
    TRIGGER();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    y[i] = x[i] * 2.0f;
}

// An L2 prefetch of a weight before the wait reads nothing into a register.
__global__ void pdl_ok_prefetch(const float* __restrict__ w, const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    asm volatile("prefetch.global.L2 [%0];" ::"l"(w + i));
    WAIT();
    TRIGGER();
    if (i >= n) { return; }
    y[i] = x[i] * __ldg(w + i);
}

// A division's slow path is a CALL into a subroutine of the same function.
__global__ void pdl_ok_call(const float* x, float* y, int n) {
    WAIT();
    TRIGGER();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = 1.0f / x[i]; }
}

// Shared memory before the wait is not global memory.
__global__ void pdl_ok_shared(const float* x, float* y) {
    __shared__ float tile[64];
    tile[threadIdx.x & 63] = static_cast<float>(threadIdx.x);
    __syncthreads();
    WAIT();
    TRIGGER();
    y[threadIdx.x] = x[threadIdx.x] + tile[(threadIdx.x + 1) & 63];
}

__global__ void pdl_bad_r1_load(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float v = i < n ? x[i] : 0.0f;
    WAIT();
    TRIGGER();
    if (i < n) { y[i] = v * 2.0f; }
}

__global__ void pdl_bad_r1_store(float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = 0.0f; }
    WAIT();
    TRIGGER();
    if (i < n) { y[i] += 1.0f; }
}

__global__ void pdl_bad_r1_atomic(int* counter) {
    atomicAdd(counter, 1);
    WAIT();
    TRIGGER();
}

// A read-only weight is still rejected: the rule does not know which buffers the producer writes.
__global__ void pdl_bad_r1_weight(const float* __restrict__ w, const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float wi = i < n ? __ldg(w + i) : 0.0f;
    WAIT();
    TRIGGER();
    if (i < n) { y[i] = x[i] * wi; }
}

// The wait on one thread only: every other thread reads before any wait.
__global__ void pdl_bad_r1_branch_wait(const float* x, float* y) {
    if (threadIdx.x == 0) { WAIT(); }
    TRIGGER();
    y[threadIdx.x] = x[threadIdx.x];
}

// A loop of loads ahead of the wait.
__global__ void pdl_bad_r1_loop(const float* x, float* y, int n) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { sum += x[i]; }
    WAIT();
    TRIGGER();
    y[threadIdx.x] = sum;
}

// cp.async (LDGSTS) of the activation before the wait.
__global__ void pdl_bad_r1_cp_async(const float4* x, float* y) {
    __shared__ float4 tile[128];
    const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(&tile[threadIdx.x & 127]));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(x + threadIdx.x));
    asm volatile("cp.async.wait_all;" ::: "memory");
    WAIT();
    TRIGGER();
    y[threadIdx.x] = tile[threadIdx.x & 127].x;
}

// No memory before the wait, but a block past the end exits without waiting: R2.
__global__ void pdl_bad_r2_early_exit(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    WAIT();
    TRIGGER();
    y[i] = x[i] * 2.0f;
}

// The wait forgotten: every memory instruction and every exit is before a wait (R1 and R2).
__global__ void pdl_bad_r2_no_wait(const float* x, float* y, int n) {
    TRIGGER();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = x[i]; }
}

// Correct, but never triggers: the next dependent is scheduled only at exit (R3, speed only).
__global__ void pdl_bad_r3_no_trigger(const float* x, float* y, int n) {
    WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { y[i] = x[i]; }
}

// The trigger on one branch only (R3).
__global__ void pdl_bad_r3_branch_trigger(const float* x, float* y, int n) {
    WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        TRIGGER();
        y[i] = x[i];
    }
}
