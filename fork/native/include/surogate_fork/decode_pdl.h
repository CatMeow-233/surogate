#pragma once

// Programmatic dependent launch (PDL) on the in-house GGUF decode chain (ledger T89).
//
// Switch: SUROGATE_FORK_SERVE_DECODE_PDL=1, read once per process, default off. It is also off when
// upstream's sinfer::pdl::pdl_supported() is false (SUROGATE_SERVE_NO_PDL set, or a device below
// sm_90). Off, every hook below returns false and upstream's plain launch runs.
//
// On, these kernels run as fork twins launched with cudaLaunchAttributeProgrammaticStreamSerialization
// (sinfer::pdl::launch_dependent), for calls of 1..kMaxTokens columns:
//   rmsnorm_cta_bf16x2_kernel  (Plain, Offset)       launch_rmsnorm_cta, ops/launcher/rmsnorm.cu
//   rmsnorm_d2048_bf16x2_kernel (Plain)              launch_rmsnorm, ops/launcher/rmsnorm.cu
//   quantize_q8_1_planes_kernel                      quantize_q8_1_planes_launch, ggml_q8_1.cu
//   dense_decode_kernel<Q4_K | Q5_K | Q6_K>          run_dense, ggml_linear.cu (also linear_add)
//   swiglu_decode_kernel<K-quant, K-quant, 2>        swiglu_decode_launch, ggml_swiglu.cu
//   and, when their own switches are on, T62's dense_decode_ranges_kernel and T63's rmsnorm_q8
//   kernels (fork/native/serve/ggml/ggml_decode_fusion.cu) as their dependent instantiations.
// A twin is the upstream kernel's body unchanged, with one prologue in front of its first
// statement: griddepcontrol.wait, then griddepcontrol.launch_dependents (decode_pdl.cuh).
//
// Why the outputs are the bits of the plain launches (the argument the SASS check enforces):
//   R1  A twin issues no global or generic memory instruction before its wait, on any path
//       (only constant-bank parameter loads and special-register reads come first).
//   R2  Every thread of a twin executes the wait before it can exit.
//   The wait returns once every kernel the launch depends on has completed and its writes are
//   visible. A dependent launch depends on the kernel before it in the stream (the programmatic
//   edge of a captured graph is the same edge). So when a twin's wait returns, its predecessor P
//   has completed. If P was launched plainly, P started after everything before it had completed;
//   if P is a twin, P completed only after its own wait returned (R2). By induction everything
//   before the twin in stream order has completed when its wait returns, which is the state a
//   plain launch starts in, and by R1 the twin touches memory only from then on: it reads and
//   writes what the plain launch would, so read-after-write and write-after-read hazards are the
//   plain launch's. The trigger only lets the next dependent be scheduled early; it orders no
//   memory, so what a twin writes after triggering does not matter to its successor, which waits
//   for completion. A predecessor that never triggers (cuBLASLt, CUTLASS, every unconverted
//   kernel, T46's and T58's kernels) only means the twin is scheduled when that kernel's blocks
//   have exited. A memcpy, memset, host or event node before a twin is an ordinary edge.
//   A kernel launched plainly after a twin waits for the twin's completion as before.
//   The upstream PDL users launch their first kernel plainly and keep their own pairing:
//   ops/gdn_input_proj/q4_q5; sparse_moe decode (D3 and D4 behind the plain D1/D2, every GGUF
//   codec) and small_t (S2 behind S1); FA3's split combine behind the forward (sm_90). A twin can
//   follow one of their dependents (the next layer's norm twin after sparse_moe's D4, the o
//   projection's q8 twin after the combine). Its wait then returns when that dependent completed,
//   and the dependent completes only after its own wait returned in at least one block (D3, D4 and
//   S2 wait first in every block; the combine's last block always waits, since the tile counter it
//   resets is always set), so its primary and everything before it completed too: the state a
//   plain launch starts in, as for any predecessor.
//
// Calls outside the twins' domain (wider batches, other formats, other epilogues) and every call
// with the switch off launch exactly as upstream. The arithmetic is the upstream kernels' (the
// bodies are pinned by digest in fork/patches/tests/native/test_decode_pdl.py, and their SASS minus
// the two PDL instructions is compared with the upstream kernels'), so the switch changes no output
// bit; confirmed on a GPU only by sinfer_fork_decode_pdl_test.

#include "surogate_fork/decode_pdl_policy.h"

#include "ops/linear/ggml/ggml_mmvq.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace surogate_fork::decode_pdl {

using sinfer::ops::detail::ggml::GgmlType;

/// SUROGATE_FORK_SERVE_DECODE_PDL=1 and sinfer::pdl::pdl_supported(); read once per process.
[[nodiscard]] bool enabled() noexcept;

/// rmsnorm_cta_bf16x2_kernel<Plain or Offset, block, max pairs> over `rows` rows of width d, as a
/// dependent launch. False (nothing launched) when off, rows outside 1..kMaxTokens, or another block.
bool rmsnorm_cta(bool unit_offset, int block, const __nv_bfloat162* x, const __nv_bfloat162* weight,
                 __nv_bfloat162* out, std::int32_t d, std::int64_t rows, float eps,
                 cudaStream_t stream);

/// rmsnorm_d2048_bf16x2_kernel<Plain>, as a dependent launch; false as rmsnorm_cta.
bool rmsnorm_d2048(const __nv_bfloat162* x, const __nv_bfloat162* weight, __nv_bfloat162* out,
                   std::int64_t rows, float eps, cudaStream_t stream);

/// quantize_q8_1_planes_kernel over [k, tokens], as a dependent launch (one launch: tokens <= 8).
bool q8_planes(const __nv_bfloat16* x, std::int32_t k, std::int32_t tokens, std::int8_t* codes,
               __half2* ds, cudaStream_t stream);

/// dense_decode_kernel<Codec> for a Q4_K, Q5_K or Q6_K weight, grid (rows, tokens), as a dependent
/// launch. The caller has already chosen that kernel (run_dense's row branch).
bool dense_decode(GgmlType type, const void* blocks, const std::int8_t* codes, const __half2* ds,
                  std::int32_t rows, std::int32_t k, std::int32_t tokens, __nv_bfloat16* out,
                  bool accumulate, cudaStream_t stream);

/// swiglu_decode_kernel<Gate, Up, 2> for two K-quant formats, as a dependent launch. The caller has
/// already chosen that kernel (swiglu_decode_launch's scalar route).
bool swiglu_decode(GgmlType gate_type, const void* gate, GgmlType up_type, const void* up,
                   const std::int8_t* codes, const __half2* ds, std::int32_t rows, std::int32_t k,
                   std::int32_t tokens, __nv_bfloat16* out, cudaStream_t stream);

/// Dependent launches the calling thread has made, per Kind: what the GPU test reads to see that
/// the switch really took the twins. Not read on the serve path.
struct LaunchCounts {
    std::uint64_t by_kind[kKinds] = {};
};
[[nodiscard]] LaunchCounts launch_counts() noexcept;
/// For the T62/T63 launchers, which make their dependent launches themselves.
void count(Kind kind) noexcept;

} // namespace surogate_fork::decode_pdl
