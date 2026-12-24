// Fewer launches on the GGUF K-quant decode path (ledger T62, T63); see
// surogate_fork/ggml_decode_fusion.h for what each switch does and where it is taken.
//
// Both kernels here are upstream kernels with more work per launch, never other arithmetic (each
// also has a Dependent = true instantiation for T89's dependent launches, surogate_fork/decode_pdl.h):
//
//   dense_decode_ranges_kernel  dense_decode_kernel<Codec> (ops/linear/ggml/ggml_dense_decode.cuh)
//                               over up to four row ranges, each with its own format: the row's
//                               dense_k_dot<Codec> and the same rounding store.
//   rmsnorm_q8_cta_kernel       rmsnorm_cta_bf16x2_kernel and rmsnorm_d2048_bf16x2_kernel
//   rmsnorm_q8_d2048_kernel     (ops/kernel/rmsnorm.cuh), copied with their loads, reduction and
//                               stores unchanged, plus the quantise of quantize_q8_1_planes_kernel
//                               (ops/linear/ggml/ggml_q8_1.cu) on the values they store.
//
// fork/patches/tests/native/test_ggml_decode_fusion.py pins the upstream bodies these copy and
// the routing conditions they mirror.

#include "surogate_fork/decode_pdl.cuh"
#include "surogate_fork/decode_pdl.h"
#include "surogate_fork/ggml_decode_fusion.h"
#include "surogate_fork/ggml_decode_rows_policy.h" // T82
#include "surogate_fork/ggml_q8_planes_arith.h"

#include "core/device.h"
#include "core/engine_context.h"
#include "core/pdl.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear/ggml/ggml_dense_decode.cuh"
#include "ops/linear/ggml/ggml_q8_1.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace surogate_fork::ggml_decode_fusion {
namespace {

namespace gg = sinfer::ops::detail::ggml;
// norm_q8_planes_bytes (ggml_norm_q8.h, CUDA-free) spells q8_1_bytes' block out.
static_assert(sizeof(gg::block_q8_1) == 36 && gg::QK8_1 == 32, "norm_q8_planes_bytes assumes 36-byte blocks of 32");
using sinfer::ops::RmsEpilogue;

bool switch_on(const char* name) noexcept {
    const char* raw = std::getenv(name);
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

// ======================================================================= T62: dense_decode ranges

using ranges::kQ4K;
using ranges::kQ5K;
using ranges::kQ6K;
// The launch table and the row selection: surogate_fork/ggml_decode_ranges.h, which the host
// check runs as well.
using RangeArgs = ranges::Table<const void*, __nv_bfloat16*>;
using RangeSpec = ranges::Spec<const void*, __nv_bfloat16*>;

// One row of one range: dense_decode_kernel<Codec>'s body for (row, token), with its store.
template <class Codec>
__device__ __forceinline__ void range_row(const void* blocks, int row, int rows, int token,
                                          const std::int8_t* __restrict__ codes,
                                          const __half2* __restrict__ ds, int k,
                                          __nv_bfloat16* out, bool accumulate) {
    const auto* weights = static_cast<const typename Codec::Block*>(blocks);
    const float acc = gg::dense_k_dot<Codec>(weights + static_cast<std::int64_t>(row) * (k / gg::QK_K),
                                             codes + static_cast<std::int64_t>(token) * k,
                                             ds + static_cast<std::int64_t>(token) * (k / 32), k);
    if ((threadIdx.x & 31) == 0) {
        const auto i = static_cast<std::int64_t>(token) * rows + row;
        out[i]       = __float2bfloat16_rn(acc + (accumulate ? __bfloat162float(out[i]) : 0.0f));
    }
}

// The row a pick selected, with the body of its format: only the formats in `Codecs` (bit
// 1 << ranges::Codec) are compiled in.
template <int Codecs>
__device__ __forceinline__ void range_pick_row(const ranges::Pick<const void*, __nv_bfloat16*>& p,
                                               int token, const std::int8_t* __restrict__ codes,
                                               const __half2* __restrict__ ds, int k,
                                               bool accumulate) {
    if constexpr ((Codecs & (1 << kQ4K)) != 0) {
        if (p.codec == kQ4K) {
            range_row<gg::GgmlQ4KPrefill>(p.blocks, p.local, p.rows, token, codes, ds, k, p.out,
                                          accumulate);
            return;
        }
    }
    if constexpr ((Codecs & (1 << kQ5K)) != 0) {
        if (p.codec == kQ5K) {
            range_row<gg::GgmlQ5KPrefill>(p.blocks, p.local, p.rows, token, codes, ds, k, p.out,
                                          accumulate);
            return;
        }
    }
    if constexpr ((Codecs & (1 << kQ6K)) != 0) {
        if (p.codec == kQ6K) {
            range_row<gg::GgmlQ6KPrefill>(p.blocks, p.local, p.rows, token, codes, ds, k, p.out,
                                          accumulate);
            return;
        }
    }
}

// Grid (sum of the ranges' rows, tokens), one warp a block, as dense_decode_kernel's grid
// (rows, tokens) for each range. The range is uniform over a block, so the switch never diverges.
// `Codecs` is the set of formats the launch holds (bit 1 << ranges::Codec): only those bodies are
// compiled in, so a launch of one format stays near upstream's register count (sm_120a: Q4_K 51
// against 45, Q5_K 58 against 56, Q6_K 80 against 74), and a mixed launch takes the largest of its
// formats'. One-warp blocks are capped at 24 per SM on sm_120, so residency is the same either way.
// `accumulate` is false on every call (the projections overwrite); it stays a runtime operand so
// the store is the expression dense_decode_kernel evaluates.
// `Dependent` (T89, SUROGATE_FORK_SERVE_DECODE_PDL): the instantiation launched as a programmatic
// dependent, which waits for its predecessor before its first statement (decode_pdl.cuh).
template <int Codecs, bool Dependent = false>
__global__ __launch_bounds__(32) void dense_decode_ranges_kernel(
    const RangeArgs args, const std::int8_t* __restrict__ codes, const __half2* __restrict__ ds,
    int k, bool accumulate) {
    surogate_fork::decode_pdl::enter<Dependent>();
    const int token = blockIdx.y;
    const auto p    = ranges::pick(args, static_cast<int>(blockIdx.x));
    range_pick_row<Codecs>(p, token, codes, ds, k, accumulate);
}

// T82: the same rows, Rows warps a block (warp w of block b takes launch row b * Rows + w, so a
// block may hold rows of two ranges; the range is uniform over a warp). One column only
// (grid.y == 1). Always bounded for 32 resident warps an SM (at most 64 registers), whatever
// SUROGATE_FORK_GGML_DECODE_ROWS_WARPS says: at 40 registers ptxas puts 8-48 bytes of every format
// set but Q4_K alone on the stack (sm_120a, nvcc 13.5), and this file's kernels keep off local memory.
template <int Codecs, int Rows>
__global__ __launch_bounds__(ggml_decode_rows::threads(Rows), ggml_decode_rows::min_blocks(Rows, 32, false))
void dense_decode_ranges_rows_kernel(const RangeArgs args, const std::int8_t* __restrict__ codes,
                                     const __half2* __restrict__ ds, int k, bool accumulate) {
    const std::int64_t row =
        ggml_decode_rows::warp_row(blockIdx.x, static_cast<int>(threadIdx.x >> 5), Rows);
    if (row >= args.total) { return; }
    const auto p = ranges::pick(args, static_cast<int>(row));
    range_pick_row<Codecs>(p, 0, codes, ds, k, accumulate);
}

// ======================================================================= T63: rmsnorm + q8 planes

// The quantise of quantize_q8_1_planes_kernel for the pair a lane just stored: kPairLanes lanes
// hold one 32-value group (pairs % kPairLanes == 0, so a shuffle segment is wholly inside or
// outside the row). Every lane of the warp takes part in the shuffles; only `valid` lanes store.
// The lane layout (pair_amax, code_pair_index, ds_lane, ds_index) is ggml_q8_planes_arith.h's,
// which the host check emulates row by row.
__device__ __forceinline__ void q8_store_pair(__nv_bfloat162 stored, bool valid, int pair,
                                              std::int8_t* __restrict__ codes_row,
                                              __half2* __restrict__ ds_row) {
    const float2 v = __bfloat1622float2(stored);
    const float amax = sinfer::ops::warp_max<ggml_q8::kPairLanes>(ggml_q8::pair_amax(v.x, v.y));
    const float d    = ggml_q8::scale(amax);
    const std::int8_t q0 = ggml_q8::code(v.x, amax, d);
    const std::int8_t q1 = ggml_q8::code(v.y, amax, d);
    const int sum =
        sinfer::ops::warp_sum<ggml_q8::kPairLanes>(static_cast<int>(q0) + static_cast<int>(q1));
    if (valid) {
        char2 codes;
        codes.x = q0;
        codes.y = q1;
        reinterpret_cast<char2*>(codes_row)[ggml_q8::code_pair_index(pair)] = codes;
        if (ggml_q8::ds_lane(pair)) {
            ds_row[ggml_q8::ds_index(pair)] = __floats2half2_rn(d, ggml_q8::code_sum(d, sum));
        }
    }
}

// rmsnorm_cta_bf16x2_kernel<Epilogue, Block, MaxPairsPerThread> (Plain and Offset only, so no z),
// with the planes written beside `out`. The loads, the sum, the reduction and the BF16 store are
// upstream's lines; lanes past the row hold zeros instead of uninitialised registers, because they
// now join the quantise's shuffles. `Dependent`: as dense_decode_ranges_kernel's (T89).
template <RmsEpilogue Epilogue, int Block, int MaxPairsPerThread, bool Dependent = false>
__launch_bounds__(Block) __global__
    void rmsnorm_q8_cta_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                               __nv_bfloat162* out, std::int32_t d, std::int64_t rows, float eps,
                               std::int8_t* codes, __half2* ds) {
    surogate_fork::decode_pdl::enter<Dependent>();
    static_assert(Block % sinfer::ops::kWarpSize == 0);
    static_assert(Epilogue == RmsEpilogue::Plain || Epilogue == RmsEpilogue::Offset);
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const int pairs             = d / 2;
    const std::int64_t row_base = row * static_cast<std::int64_t>(pairs);
    __nv_bfloat162 values[MaxPairsPerThread];
    float2 gains[MaxPairsPerThread], operands[MaxPairsPerThread];
    float sum = 0.0f;

#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair = static_cast<int>(threadIdx.x) + k * Block;
        values[k]   = __floats2bfloat162_rn(0.0f, 0.0f);
        gains[k]    = float2{0.0f, 0.0f};
        operands[k] = float2{0.0f, 0.0f};
        if (pair < pairs) {
            values[k]       = x[row_base + pair];
            gains[k]        = sinfer::ops::rmsnorm_gain2<Epilogue>(weight, pair);
            operands[k]     = float2{0.0f, 0.0f};
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
    }

    __shared__ float warp_sums[Block / sinfer::ops::kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = sinfer::ops::block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    std::int8_t* codes_row = codes + row * static_cast<std::int64_t>(d);
    __half2* ds_row        = ds + row * static_cast<std::int64_t>(d / ggml_q8::kGroup);
#pragma unroll
    for (int k = 0; k < MaxPairsPerThread; ++k) {
        const int pair   = static_cast<int>(threadIdx.x) + k * Block;
        const bool valid = pair < pairs;
        // A whole warp past the row skips the quantise together, so its shuffles stay convergent.
        if (__any_sync(0xffffffffu, valid)) {
            const float2 xf = __bfloat1622float2(values[k]);
            const float2 wf = gains[k];
            const float2 zf = operands[k];
            const __nv_bfloat162 y =
                __floats2bfloat162_rn(sinfer::ops::rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x),
                                      sinfer::ops::rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y));
            if (valid) { out[row_base + pair] = y; }
            q8_store_pair(y, valid, pair, codes_row, ds_row);
        }
    }
}

// rmsnorm_d2048_bf16x2_kernel<Plain> with the planes written beside `out`. `Dependent`: T89.
template <RmsEpilogue Epilogue, bool Dependent = false>
__launch_bounds__(512) __global__
    void rmsnorm_q8_d2048_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                 __nv_bfloat162* out, std::int64_t rows, float eps,
                                 std::int8_t* codes, __half2* ds) {
    surogate_fork::decode_pdl::enter<Dependent>();
    static_assert(Epilogue == RmsEpilogue::Plain);
    constexpr int kBlock       = 512;
    constexpr int kPairsPerRow = 1024;
    const std::int64_t row     = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }

    const std::int64_t row_base = row * kPairsPerRow;
    const int pair0             = static_cast<int>(threadIdx.x);
    const int pair1             = pair0 + kBlock;
    const __nv_bfloat162 value0 = x[row_base + pair0];
    const __nv_bfloat162 value1 = x[row_base + pair1];
    const float2 w0 = sinfer::ops::rmsnorm_gain2<Epilogue>(weight, pair0);
    const float2 w1 = sinfer::ops::rmsnorm_gain2<Epilogue>(weight, pair1);
    float2 z0{0.0f, 0.0f};
    float2 z1{0.0f, 0.0f};
    const float2 x0             = __bfloat1622float2(value0);
    const float2 x1             = __bfloat1622float2(value1);
    const float local_sum       = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y;

    __shared__ float warp_sums[kBlock / sinfer::ops::kWarpSize];
    __shared__ float inv_shared;
    const float sum = sinfer::ops::block_reduce_sum<kBlock>(local_sum, warp_sums);
    if (threadIdx.x == 0) { inv_shared = rsqrtf(sum * (1.0f / 2048.0f) + eps); }
    __syncthreads();
    const float inv = inv_shared;

    const __nv_bfloat162 y0 =
        __floats2bfloat162_rn(sinfer::ops::rmsnorm_epilogue<Epilogue>(x0.x, inv, w0.x, z0.x),
                              sinfer::ops::rmsnorm_epilogue<Epilogue>(x0.y, inv, w0.y, z0.y));
    const __nv_bfloat162 y1 =
        __floats2bfloat162_rn(sinfer::ops::rmsnorm_epilogue<Epilogue>(x1.x, inv, w1.x, z1.x),
                              sinfer::ops::rmsnorm_epilogue<Epilogue>(x1.y, inv, w1.y, z1.y));
    out[row_base + pair0] = y0;
    out[row_base + pair1] = y1;
    std::int8_t* codes_row = codes + row * 2048;
    __half2* ds_row        = ds + row * (2048 / ggml_q8::kGroup);
    q8_store_pair(y0, true, pair0, codes_row, ds_row);
    q8_store_pair(y1, true, pair1, codes_row, ds_row);
}

// The planes buffer of the bound engine context, per device. Grown only outside a graph capture;
// an outgrown buffer stays allocated for the graphs that captured it.
struct PlanesState {
    struct Buffer {
        void* data        = nullptr;
        std::size_t bytes = 0;
    };
    std::mutex mutex;
    std::unordered_map<int, Buffer> by_device;
    std::vector<void*> retired;
    std::size_t retired_bytes = 0; // kept allocated until the engine goes: planes_bytes() counts them
    ~PlanesState() {
        for (auto& [device, buffer] : by_device) {
            (void)device;
            if (buffer.data != nullptr) { (void)cudaFree(buffer.data); }
        }
        for (void* data : retired) { (void)cudaFree(data); }
    }
};

bool capturing(cudaStream_t stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
        (void)cudaGetLastError();
        return true; // unknown: do not allocate
    }
    return status != cudaStreamCaptureStatusNone;
}

// `bytes` is what this call needs, `reserve` what the buffer grows to when it must grow (at least `bytes`):
// growth is only possible outside a capture, so the first eager norm reserves for every captured width.
void* planes_buffer(std::size_t bytes, std::size_t reserve, cudaStream_t stream) {
    PlanesState& state = sinfer::ops::engine_slot<PlanesState>();
    int device         = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    const std::lock_guard<std::mutex> lock(state.mutex);
    PlanesState::Buffer& buffer = state.by_device[device];
    if (buffer.bytes >= bytes) { return buffer.data; }
    if (capturing(stream)) {
        // Host-only, no allocation or synchronisation: the capture goes on with the unfused norm.
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) {
            std::fprintf(stderr,
                         "ggml norm-q8 (T63): planes buffer (%zu B) short of %zu B under a graph capture; "
                         "that graph runs the unfused norm\n",
                         buffer.bytes, bytes);
        }
        return nullptr;
    }
    const std::size_t wanted = reserve > bytes ? reserve : bytes;
    const std::size_t grown  = (wanted + 65535) & ~std::size_t{65535};
    void* data              = nullptr;
    if (cudaMalloc(&data, grown) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (buffer.data != nullptr) {
        state.retired.push_back(buffer.data);
        state.retired_bytes += buffer.bytes;
    }
    buffer.data  = data;
    buffer.bytes = grown;
    return data;
}

thread_local LaunchCounts counts;

// T89: `kernel` (the Dependent = false instantiation) launched plainly, or `dependent` (the same
// kernel with Dependent = true) as a programmatic dependent when SUROGATE_FORK_SERVE_DECODE_PDL is on.
template <class... KernelArgs, class... CallArgs>
void launch_maybe_dependent(surogate_fork::decode_pdl::Kind kind, dim3 grid, dim3 block,
                            cudaStream_t stream, void (*kernel)(KernelArgs...),
                            void (*dependent)(KernelArgs...), CallArgs&&... args) {
    if (surogate_fork::decode_pdl::enabled()) {
        CUDA_CHECK(sinfer::pdl::launch_dependent({grid, block, 0, stream}, dependent,
                                                 std::forward<CallArgs>(args)...));
        surogate_fork::decode_pdl::count(kind);
    } else {
        kernel<<<grid, block, 0, stream>>>(std::forward<CallArgs>(args)...);
    }
}

bool aligned4(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & (alignof(__nv_bfloat162) - 1)) == 0;
}

} // namespace

// ----------------------------------------------------------------------------------------- T62

bool fused_projections_enabled() noexcept {
    static const bool on = switch_on("SUROGATE_FORK_GGML_FUSED_PROJECTIONS");
    return on;
}

static_assert(range_takes_row_kernel(GgmlType::Q4_K, 4096, 4096, 1) &&
              !range_takes_row_kernel(GgmlType::Q8_0, 4096, 4096, 1));
static_assert(ranges::kSuperblock == gg::QK_K);

bool dense_decode_ranges_launch(const ProjectionRange* projections, int count, std::int32_t k,
                                std::int32_t tokens, const void* planes, std::size_t planes_bytes,
                                cudaStream_t stream) {
    if (projections == nullptr || count < 2 || count > kMaxRanges || planes == nullptr ||
        (reinterpret_cast<std::uintptr_t>(planes) & 15u) != 0 ||
        planes_bytes < gg::q8_1_bytes(k, tokens)) {
        return false;
    }
    RangeSpec specs[kMaxRanges];
    for (int i = 0; i < count; ++i) {
        const ProjectionRange& p = projections[i];
        specs[i] = RangeSpec{range_codec(p.type), p.rows, p.blocks, p.out};
    }
    // T58 reads each weight once for all columns; it goes first when its switch routes these.
    if (ranges::columns_own(ggml_decode_columns_policy(), specs, count, tokens)) { return false; }
    RangeArgs args{};
    if (!ranges::build(specs, count, k, tokens, args)) { return false; }
    auto* codes = static_cast<const std::int8_t*>(planes);
    auto* ds    = reinterpret_cast<const __half2*>(codes + static_cast<std::size_t>(tokens) * k);
    const dim3 grid(static_cast<unsigned>(args.total), static_cast<unsigned>(tokens));
    // T82: one column in blocks of several rows when SUROGATE_FORK_GGML_DECODE_ROWS is on.
    const GgmlDecodeRowsPolicy& rows_policy = ggml_decode_rows_policy();
    const bool multi_row = ggml_decode_rows_takes(rows_policy, tokens, args.total);
    const auto launch = [&]<int Codecs>() {
        if (!multi_row) {
            launch_maybe_dependent(surogate_fork::decode_pdl::Kind::FusedRanges, grid, 32, stream,
                                   dense_decode_ranges_kernel<Codecs>, dense_decode_ranges_kernel<Codecs, true>,
                                   args, codes, ds, k, false);
            return;
        }
        // T82's blocks of several rows launch plainly: T89 has no dependent form of them.
        const auto rows_launch = [&]<int Rows>() {
            const auto blocks = static_cast<unsigned>(ggml_decode_rows::grid_blocks(args.total, Rows));
            dense_decode_ranges_rows_kernel<Codecs, Rows>
                <<<blocks, ggml_decode_rows::threads(Rows), 0, stream>>>(args, codes, ds, k, false);
        };
        switch (rows_policy.rows_per_block) {
        case 2: rows_launch.template operator()<2>(); break;
        case 4: rows_launch.template operator()<4>(); break;
        default: rows_launch.template operator()<8>(); break;
        }
    };
    switch (args.codecs) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    default: launch.template operator()<7>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
    ++counts.ranges;
    return true;
}

// ----------------------------------------------------------------------------------------- T63

bool norm_q8_enabled() noexcept {
    static const bool on = switch_on("SUROGATE_FORK_GGML_NORM_Q8");
    return on;
}

NormQ8Binding& thread_binding() noexcept {
    thread_local NormQ8Binding binding;
    return binding;
}

bool rmsnorm_q8(const sinfer::Tensor& x, const sinfer::Tensor& weight, float eps, bool unit_offset,
                sinfer::Tensor& out, cudaStream_t stream) {
    NormQ8Binding& binding = thread_binding();
    if (!binding.take_arm()) { return false; }
    using sinfer::DType;
    const std::int32_t d = x.ne[0];
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || weight.dtype != DType::BF16 ||
        x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous() || !out.is_contiguous() || !weight.is_contiguous() ||
        x.data == nullptr || out.data == nullptr || weight.data == nullptr || x.data == out.data ||
        weight.ne[0] != d || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1 ||
        !(eps > 0.0f) || !std::isfinite(eps)) {
        return false;
    }
    for (int i = 0; i < 4; ++i) {
        if (out.ne[i] != x.ne[i]) { return false; }
    }
    const std::int32_t tokens = x.ne[1];
    if (!aligned4(x.data) || !aligned4(weight.data) || !aligned4(out.data)) { return false; }
    // launch_rmsnorm's choice for an aligned Plain/Offset row (norm_q8_route, ggml_norm_q8.h): d128
    // and warp kernels below 257 (declined here), d2048 for a plain gain at 2048, the CTA kernel
    // where it has a block size, else the generic kernel (declined).
    const NormQ8Route route = norm_q8_route(d, tokens, unit_offset);
    if (route.kernel == NormQ8Kernel::None) { return false; }
    const bool plain_2048 = route.kernel == NormQ8Kernel::D2048;
    const int block       = route.block;
    const std::size_t bytes = gg::q8_1_bytes(d, tokens);
    void* planes            = planes_buffer(bytes, norm_q8_planes_reserve(d, tokens), stream);
    if (planes == nullptr) { return false; }
    auto* codes = static_cast<std::int8_t*>(planes);
    auto* ds    = reinterpret_cast<__half2*>(codes + static_cast<std::size_t>(tokens) * d);
    const auto* xp = static_cast<const __nv_bfloat162*>(x.data);
    const auto* wp = static_cast<const __nv_bfloat162*>(weight.data);
    auto* op       = static_cast<__nv_bfloat162*>(out.data);
    const auto grid = static_cast<unsigned>(tokens);
    constexpr auto kNorm = surogate_fork::decode_pdl::Kind::FusedNormQ8;
    const std::int64_t rows = tokens;
    if (plain_2048) {
        launch_maybe_dependent(kNorm, grid, 512, stream, rmsnorm_q8_d2048_kernel<RmsEpilogue::Plain>,
                               rmsnorm_q8_d2048_kernel<RmsEpilogue::Plain, true>, xp, wp, op, rows,
                               eps, codes, ds);
    } else {
        const auto launch = [&]<RmsEpilogue Epilogue>() {
            if (block == 128) {
                launch_maybe_dependent(kNorm, grid, 128, stream,
                                       rmsnorm_q8_cta_kernel<Epilogue, 128, rms_cta_max_pairs(128)>,
                                       rmsnorm_q8_cta_kernel<Epilogue, 128, rms_cta_max_pairs(128), true>,
                                       xp, wp, op, d, rows, eps, codes, ds);
            } else if (block == 256) {
                launch_maybe_dependent(kNorm, grid, 256, stream,
                                       rmsnorm_q8_cta_kernel<Epilogue, 256, rms_cta_max_pairs(256)>,
                                       rmsnorm_q8_cta_kernel<Epilogue, 256, rms_cta_max_pairs(256), true>,
                                       xp, wp, op, d, rows, eps, codes, ds);
            } else {
                launch_maybe_dependent(kNorm, grid, 512, stream,
                                       rmsnorm_q8_cta_kernel<Epilogue, 512, rms_cta_max_pairs(512)>,
                                       rmsnorm_q8_cta_kernel<Epilogue, 512, rms_cta_max_pairs(512), true>,
                                       xp, wp, op, d, rows, eps, codes, ds);
            }
        };
        if (unit_offset) {
            launch.template operator()<RmsEpilogue::Offset>();
        } else {
            launch.template operator()<RmsEpilogue::Plain>();
        }
    }
    CUDA_CHECK(cudaGetLastError());
    binding.bind(out.data, d, tokens, BoundPlanes{codes, ds, planes, bytes});
    ++counts.norms;
    return true;
}

LaunchCounts launch_counts() noexcept { return counts; }

std::size_t planes_bytes() noexcept {
    PlanesState& state = sinfer::ops::engine_slot<PlanesState>();
    const std::lock_guard<std::mutex> lock(state.mutex);
    std::size_t total = state.retired_bytes;
    for (const auto& [device, buffer] : state.by_device) {
        (void)device;
        total += buffer.bytes;
    }
    return total;
}

} // namespace surogate_fork::ggml_decode_fusion
