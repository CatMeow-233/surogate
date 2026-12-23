// Fork-owned (ledger T115). surogate_fork::flash_intgrid::backward: FA2 backward parameters for the
// packed interleaved QKV buffer, set as upstream's attention_backward_flash_varlen sets them
// (csrc/src/runtime/attention/flash_attn_varlen.cpp, set_common_params and the backward fields), with
// deterministic = false (the full grid, no split copies) and the fork's scratch pointers.
#include "flash_intgrid_bwd.cuh"

#include <cmath>
#include <cstring>
#include <stdexcept>

// csrc/src/runtime/attention/flash_attn_scatter.cu (upstream): GQA reduce of the expanded dK/dV into
// the Hkv K/V slots of dqkv, the same call upstream's backward makes.
void reduce_scatter_dkv(nv_bfloat16* dqkv,
                        const nv_bfloat16* dk_expanded,
                        const nv_bfloat16* dv_expanded,
                        int total_q,
                        int Hq,
                        int Hkv,
                        int HS,
                        cudaStream_t stream);

namespace surogate_fork::flash_intgrid {

namespace {

using Params = FLASH_NAMESPACE::Fork_intgrid_bwd_params;

void set_params(Params& params, const BackwardArgs& a) {
    std::memset(&params, 0, sizeof(params));
    const int Hq = a.Hq, Hkv = a.Hkv, HS = a.Hs;
    const int H = Hq + 2 * Hkv;
    nv_bfloat16* qkv = const_cast<nv_bfloat16*>(a.qkv);
    params.q_ptr = qkv;
    params.k_ptr = qkv + Hq * HS;
    params.v_ptr = qkv + (Hq + Hkv) * HS;
    params.o_ptr = const_cast<nv_bfloat16*>(a.out);
    params.q_row_stride = params.k_row_stride = params.v_row_stride = static_cast<int64_t>(H) * HS;
    params.q_head_stride = params.k_head_stride = params.v_head_stride = HS;
    params.o_row_stride = static_cast<int64_t>(Hq) * HS;
    params.o_head_stride = HS;
    params.h = Hq;
    params.h_k = Hkv;
    params.h_h_k_ratio = Hq / Hkv;
    params.b = a.num_docs;
    params.seqlen_q = a.max_seqlen;
    params.seqlen_k = a.max_seqlen;
    params.d = HS;
    params.d_rounded = static_cast<int>(rounded_head_dim(HS));
    params.seqlen_q_rounded = ((a.max_seqlen + 127) / 128) * 128;
    params.seqlen_k_rounded = ((a.max_seqlen + 127) / 128) * 128;
    params.total_q = a.total_q;
    params.scale_softmax = a.softmax_scale != 0.0f ? a.softmax_scale : 1.0f / std::sqrt(static_cast<float>(HS));
    params.scale_softmax_log2 = params.scale_softmax * static_cast<float>(M_LOG2E);
    params.cu_seqlens_q = const_cast<int*>(reinterpret_cast<const int*>(a.cu_seqlens));
    params.cu_seqlens_k = const_cast<int*>(reinterpret_cast<const int*>(a.cu_seqlens));
    params.is_seqlens_k_cumulative = true;
    params.softmax_lse_ptr = const_cast<float*>(a.lse);
    params.is_bf16 = true;
    const bool use_window = a.window_size > 0;
    params.is_causal = !use_window;
    params.p_dropout = 1.0f;
    params.rp_dropout = 1.0f;
    params.scale_softmax_rp_dropout = params.scale_softmax;
    params.p_dropout_in_uint8_t = 255;
    params.window_size_left = use_window ? (a.window_size - 1) : -1;
    params.window_size_right = 0;
    params.softcap = 0.0f;
    params.unpadded_lse = true;

    params.do_ptr = const_cast<nv_bfloat16*>(a.dout);
    params.do_row_stride = static_cast<int64_t>(Hq) * HS;
    params.do_head_stride = HS;
    params.dq_ptr = a.dqkv;
    params.dq_row_stride = static_cast<int64_t>(H) * HS;
    params.dq_head_stride = HS;
    if (Hq != Hkv) {
        params.dk_ptr = a.dk_expanded;
        params.dv_ptr = a.dv_expanded;
        params.dk_row_stride = params.dv_row_stride = static_cast<int64_t>(Hq) * HS;
    } else {
        params.dk_ptr = a.dqkv + Hq * HS;
        params.dv_ptr = a.dqkv + (Hq + Hkv) * HS;
        params.dk_row_stride = params.dv_row_stride = static_cast<int64_t>(H) * HS;
    }
    params.dk_head_stride = params.dv_head_stride = HS;
    params.dq_accum_ptr = a.dq_accum;
    params.dsoftmax_sum = a.dsoftmax;
    params.deterministic = false;
    params.dq_accum_split_stride = 0;
    params.num_splits = 0;
    params.fork_row_scale = a.row_scale;
    params.fork_kv_bound = a.kv_bound;
}

}  // namespace

void backward(const BackwardArgs& a, cudaStream_t stream) {
    if (!head_dim_supported(a.Hs)) throw std::runtime_error("flash_intgrid: unsupported head size");
    if (a.Hkv <= 0 || a.Hq % a.Hkv != 0) throw std::runtime_error("flash_intgrid: Hq must be a multiple of Hkv");
    Params params;
    set_params(params, a);
    const bool causal = a.window_size <= 0;
    using FLASH_NAMESPACE::fork_intgrid_run_hdim;
    if (a.Hs <= 64) {
        causal ? fork_intgrid_run_hdim<64, true>(params, stream) : fork_intgrid_run_hdim<64, false>(params, stream);
    } else if (a.Hs <= 96) {
        causal ? fork_intgrid_run_hdim<96, true>(params, stream) : fork_intgrid_run_hdim<96, false>(params, stream);
    } else if (a.Hs <= 128) {
        causal ? fork_intgrid_run_hdim<128, true>(params, stream) : fork_intgrid_run_hdim<128, false>(params, stream);
    } else {
        causal ? fork_intgrid_run_hdim<256, true>(params, stream) : fork_intgrid_run_hdim<256, false>(params, stream);
    }
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("flash_intgrid: backward launch failed");
    if (a.Hq != a.Hkv) {
        reduce_scatter_dkv(a.dqkv, a.dk_expanded, a.dv_expanded, a.total_q, a.Hq, a.Hkv, a.Hs, stream);
    }
}

}  // namespace surogate_fork::flash_intgrid
