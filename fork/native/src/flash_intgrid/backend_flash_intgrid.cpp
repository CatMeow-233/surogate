// Fork-owned (ledger T115). Attention backend "flash_varlen_intgrid": FlashAttention-2 varlen with the
// integer-grid dQ backward (surogate_fork/flash_intgrid.h). Registered one priority step above upstream's
// flash_varlen; supports() refuses unless SUROGATE_FORK_FLASH_DQ_INTGRID selects it for a deterministic
// backward, so with the switch unset the registry picks exactly what it picked before. The forward is
// upstream's (attention_forward_flash_varlen) and is never selected here (forward calls leave
// deterministic_bwd false). Compiled into surogate-common (fork/native/cmake/fork_native.cmake) so the
// self-registration's static initializer is linked.
//
// Scratch per backward call (rs.temp_alloc, released by the executor at op end): one int32 dQ
// accumulator (the split path keeps S fp32 copies), dsoftmax, the row scales (as large as dsoftmax), the
// per-document K/V maxima and, for GQA, upstream's expanded dK/dV. The d_qkv zero fill is skipped only in
// an eager call (not captured) whose documents cover all B*T rows (every Q, K and V element is then
// written; train-native #31): the dense synthesis, or cu_seqlens with total B*T. Under capture it runs as
// upstream: a cap-and-pad capture with more documents than the cap drops the documents past it
// (graph_executor.cpp set_doc_masking, OverflowInCapture) while total_doc_tokens stays B*T, and the
// host mirror of cu_seqlens is then not this micro-step's slice.
#include <algorithm>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include "kernels/kernels.h"
#include "runtime/attention/attention_backend.h"
#include "runtime/attention/attention_kernels.h"
#include "runtime/dsl/dsl_run_state.h"
#include "surogate_fork/flash_intgrid_api.h"
#include "utilities/tensor.h"

namespace dsl {
namespace {

namespace intgrid = surogate_fork::flash_intgrid;

class FlashVarlenIntgridAttention final : public AttentionBackend {
public:
    const char* name() const override {
        return "flash_varlen_intgrid";
    }

    int priority() const override {
        return attention_priority::kFlashVarlen + 1;
    }

    bool gqa_backward_is_rank_divergent() const override {
        return true;  // same expanded dK/dV reduce as flash_varlen
    }

    bool supports(const AttentionParams& p) const override {
        const intgrid::Mode mode = intgrid::mode();
        if (mode == intgrid::Mode::Off || !p.deterministic_bwd) return false;
        // flash_varlen's own conditions (backend_flash_varlen.cpp).
        if (p.chunk_kv_len > 0 || !p.causal || p.dtype != ETensorDType::BF16) return false;
        if (p.run_state == nullptr || p.temps == nullptr) return false;
        if (!intgrid::head_dim_supported(p.Hs) || p.Hkv <= 0 || p.Hq % p.Hkv != 0) return false;
        if (p.run_state->DeviceProp.sharedMemPerBlockOptin >= static_cast<size_t>(intgrid::kMaxOptinSmem)) {
            return false;
        }
        return intgrid::takes(mode, flash_varlen_max_dq_splits(p.B, p.T, p.Hq, p.Hs), kFlashVarlenMaxDqSplits);
    }

    void forward(AttentionParams& p) override {
        synthesize_dense_cu_seqlens_if_needed(p);
        attention_forward_flash_varlen(p.out.get<nv_bfloat16>(),
                                       p.lse.get<float>(),
                                       p.qkv.get<nv_bfloat16>(),
                                       p.cu_seqlens,
                                       p.num_docs,
                                       p.max_doc_seqlen,
                                       p.total_doc_tokens,
                                       p.Hq,
                                       p.Hkv,
                                       p.Hs,
                                       p.stream,
                                       p.softmax_scale,
                                       std::max(p.window_size, 0));
    }

    void backward(AttentionParams& p) override {
        synthesize_dense_cu_seqlens_if_needed(p);
        if (p.num_docs <= 0 || p.max_doc_seqlen <= 0 || p.total_doc_tokens <= 0) {
            throw std::logic_error("flash_varlen_intgrid: varlen document ranges are unset");
        }
        DslRunState& rs = *p.run_state;
        std::vector<Tensor>& temps = *p.temps;
        const intgrid::Scratch s = intgrid::scratch(p.total_doc_tokens, p.num_docs, p.Hq, p.Hkv, p.Hs);
        Tensor dq_accum = rs.temp_alloc(ETensorDType::INT32, {s.dq_accum}, "flash_intgrid_dq_accum");
        Tensor dsoftmax = rs.temp_alloc(ETensorDType::FP32, {s.dsoftmax}, "flash_intgrid_dsoftmax");
        Tensor row_scale = rs.temp_alloc(ETensorDType::FP32, {s.row_scale}, "flash_intgrid_row_scale");
        Tensor kv_bound = rs.temp_alloc(ETensorDType::FP32, {s.kv_bound}, "flash_intgrid_kv_bound");
        temps.push_back(dq_accum);
        temps.push_back(dsoftmax);
        temps.push_back(row_scale);
        temps.push_back(kv_bound);
        // As upstream: dsoftmax is a work buffer the temp allocator reuses. dq_accum needs no memset: FA2's
        // dot_do_o kernel (Clear_dQaccum) zeroes every tile the main kernel adds to, and the conversion
        // reads only those tiles; the row scales of every row the main kernel reads are written by the
        // row-scale kernel; kv_bound is cleared by backward().
        fill_zero(dsoftmax, p.stream);

        nv_bfloat16* dk_exp_ptr = nullptr;
        nv_bfloat16* dv_exp_ptr = nullptr;
        if (p.Hq != p.Hkv) {
            const long exp_elems =
                static_cast<long>(p.total_doc_tokens) * static_cast<long>(p.Hq) * static_cast<long>(p.Hs);
            Tensor dk_expanded = rs.temp_alloc(ETensorDType::BF16, {exp_elems}, "flash_intgrid_dk_expanded");
            Tensor dv_expanded = rs.temp_alloc(ETensorDType::BF16, {exp_elems}, "flash_intgrid_dv_expanded");
            temps.push_back(dk_expanded);
            temps.push_back(dv_expanded);
            dk_exp_ptr = dk_expanded.get<nv_bfloat16>();
            dv_exp_ptr = dv_expanded.get<nv_bfloat16>();
            // Upstream's zero fill of the expanded buffers (rank-local stale data under EP), kept.
            fill_zero(dk_expanded, p.stream);
            fill_zero(dv_expanded, p.stream);
        }
        // Rows outside every document would keep stale values; only then is the fill needed.
        if (!documents_cover_all_rows(p)) {
            fill_zero(p.d_qkv, p.stream);
        }

        intgrid::BackwardArgs a;
        a.dqkv = p.d_qkv.get<nv_bfloat16>();
        a.lse = p.lse.get<float>();
        a.out = p.out.get<nv_bfloat16>();
        a.dout = p.d_out.get<nv_bfloat16>();
        a.qkv = p.qkv.get<nv_bfloat16>();
        a.cu_seqlens = p.cu_seqlens;
        a.dq_accum = dq_accum.get<std::int32_t>();
        a.dsoftmax = dsoftmax.get<float>();
        a.row_scale = row_scale.get<float>();
        a.kv_bound = kv_bound.get<float>();
        a.dk_expanded = dk_exp_ptr;
        a.dv_expanded = dv_exp_ptr;
        a.num_docs = p.num_docs;
        a.max_seqlen = p.max_doc_seqlen;
        a.total_q = p.total_doc_tokens;
        a.Hq = p.Hq;
        a.Hkv = p.Hkv;
        a.Hs = p.Hs;
        a.softmax_scale = p.softmax_scale;
        a.window_size = std::max(p.window_size, 0);
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "[fork T115] flash_varlen_intgrid: integer-grid dQ backward (first call: %d documents, max_seqlen %d, "
                         "Hq %d, Hkv %d, Hs %d)\n",
                         p.num_docs, p.max_doc_seqlen, p.Hq, p.Hkv, p.Hs);
        }
        intgrid::backward(a, p.stream);
    }

private:
    // Whether every one of the B*T rows belongs to a document of this call, decided on the host: only for
    // an eager call, from the dense synthesis (cu_seqlens_cpu unset, total B*T) or a host mirror whose
    // offsets run from 0 to B*T.
    static bool documents_cover_all_rows(const AttentionParams& p) {
        const long rows = static_cast<long>(p.B) * static_cast<long>(p.T);
        if (static_cast<long>(p.total_doc_tokens) != rows) return false;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(p.stream, &status) != cudaSuccess || status != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (p.cu_seqlens_cpu == nullptr) return p.num_docs == p.B && p.max_doc_seqlen == p.T;  // dense synthesis
        return p.num_docs > 0 && p.cu_seqlens_cpu[0] == 0 && static_cast<long>(p.cu_seqlens_cpu[p.num_docs]) == rows;
    }

    // backend_flash_varlen.cpp's synthesis: each row one document of length T.
    static void synthesize_dense_cu_seqlens_if_needed(AttentionParams& p) {
        if (p.cu_seqlens != nullptr) return;
        DslRunState& rs = *p.run_state;
        p.num_docs = p.B;
        p.max_doc_seqlen = p.T;
        p.total_doc_tokens = p.B * p.T;
        Tensor dense = rs.temp_alloc(ETensorDType::INT32, {static_cast<long>(p.num_docs + 1)}, "generated_cu_seqlens");
        p.temps->push_back(dense);
        fill_dense_cu_seqlens(dense.get<int32_t>(), p.num_docs, p.max_doc_seqlen, p.stream);
        p.cu_seqlens = dense.get<int32_t>();
    }
};

struct FlashVarlenIntgridAutoRegister {
    FlashVarlenIntgridAutoRegister() {
        AttentionBackendRegistry::instance().add(std::make_unique<FlashVarlenIntgridAttention>());
    }
};
const FlashVarlenIntgridAutoRegister _flash_varlen_intgrid_auto_register;

}  // namespace
}  // namespace dsl
