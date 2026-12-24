// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T102: the executor side of the varlen gated delta rule (surogate_fork/gdn_varlen.h). The two
// CompiledExecutor members below are declared in compiled_ops.h and called at the top of upstream's packed-document
// branches in gated_delta_rule.cpp; they bind the plan's buffers to the op's tensors and to temporaries from the
// run state's stack (the stack's allocation order is the same at capture and replay), then issue the plan's steps
// on the main stream. No host synchronization and no allocation outside the stack, so the op can be captured.

#include "runtime/executor/compiled_ops.h"

#include <array>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <cublas_v2.h>

#include "runtime/dsl/dsl_run_state.h"
#include "runtime/jit/jit_kernel.h"
#include "surogate_fork/gdn_keep.h"  // T133
#include "surogate_fork/gdn_varlen.h"
#include "utilities/stack.h"
#include "utilities/utils.h"

namespace surogate_fork::gdn_varlen {

/// The gdr_vl_* kernels (manifests produced by surogate/_fork/gdn_varlen_kernels.py when the switch is on).
class Kernels {
public:
    explicit Kernels(const std::unordered_map<std::string, std::string>& manifests) {
        for (const auto& name : kernel_names()) {
            auto it = manifests.find(name);
            if (it != manifests.end()) mKernels.emplace(name, JitKernel::load_manifest(it->second));
        }
    }
    [[nodiscard]] bool ready() const {
        return mKernels.size() == kernel_names().size();
    }
    [[nodiscard]] int tile(const char* kernel, const char* key) const {
        const int v = mKernels.at(kernel).meta().const_int(key, -1);
        if (v <= 0) throw std::runtime_error(std::string("gdn_varlen: manifest ") + kernel + " has no constant " + key);
        return v;
    }

    /// Issues the steps. bufs[b] is the device address of buffer b (element offsets are applied here).
    void run(const std::vector<Step>& plan,
             const Geometry& g,
             const std::array<void*, static_cast<int>(Buf::Count)>& bufs,
             cudaStream_t stream,
             cublasHandle_t cublas) const {
        auto addr = [&](Buf b, long offset) -> void* {
            void* base = bufs[static_cast<int>(b)];
            if (!base) throw std::runtime_error(std::string("gdn_varlen: buffer ") + buf_name(b) + " not bound");
            return static_cast<std::byte*>(base) + static_cast<std::size_t>(offset) * buffer_spec(b, g).bytes;
        };
        for (const Step& s : plan) {
            switch (s.kind) {
                case Step::Kind::Launch: {
                    std::vector<void*> ptrs(s.args.size());
                    std::vector<std::int32_t> ints(s.args.size());
                    std::vector<float> floats(s.args.size());
                    std::vector<void*> params(s.args.size());
                    for (std::size_t i = 0; i < s.args.size(); ++i) {
                        const Arg& a = s.args[i];
                        if (a.kind == Arg::Kind::Ptr) {
                            ptrs[i] = addr(a.buf, a.offset);
                            params[i] = &ptrs[i];
                        } else if (a.kind == Arg::Kind::I32) {
                            ints[i] = a.i;
                            params[i] = &ints[i];
                        } else {
                            floats[i] = a.f;
                            params[i] = &floats[i];
                        }
                    }
                    mKernels.at(s.kernel).launch_triton(dim3(s.grid[0], s.grid[1], s.grid[2]),
                                                        params.data(),
                                                        static_cast<int>(params.size()),
                                                        stream);
                    break;
                }
                case Step::Kind::Memset:
                    CUDA_CHECK(cudaMemsetAsync(addr(s.dst, 0),
                                               0,
                                               static_cast<std::size_t>(s.count) * buffer_spec(s.dst, g).bytes,
                                               stream));
                    break;
                case Step::Kind::Copy:
                    CUDA_CHECK(cudaMemcpyAsync(addr(s.dst, s.dst_off),
                                               addr(s.src, s.src_off),
                                               static_cast<std::size_t>(s.count) * buffer_spec(s.dst, g).bytes,
                                               cudaMemcpyDeviceToDevice,
                                               stream));
                    break;
                case Step::Kind::Axpy: {
                    // Upstream's per-document reduction uses the same cuBLAS call (alpha 1): x + y, one rounding.
                    const float alpha = 1.0f;
                    cublasSetStream(cublas, stream);
                    cublasSaxpy(cublas,
                                static_cast<int>(s.count),
                                &alpha,
                                static_cast<const float*>(addr(s.src, s.src_off)),
                                1,
                                static_cast<float*>(addr(s.dst, s.dst_off)),
                                1);
                    break;
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
    }

private:
    std::unordered_map<std::string, JitKernel> mKernels;
};

std::shared_ptr<Kernels> load_kernels(const std::unordered_map<std::string, std::string>& manifests) {
    auto k = std::make_shared<Kernels>(manifests);
    return k->ready() ? k : nullptr;
}

}  // namespace surogate_fork::gdn_varlen

namespace dsl {
namespace gv = surogate_fork::gdn_varlen;

namespace {

const char* capture_label(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone
               ? "first call inside a CUDA graph capture"
               : "first call eager";
}

void require(const Tensor& t, ETensorDType dtype, long elems, const char* what) {
    if (!t.Data || t.DType != dtype || static_cast<long>(t.nelem()) != elems)
        throw std::runtime_error(std::string("SUROGATE_GDN_VARLEN=1: ") + what + " must be a contiguous " +
                                 (dtype == ETensorDType::BF16 ? "BF16" : "FP32") + " tensor of " +
                                 std::to_string(elems) + " elements (the varlen kernels' signature)");
}

}  // namespace

static_assert(gv::kStackAlignBytes == static_cast<long>(kStackAlign), "gdn_varlen.h sizes stack temporaries");

bool CompiledExecutor::fork_gdn_varlen_plan(
    bool extra_state, bool backward, long B, long T, long H, long K, long V, gv::Geometry& geo) const {
    if (!gv::enabled() || mCuSeqlensGpu == nullptr || mNumDocs <= 0) return false;
    // Sequence chunks, an initial state or a final-state gradient keep upstream's whole-row pipeline (and its
    // warning), as they do without the switch.
    if (sequence_chunk_active() || extra_state) return false;
    if (!mForkGdnVarlen)
        throw std::runtime_error(
            "SUROGATE_GDN_VARLEN=1 but the gdr_vl_* kernel manifests are missing: compile_jit_kernels() must run with "
            "the switch set (surogate/_fork/gdn_varlen_kernels.py)");
    const auto& k = *mForkGdnVarlen;
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const bool capturing =
        cudaStreamIsCapturing(mRunState.MainStream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
    const gv::Decision d = gv::decide(B,
                                      T,
                                      H,
                                      K,
                                      V,
                                      mNumDocs,
                                      k.tile("gdr_vl_fwd_h", "BV"),
                                      k.tile("gdr_vl_fwd_o", "BV"),
                                      k.tile("gdr_vl_bwd_dhu", "BV"),
                                      k.tile("gdr_vl_bwd_dqkwg", "BK"),
                                      backward,
                                      static_cast<long>(mRunState.Stack.unused_capacity()),
                                      capturing,
                                      geo);
    if (d.route == gv::Route::Varlen) return true;
    if (d.route == gv::Route::Refuse)
        throw std::runtime_error("SUROGATE_GDN_VARLEN=1 inside a CUDA graph capture: " + d.reason +
                                 " (lower SUROGATE_OUTER_CAPTURE_MAX_DOCS, or keep more stack after the full-step "
                                 "warmup's shrink: raise SUROGATE_FULLSTEP_STACK_SHRINK_SAFETY_MB or set "
                                 "SUROGATE_DISABLE_STACK_SHRINK=1; SUROGATE_MIN_STACK_MB only sizes the stack before "
                                 "that shrink)");
    // Eager: upstream's per-document loops run this call; same bits, one launch per document and stage.
    static std::once_flag warned;
    std::call_once(warned, [&] {
        std::fprintf(stderr,
                     "[gdn varlen] %s; this call and others like it run upstream's per-document loops\n",
                     d.reason.c_str());
    });
    return false;
}

bool CompiledExecutor::fork_gdn_varlen_forward(const Tensor& qk,
                                               void* q,
                                               void* k,
                                               const Tensor& v,
                                               const Tensor& g,
                                               const Tensor& beta,
                                               const Tensor& out,
                                               const Tensor& final_state,
                                               bool initial_state,
                                               float scale) {
    const long B = v.Sizes[0], T = v.Sizes[1], H = v.Sizes[2], V = v.Sizes[3], K = qk.Sizes[3];
    gv::Geometry geo;
    if (!fork_gdn_varlen_plan(initial_state, false, B, T, H, K, V, geo)) return false;
    static std::once_flag announced;  // the card's b_expect reads this line
    std::call_once(announced, [&] {
        std::fprintf(stderr,
                     "[gdn varlen] SUROGATE_GDN_VARLEN=1: packed documents run one launch per stage (%d document "
                     "slots, %d chunk slots, %s)\n",
                     geo.N,
                     geo.NT_cap,
                     capture_label(mRunState.MainStream));
    });
    std::array<void*, static_cast<int>(gv::Buf::Count)> bufs{};
    auto bind = [&](gv::Buf b, void* p) {
        bufs[static_cast<int>(b)] = p;
    };
    require(qk, ETensorDType::BF16, gv::buffer_spec(gv::Buf::Q, geo).elems, "q and k");
    require(v, ETensorDType::BF16, gv::buffer_spec(gv::Buf::V, geo).elems, "v");
    require(g, ETensorDType::FP32, gv::buffer_spec(gv::Buf::GIn, geo).elems, "g");
    require(beta, ETensorDType::BF16, gv::buffer_spec(gv::Buf::Beta, geo).elems, "beta");
    require(out, ETensorDType::BF16, gv::buffer_spec(gv::Buf::O, geo).elems, "the output");
    require(final_state, ETensorDType::FP32, gv::buffer_spec(gv::Buf::Ht, geo).elems, "the final state");
    bind(gv::Buf::Q, q), bind(gv::Buf::K, k), bind(gv::Buf::V, v.Data), bind(gv::Buf::GIn, g.Data);
    bind(gv::Buf::Beta, beta.Data), bind(gv::Buf::O, out.Data), bind(gv::Buf::Ht, final_state.Data);
    bind(gv::Buf::Cu, const_cast<std::int32_t*>(mCuSeqlensGpu));
    for (gv::Buf b : gv::temporaries(false)) {
        const auto spec = gv::buffer_spec(b, geo);
        const ETensorDType dt = (b == gv::Buf::Offsets || b == gv::Buf::Indices || b == gv::Buf::Status)
                                    ? ETensorDType::INT32
                                    : (spec.bytes == 2 ? ETensorDType::BF16 : ETensorDType::FP32);
        Tensor t = mRunState.temp_alloc(dt, {spec.elems}, gv::buf_name(b));
        mTemps.push_back(t);
        bind(b, t.Data);
    }
    // Ledger T133: a training forward writes H and VNew straight into the layer's kept slot (the stack temporaries
    // stay allocated, so the stack layout is the one without the switch) and copies o and Ht there after the plan.
    std::byte* kept = fork_gdn_keep_record_slot(geo);
    if (kept) {
        const auto l = surogate_fork::gdn_keep::layout(geo, mRecomputeEnabled);
        bind(gv::Buf::H, kept + l.h_off()), bind(gv::Buf::VNew, kept + l.vnew_off());
    }
    mForkGdnVarlen->run(gv::plan_forward(geo, scale), geo, bufs, mRunState.MainStream, mRunState.cublas_handle());
    fork_gdn_keep_record_done(kept, out, final_state, geo);
    return true;
}

bool CompiledExecutor::fork_gdn_varlen_backward(const Tensor& d_out,
                                                bool extra_state,
                                                const Tensor& qk,
                                                void* q,
                                                void* k,
                                                const Tensor& v,
                                                const Tensor& g,
                                                const Tensor& beta,
                                                void* dq,
                                                void* dk,
                                                const Tensor& dv,
                                                const Tensor& dg,
                                                const Tensor& db,
                                                float scale) {
    const long B = v.Sizes[0], T = v.Sizes[1], H = v.Sizes[2], V = v.Sizes[3], K = qk.Sizes[3];
    gv::Geometry geo;
    if (!fork_gdn_varlen_plan(extra_state, true, B, T, H, K, V, geo)) return false;
    std::array<void*, static_cast<int>(gv::Buf::Count)> bufs{};
    auto bind = [&](gv::Buf b, void* p) {
        bufs[static_cast<int>(b)] = p;
    };
    require(d_out, ETensorDType::BF16, gv::buffer_spec(gv::Buf::DO, geo).elems, "d_out");
    require(qk, ETensorDType::BF16, gv::buffer_spec(gv::Buf::Q, geo).elems, "q and k");
    require(v, ETensorDType::BF16, gv::buffer_spec(gv::Buf::V, geo).elems, "v");
    require(g, ETensorDType::FP32, gv::buffer_spec(gv::Buf::GIn, geo).elems, "g");
    require(beta, ETensorDType::BF16, gv::buffer_spec(gv::Buf::Beta, geo).elems, "beta");
    require(dv, ETensorDType::BF16, gv::buffer_spec(gv::Buf::DV, geo).elems, "d_v");
    require(dg, ETensorDType::FP32, gv::buffer_spec(gv::Buf::DG, geo).elems, "d_g");
    require(db, ETensorDType::BF16, gv::buffer_spec(gv::Buf::DB, geo).elems, "d_beta");
    bind(gv::Buf::Q, q), bind(gv::Buf::K, k), bind(gv::Buf::V, v.Data), bind(gv::Buf::GIn, g.Data);
    bind(gv::Buf::Beta, beta.Data), bind(gv::Buf::DO, d_out.Data), bind(gv::Buf::DQ, dq), bind(gv::Buf::DK, dk);
    bind(gv::Buf::DV, dv.Data), bind(gv::Buf::DG, dg.Data), bind(gv::Buf::DB, db.Data);
    bind(gv::Buf::Cu, const_cast<std::int32_t*>(mCuSeqlensGpu));
    for (gv::Buf b : gv::temporaries(true)) {
        const auto spec = gv::buffer_spec(b, geo);
        const ETensorDType dt = (b == gv::Buf::Offsets || b == gv::Buf::Indices || b == gv::Buf::Status)
                                    ? ETensorDType::INT32
                                    : (spec.bytes == 2 ? ETensorDType::BF16 : ETensorDType::FP32);
        Tensor t = mRunState.temp_alloc(dt, {spec.elems}, gv::buf_name(b));
        mTemps.push_back(t);
        bind(b, t.Data);
    }
    // Ledger T133: with the training forward's H and VNew kept for this layer, the backward reads them and does not
    // launch the recomputed gdr_vl_fwd_h.
    const std::byte* kept = fork_gdn_keep_backward_slot(geo);
    if (kept) {
        const auto l = surogate_fork::gdn_keep::layout(geo, mRecomputeEnabled);
        bind(gv::Buf::H, const_cast<std::byte*>(kept + l.h_off()));
        bind(gv::Buf::VNew, const_cast<std::byte*>(kept + l.vnew_off()));
    }
    mForkGdnVarlen->run(gv::plan_backward(geo, scale, kept != nullptr), geo, bufs, mRunState.MainStream,
                        mRunState.cublas_handle());
    return true;
}

}  // namespace dsl
