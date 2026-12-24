// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Fork ledger T133: the CompiledExecutor side of keeping the gated delta rule's o, H and VNew from the training
// forward (surogate_fork/gdn_keep.h). gated_delta_rule.cpp calls fork_gdn_keep_restore at the top of the forward
// dispatch (before the L2 norm; true = the replay restored o and Ht, the op returns) and fork_gdn_keep_backward_layer
// before T102's backward call; T102's executor (gdn_varlen.cpp) asks fork_gdn_keep_record_slot /
// fork_gdn_keep_record_done around its forward plan and fork_gdn_keep_backward_slot before its backward plan. The
// route and the layout are the header's pure functions, the slot bookkeeping is T117's Book; this file gathers the
// executor's inputs and moves the bytes.

#include "runtime/executor/compiled_ops.h"

#include <cstdio>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "runtime/dsl/dsl_run_state.h"
#include "runtime/executor/execution_request.h"
#include "runtime/training/runtime_options.h"
#include "surogate_fork/gdn_keep.h"
#include "surogate_fork/gdn_varlen.h"
#include "surogate_fork/keep_attention.h"
#include "utilities/utils.h"

namespace surogate_fork::gdn_keep {

/// The device memory behind one executor's slots; frees every block, current and retired, with it.
class Store {
public:
    Keeper keeper;
    std::size_t bytes = 0;

    ~Store() {
        for (const keep_attention::Slot& s : keeper.book.slots()) {
            if (s.att) cudaFree(s.att);
        }
        for (void* p : keeper.book.retired()) cudaFree(p);
    }
};

}  // namespace surogate_fork::gdn_keep

namespace dsl {
namespace gk = surogate_fork::gdn_keep;
namespace gv = surogate_fork::gdn_varlen;
namespace ka = surogate_fork::keep_attention;

namespace {

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

void note_poisoned(const gk::Store& store, int poisoned_before, int layer_idx) {
    static bool said = false;
    if (said || store.keeper.book.poisoned_layers() == poisoned_before) return;
    said = true;
    std::fprintf(stderr,
                 "[fork T133] keep GDN: layer %d ran inside a CUDA graph capture without a record (no slot yet, or a "
                 "forward no backward follows); such layers recompute o, H and VNew for the rest of the run (logged "
                 "once)\n",
                 layer_idx);
}

}  // namespace

bool CompiledExecutor::fork_gdn_keep_restore(int layer_idx,
                                             bool initial_state,
                                             const Tensor& out,
                                             const Tensor& final_state) {
    mForkGdnKeepRecordLayer = -1;
    if (!gk::enabled() || layer_idx < 0) return false;
    if (mLoRAConfig == nullptr) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "[fork T133] keep GDN: off in this run: no LoRA (a full fine-tune allocates its optimizer "
                         "state after the first forward, into the memory the slots would take)\n");
        }
        return false;
    }
    const bool decoding = mExecutionRequest != nullptr && mExecutionRequest->decoding();
    gk::RouteInputs in;
    in.on = true;
    in.lora = true;
    in.varlen = gv::enabled() && mCuSeqlensGpu != nullptr && mNumDocs > 0 && !sequence_chunk_active() &&
                !initial_state && !mOptions.MoeRolloutParity && !decoding;
    in.recompute = mRecomputeEnabled;
    in.in_replay = mInReplay;
    in.training_forward =
        mExecutionRequest != nullptr &&
        ka::is_training_forward(mExecutionRequest->mode == ExecutionMode::Forward,
                                mExecutionRequest->disable_forward_saves,
                                mExecutionRequest->reduce_loss_on_completion, true, mLoRARunState != nullptr);
    const bool eval = mExecutionRequest != nullptr &&
                      ka::is_eval_forward(mExecutionRequest->mode == ExecutionMode::Forward,
                                          mExecutionRequest->reduce_loss_on_completion);
    const bool cap = capturing(mRunState.MainStream);
    if (!mForkGdnKeep) mForkGdnKeep = std::make_shared<gk::Store>();
    gk::Store& store = *mForkGdnKeep;
    const int poisoned_before = store.keeper.book.poisoned_layers();
    const gk::Route r = store.keeper.forward_begin(layer_idx, in, eval, cap);
    note_poisoned(store, poisoned_before, layer_idx);
    if (r == gk::Route::Record) {
        mForkGdnKeepRecordLayer = layer_idx;  // T102's forward plan records (fork_gdn_keep_record_slot)
        return false;
    }
    if (r != gk::Route::Restore || out.Rank != 4 || final_state.Rank != 4 || !out.Data || !final_state.Data)
        return false;
    gv::Geometry g;
    const long B = out.Sizes[0], T = out.Sizes[1], H = out.Sizes[2], V = out.Sizes[3], K = final_state.Sizes[2];
    if (!gv::try_geometry(B, T, H, K, V, mNumDocs, 1, 1, 1, 32, g).empty()) return false;
    const gk::Layout l = gk::layout(g, true);
    if (out.bytes() != l.o || final_state.bytes() != l.ht) return false;
    const ka::Slot* s = store.keeper.lookup(layer_idx, l.total(), gk::key_of(g, true), cap);
    if (s == nullptr) return false;
    const auto* base = static_cast<const std::byte*>(s->att);
    CUDA_CHECK(cudaMemcpyAsync(out.Data, base + l.o_off(), l.o, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    CUDA_CHECK(
        cudaMemcpyAsync(final_state.Data, base + l.ht_off(), l.ht, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    return true;
}

std::byte* CompiledExecutor::fork_gdn_keep_record_slot(const gv::Geometry& geo) {
    const int layer_idx = mForkGdnKeepRecordLayer;
    if (layer_idx < 0 || !mForkGdnKeep) return nullptr;
    gk::Store& store = *mForkGdnKeep;
    const int poisoned_before = store.keeper.book.poisoned_layers();
    const gk::Layout l = gk::layout(geo, mRecomputeEnabled);
    const auto& slots = store.keeper.book.slots();
    const std::size_t had = static_cast<std::size_t>(layer_idx) < slots.size() && slots[layer_idx].att
                                ? slots[layer_idx].att_cap
                                : 0;  // a regrowth: the layer already holds a (too small) block
    bool released = false;
    // The too-small block no capture used: cudaFree waits for the work in flight that reads it (the previous
    // micro-step's backward), so the new block can take its place under the margin.
    auto release = [&](void* old) {
        CUDA_CHECK(cudaFree(old));
        store.bytes -= had;
        released = true;
    };
    auto alloc = [&](std::size_t want) -> void* {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return nullptr;
        if (!gk::fits(free_b, total_b, want, gk::switches().margin_mib)) {
            std::fprintf(stderr,
                         "[fork T133] keep GDN: layer %d not kept (%zu MiB would leave %zu MiB free, below the "
                         "margin); it recomputes o, H and VNew\n",
                         layer_idx, want >> 20, (free_b > want ? free_b - want : 0) >> 20);
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, want) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        store.bytes += want;
        if (released) {  // not the "kept" line: that one is printed once per layer (the card counts it)
            std::fprintf(stderr,
                         "[fork T133] keep GDN: layer %d slot grown for %d documents, %zu MiB (was %zu MiB, freed; "
                         "total %zu MiB, %d chunk slots)\n",
                         layer_idx, geo.N, want >> 20, had >> 20, store.bytes >> 20, gk::slot_chunk_cap(geo));
        } else {
            std::fprintf(stderr,
                         "[fork T133] keep GDN: layer %d kept, %zu MiB (o %zu, H %zu, VNew %zu MiB; total %zu MiB, %d "
                         "chunk slots)\n",
                         layer_idx, want >> 20, l.o >> 20, l.h >> 20, l.vnew >> 20, store.bytes >> 20,
                         gk::slot_chunk_cap(geo));
        }
        return p;
    };
    ka::Slot* s =
        store.keeper.record_slot(layer_idx, l.total(), capturing(mRunState.MainStream), alloc, release);
    note_poisoned(store, poisoned_before, layer_idx);
    if (s == nullptr) mForkGdnKeepRecordLayer = -1;
    return s ? static_cast<std::byte*>(s->att) : nullptr;
}

void CompiledExecutor::fork_gdn_keep_record_done(std::byte* slot,
                                                 const Tensor& out,
                                                 const Tensor& final_state,
                                                 const gv::Geometry& geo) {
    const int layer_idx = mForkGdnKeepRecordLayer;
    mForkGdnKeepRecordLayer = -1;
    if (slot == nullptr || layer_idx < 0 || !mForkGdnKeep) return;
    const gk::Layout l = gk::layout(geo, mRecomputeEnabled);
    if (l.o)
        CUDA_CHECK(cudaMemcpyAsync(slot + l.o_off(), out.Data, l.o, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    CUDA_CHECK(
        cudaMemcpyAsync(slot + l.ht_off(), final_state.Data, l.ht, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    mForkGdnKeep->keeper.record_done(layer_idx, l.total(), gk::key_of(geo, mRecomputeEnabled));
}

const std::byte* CompiledExecutor::fork_gdn_keep_backward_slot(const gv::Geometry& geo) {
    const int layer_idx = mForkGdnKeepBackLayer;
    mForkGdnKeepBackLayer = -1;
    if (!gk::enabled() || layer_idx < 0 || !mForkGdnKeep || mInReplay || mLoRAConfig == nullptr) return nullptr;
    const gk::Layout l = gk::layout(geo, mRecomputeEnabled);
    const ka::Slot* s = mForkGdnKeep->keeper.lookup(layer_idx, l.total(), gk::key_of(geo, mRecomputeEnabled),
                                                    capturing(mRunState.MainStream));
    return s ? static_cast<const std::byte*>(s->att) : nullptr;
}

}  // namespace dsl
