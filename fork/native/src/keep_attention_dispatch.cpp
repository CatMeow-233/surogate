// Fork ledger T117: the CompiledExecutor side of keeping the attention output and LSE for the replay
// (surogate_fork/keep_attention.h). flash_attention.cpp's dispatch_flash_attention calls the two members
// declared in compiled_ops.h around the backend's forward: fork_keep_attention_restore in place of it,
// fork_keep_attention_record after it. The route and the slot bookkeeping are the header's pure functions
// (run by the host check); this file gathers the executor's inputs and moves the bytes.

#include "runtime/executor/compiled_ops.h"

#include <cstdio>
#include <memory>

#include <cuda_runtime.h>

#include "runtime/dsl/dsl_run_state.h"
#include "runtime/executor/execution_request.h"
#include "runtime/training/runtime_options.h"
#include "surogate_fork/keep_attention.h"
#include "utilities/utils.h"

namespace surogate_fork::keep_attention {

/// The device memory behind a Book. Frees every slot, current and retired, with the executor.
class Store {
public:
    Book book;
    std::size_t bytes = 0;
    int kept_layers = 0;

    ~Store() {
        kept_bytes_total() -= bytes;
        for (const Slot& s : book.slots()) {
            if (s.att) cudaFree(s.att);
        }
        for (void* p : book.retired()) cudaFree(p);
    }
};

}  // namespace surogate_fork::keep_attention

namespace dsl {
namespace ka = surogate_fork::keep_attention;

namespace {

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

}  // namespace

// A forward a backward follows (ka::is_training_forward). Other Forward passes, the evaluation among them, must not
// leave a record the next backward could take.
static bool training_forward(const ExecutionRequest* request, bool lora_configured, bool lora_state_attached) {
    if (request == nullptr) return false;
    return ka::is_training_forward(request->mode == ExecutionMode::Forward, request->disable_forward_saves,
                                   request->reduce_loss_on_completion, lora_configured, lora_state_attached);
}

static ka::Route fork_keep_route(const RuntimeOptions& options,
                                 const ExecutionRequest* request,
                                 bool training,
                                 bool recompute,
                                 bool in_replay,
                                 bool chunked,
                                 bool has_sinks,
                                 long row_len) {
    ka::RouteInputs in;
    in.min_row_len = ka::min_row_len();
    in.row_len = row_len;
    in.recompute = recompute;
    in.in_replay = in_replay;
    in.training_forward = training && request != nullptr;
    in.chunked = chunked;
    in.parity = options.MoeRolloutParity;
    in.sinks = has_sinks;
    return ka::route(in);
}

static void note_poisoned(const ka::Store* store, int poisoned_before, int layer_idx) {
    static bool said = false;
    if (said || store == nullptr || store->book.poisoned_layers() == poisoned_before) return;
    said = true;
    std::fprintf(stderr,
                 "[fork T117] keep attention: layer %d ran inside a CUDA graph capture without a record (no slot yet, "
                 "or a forward no backward follows); a replay of that graph would leave the slot stale, so such layers "
                 "are recomputed for the rest of the run (logged once)\n",
                 layer_idx);
}

bool CompiledExecutor::fork_keep_attention_restore(int layer_idx, Tensor& out, Tensor& lse, bool has_sinks) {
    if (ka::min_row_len() <= 0 || !mInReplay || !mForkKeepAttention) return false;
    if (fork_keep_route(mOptions, mExecutionRequest, false, mRecomputeEnabled, mInReplay, sequence_chunk_active(),
                        has_sinks, static_cast<long>(mT)) != ka::Route::Restore) {
        return false;
    }
    const ka::Slot* s =
        mForkKeepAttention->book.slot_for_restore(layer_idx, out.bytes(), lse.bytes(), capturing(mRunState.MainStream));
    if (s == nullptr) return false;
    CUDA_CHECK(cudaMemcpyAsync(out.Data, s->att, s->att_bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    CUDA_CHECK(cudaMemcpyAsync(lse.Data, s->lse, s->lse_bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    return true;
}

void CompiledExecutor::fork_keep_attention_record(int layer_idx, const Tensor& out, const Tensor& lse, bool has_sinks) {
    if (ka::min_row_len() <= 0 || mInReplay) return;
    const bool training = training_forward(mExecutionRequest, mLoRAConfig != nullptr, mLoRARunState != nullptr);
    const ka::Route r = fork_keep_route(mOptions, mExecutionRequest, training, mRecomputeEnabled, mInReplay,
                                        sequence_chunk_active(), has_sinks, static_cast<long>(mT));
    const bool cap = capturing(mRunState.MainStream);
    if (r != ka::Route::Record) {
        // The evaluation only invalidates the slot, captured or not: no backward follows its graph's replays, and a
        // training forward records again before the next restore. Poisoning here would cost every training graph
        // captured after the first evaluation its kept layers.
        if (mExecutionRequest != nullptr &&
            ka::is_eval_forward(mExecutionRequest->mode == ExecutionMode::Forward,
                                mExecutionRequest->reduce_loss_on_completion)) {
            if (mForkKeepAttention) mForkKeepAttention->book.eval_forward(layer_idx);
            return;
        }
        // Any other forward that does not record leaves no stale record behind; inside a capture its graph would
        // not record on replay either, and a backward can follow it, so the layer is not kept again.
        if (!mForkKeepAttention && !cap) return;
        if (!mForkKeepAttention) mForkKeepAttention = std::make_shared<ka::Store>();
        const int before = mForkKeepAttention->book.poisoned_layers();
        mForkKeepAttention->book.forward_without_record(layer_idx, cap);
        note_poisoned(mForkKeepAttention.get(), before, layer_idx);
        return;
    }
    if (!ka::run_allows_slots(mLoRAConfig != nullptr)) {
        // A full fine-tune allocates its optimizer state at the first optimizer step, after this forward: slots taken
        // down to the margin here would leave no room for it (several GiB for AdamW), so nothing is kept. No Store is
        // made, so no restore can find a slot.
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "[fork T117] keep attention: off in this run: no LoRA (a full fine-tune allocates its "
                         "optimizer state after the first forward, into the memory the slots would take)\n");
        }
        return;
    }
    if (!mForkKeepAttention) mForkKeepAttention = std::make_shared<ka::Store>();
    ka::Store& store = *mForkKeepAttention;
    const int poisoned_before = store.book.poisoned_layers();
    const std::size_t att_bytes = out.bytes(), lse_bytes = lse.bytes();
    auto alloc = [&](std::size_t want) -> void* {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return nullptr;
        if (!ka::fits(free_b, total_b, want, std::getenv("SUROGATE_FORK_KEEP_ATTENTION_MARGIN_MIB"))) {
            std::fprintf(stderr,
                         "[fork T117] keep attention: layer %d not kept (%zu MiB would leave %zu MiB free, below the "
                         "margin); it is recomputed\n",
                         layer_idx, want >> 20, (free_b > want ? free_b - want : 0) >> 20);
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, want) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        store.bytes += want;
        ka::kept_bytes_total() += want;
        ++store.kept_layers;
        std::fprintf(stderr, "[fork T117] keep attention: layer %d kept, %zu MiB (total %zu MiB, T=%ld)\n", layer_idx,
                     want >> 20, store.bytes >> 20, static_cast<long>(mT));
        return p;
    };
    ka::Slot* s = store.book.slot_for_record(layer_idx, att_bytes, lse_bytes, cap, alloc);
    note_poisoned(&store, poisoned_before, layer_idx);
    if (s == nullptr) return;
    CUDA_CHECK(cudaMemcpyAsync(s->att, out.Data, att_bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    CUDA_CHECK(cudaMemcpyAsync(s->lse, lse.Data, lse_bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    store.book.mark_recorded(*s, att_bytes, lse_bytes);
}

}  // namespace dsl
