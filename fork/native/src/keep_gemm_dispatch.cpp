// Fork ledger T130: the CompiledExecutor side of keeping the qkv, attention-output and gate/up projection outputs
// for the replay (surogate_fork/keep_gemm.h). GraphExecutor::execute_forward calls fork_keep_gemm_prepare outside
// any capture before the forward runs (plan and slot allocation happen there, so that a forward whose matmuls run
// inside captured split-attention segments or a full-step capture records into slots that already exist);
// dispatch_matmul (ops/matmul.cpp) calls fork_keep_gemm_record after the GEMM and its LoRA slices; replay_layer_forward (compiled_ops_execute.cpp) calls fork_keep_gemm_restore before
// an op and skips the op when it returns true, and fork_keep_gemm_owns in its persist pass. The plan, the route and
// the slot bookkeeping are the headers' pure functions (keep_gemm.h, and T117's Book in keep_attention.h); this file
// gathers the executor's inputs and moves the bytes.
// Fork ledger T152 (surogate_fork/keep_gemm_fp8.h): SUROGATE_FORK_KEEP_GEMM_FP8 lets this run under the fp8-hybrid
// recipe (RunFacts::fp8_hybrid_lifted); a restore then consumes the FP8 pre-quantized-input flag as T31's skipped
// matmul does, and fork_keep_gemm_fp8_primes tells GraphExecutor to prime the backward's FP8 W^T images before the
// plan is made.

#include "runtime/executor/compiled_ops.h"
#include "runtime/executor/compiled_ops_helpers.h"

#include <cstdio>
#include <memory>
#include <vector>

#include <cuda_runtime.h>

#include "recipes/recipe.h"
#include "runtime/core/matmul_context.h"
#include "runtime/dsl/dsl_run_state.h"
#include "runtime/dsl/tensor_slot_dispatch.h"
#include "kernels/kernels.h"
#include "runtime/core/forward_hooks.h"
#include "runtime/executor/execution_request.h"
#include "runtime/executor/graph_executor_helpers.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/training/runtime_options.h"
#include "surogate_fork/gdn_keep.h"
#include "surogate_fork/keep_attention.h"
#include "surogate_fork/keep_gemm.h"
#include "surogate_fork/keep_gemm_fp8.h"
#include "utilities/dtype.h"
#include "utilities/utils.h"

namespace surogate_fork::keep_gemm {

/// The device memory behind the slots of one executor; frees every block, current and retired, with it.
class Store {
public:
    keep_attention::Book book;  ///< indexed by slot_index(layer, kind, ordinal); the lse half is unused (0 bytes)
    Plan plan;
    Captures captures;  ///< what the latest capture of each slot's op did, per forward graph cache
    std::size_t bytes = 0;
    bool said_poisoned = false;  ///< the poison line is printed once per Store (poison_note_due)
    // assign_slots of the graph last looked up (rebuilt when the executor runs another graph object)
    const void* keyed_graph = nullptr;
    const void* keyed_ops = nullptr;
    std::size_t keyed_count = 0;
    std::vector<int> op_slots;

    ~Store() {
        kept_bytes_total() -= bytes;
        for (const keep_attention::Slot& s : book.slots()) {
            if (s.att) cudaFree(s.att);
        }
        for (void* p : book.retired()) cudaFree(p);
    }
};

}  // namespace surogate_fork::keep_gemm

namespace dsl {
namespace gk = surogate_fork::gdn_keep;
namespace ka = surogate_fork::keep_attention;
namespace kg = surogate_fork::keep_gemm;
namespace kf = surogate_fork::keep_gemm_fp8;

namespace {

bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

std::size_t ref_bytes(const TensorRef& ref) {
    if (ref.shape.empty()) return 0;
    std::size_t n = 1;
    for (long d : ref.shape) {
        if (d <= 0) return 0;
        n *= static_cast<std::size_t>(d);
    }
    return n * static_cast<std::size_t>(get_dtype_size(ref.dtype));
}

kg::OpFacts op_facts(const CompiledOp& op) {
    kg::OpFacts f;
    f.plain_matmul = op.type == CompiledOpType::Matmul && op.inputs.size() >= 2;
    f.fused_swiglu = op.type == CompiledOpType::MatmulSwiGLU && op.inputs.size() >= 2;
    if (op.attrs.matmul_op.has_value()) {
        switch (*op.attrs.matmul_op) {
            case modules::MatmulOp::QKV: f.matmul_op = kg::kQKV; break;
            case modules::MatmulOp::AttnOut: f.matmul_op = kg::kAttnOut; break;
            case modules::MatmulOp::MLPUp: f.matmul_op = kg::kMLPUp; break;
            default: break;
        }
    }
    f.gate_weight = op.inputs.size() >= 2 && is_mlp_gate_weight(op.inputs[1].name);
    for (const LoRASlice& s : op.attrs.lora_slices) {
        if (s.grouped) f.grouped_lora = true;
    }
    f.outputs = static_cast<int>(op.outputs.size());
    for (const TensorRef& o : op.outputs) {
        if (o.tensor_id < 0) f.outputs = -1;
    }
    f.layer = op.attrs.layer_idx;
    return f;
}

// The slot of `op`, an op of `graph`, or -1 (not keepable, or not an op of that graph).
int op_slot(kg::Store& store, const CompiledGraph* graph, const CompiledOp& op) {
    if (graph == nullptr || graph->ops.empty()) return -1;
    const CompiledOp* begin = graph->ops.data();
    if (&op < begin || &op >= begin + graph->ops.size()) return -1;
    if (store.keyed_graph != graph || store.keyed_ops != begin || store.keyed_count != graph->ops.size()) {
        std::vector<kg::OpFacts> facts;
        facts.reserve(graph->ops.size());
        for (const CompiledOp& o : graph->ops) facts.push_back(op_facts(o));
        store.op_slots = kg::assign_slots(facts);
        store.keyed_graph = graph;
        store.keyed_ops = begin;
        store.keyed_count = graph->ops.size();
    }
    return store.op_slots[static_cast<std::size_t>(&op - begin)];
}

}  // namespace

// The run-level conditions (keep_gemm.h RunFacts).
static kg::RunFacts fork_keep_gemm_run_facts(const recipes::Recipe* recipe,
                                             const DslRunState& rs,
                                             const DslWeightManager* weight_manager,
                                             const CompiledGraph* graph,
                                             bool lora_configured) {
    kg::RunFacts r;
    r.fp8_or_fp4_forward = recipe != nullptr && (recipe->uses_fp8_forward() || recipe->uses_fp4_forward());
    r.fp8_delayed_scaling = rs.has_fp8_delayed_scaling();
    r.weight_manager = weight_manager != nullptr;
    r.tiled_mlp = graph != nullptr && !graph->mlp_tile_groups.empty();
    r.full_finetune = !lora_configured;
    r.fp8_hybrid_lifted = kf::lifts(kf::enabled(), recipe != nullptr && recipe->is_fp8_hybrid(),
                                    recipe != nullptr && recipe->uses_fp4_forward());
    return r;
}

// Ledger T152: parse SUROGATE_FORK_KEEP_GEMM_FP8 (a wrong value throws here, at the first forward, also with T130
// off) and print one line per process when it is on but cannot act in this run.
static void note_keep_gemm_fp8(const recipes::Recipe* recipe, bool recompute) {
    static bool said = false;
    const char* why = kf::idle_reason(kf::enabled(), kg::enabled(), recipe != nullptr && recipe->is_fp8_hybrid(),
                                      recipe != nullptr && recipe->uses_fp4_forward(), recompute);
    if (said || why == nullptr) return;
    said = true;
    std::fprintf(stderr, "[fork T152] keep GEMM FP8: on but cannot act: %s\n", why);
}

// One line per process for a LoRA run the run conditions keep T130 off in (the no-LoRA case has its own line).
static void note_off_in_run(const kg::RunFacts& r) {
    static bool said = false;
    const char* why = kg::off_reason(r);
    if (said || why == nullptr || r.full_finetune) return;
    said = true;
    std::fprintf(stderr, "[fork T130] keep GEMM: off in this run: %s (every projection is recomputed by the replay)\n",
                 why);
}

// The run-level conditions and T117's route (the switch stands in for the minimum row length 1).
static ka::Route fork_keep_gemm_route(const RuntimeOptions& options,
                                      const ExecutionRequest* request,
                                      const recipes::Recipe* recipe,
                                      const DslRunState& rs,
                                      const DslWeightManager* weight_manager,
                                      const CompiledGraph* graph,
                                      bool lora_configured,
                                      bool lora_state_attached,
                                      bool recompute,
                                      bool in_replay,
                                      bool chunked,
                                      long row_len) {
    if (!kg::run_allows(fork_keep_gemm_run_facts(recipe, rs, weight_manager, graph, lora_configured))) {
        return ka::Route::Off;
    }
    ka::RouteInputs in;
    in.min_row_len = 1;
    in.row_len = row_len;
    in.recompute = recompute;
    in.in_replay = in_replay;
    in.training_forward = request != nullptr &&
                          ka::is_training_forward(request->mode == ExecutionMode::Forward,
                                                  request->disable_forward_saves,
                                                  request->reduce_loss_on_completion,
                                                  lora_configured,
                                                  lora_state_attached);
    in.chunked = chunked;
    in.parity = options.MoeRolloutParity;
    return ka::route(in);
}

static void note_poisoned_gemm(kg::Store* store, int poisoned_before, int layer_idx, int kind) {
    if (store == nullptr || !kg::poison_note_due(store->said_poisoned, poisoned_before, store->book.poisoned_layers())) {
        return;
    }
    store->said_poisoned = true;
    std::fprintf(stderr,
                 "[fork T130] keep GEMM: layer %d %s ran inside a CUDA graph capture without a record (no slot yet, or "
                 "a forward no backward follows); a replay of that graph would leave the slot stale, so such outputs "
                 "are recomputed for the rest of the run (logged once per executor)\n",
                 layer_idx, kg::kind_name(kind));
}

// The document count T133 keeps this training forward's GDN layers for (gdn_keep::may_keep and T102's document
// masking, as fork_gdn_keep_restore decides), or 0.
static int gdn_plan_docs(bool lora, bool doc_masking, int num_docs) {
    return gk::may_keep(true, lora) && doc_masking && num_docs > 0 ? num_docs : 0;
}

// The slot T133 keeps for a GDN forward op of the graph (gdn_keep::slot_bytes of its shape), or 0. `gdn_docs` is the
// forward's document count when T133 can keep it (0 otherwise); an op with an initial state is never kept. The
// layer comes from op_layer_idx, as the GDN op itself finds it: the graph compiler sets attrs.layer_idx only for
// matmuls, so a ChunkGatedDeltaRule op keeps -1 there and its layer is in its input refs and their names.
static std::size_t gdn_keep_reserve(const CompiledOp& op, int gdn_docs, bool recompute) {
    if (gdn_docs <= 0 || op.type != CompiledOpType::ChunkGatedDeltaRule || op_layer_idx(op) < 0) return 0;
    if (op.inputs.size() > 5 && !op.inputs[5].name.empty()) return 0;
    // [B, T, H, V]: the output's pre-computed shape, else v's (the op's third input has the output's shape)
    const std::vector<long>* o = nullptr;
    if (!op.outputs.empty() && op.outputs[0].shape.size() == 4) {
        o = &op.outputs[0].shape;
    } else if (op.inputs.size() > 2 && op.inputs[2].shape.size() == 4) {
        o = &op.inputs[2].shape;
    }
    if (o == nullptr) return 0;
    long K = 0;
    if (op.outputs.size() > 1 && op.outputs[1].shape.size() == 4) {
        K = op.outputs[1].shape[2];
    } else if (op.inputs.size() > 1 && !op.inputs[1].shape.empty()) {
        K = op.inputs[1].shape.back();
    }
    return gk::slot_bytes((*o)[0], (*o)[1], (*o)[2], K, (*o)[3], gdn_docs, recompute);
}

// The plan, once per executor at its first eager training forward: every keepable matmul of the forward graph is a
// candidate; T117's slots and T133's (fork ledger T133), when those switches can keep them, are reserved first (an
// attention forward or a GDN forward is worth more per byte than any GEMM, and both allocate during the forward,
// after this plan's blocks).
static void fork_keep_gemm_make_plan(kg::Store& store, const CompiledGraph& graph, long row_len, bool recompute,
                                     int gdn_docs) {
    std::vector<kg::Candidate> cands;
    std::size_t reserved = 0, reserved_gdn = 0;
    const bool t117 = ka::may_keep(row_len, recompute);
    for (const CompiledOp& op : graph.ops) {
        if (t117 && op.type == CompiledOpType::FlashAttention && op.outputs.size() >= 2) {
            reserved += ref_bytes(op.outputs[0]) + ref_bytes(op.outputs[1]);
            continue;
        }
        if (const std::size_t gdn = gdn_keep_reserve(op, gdn_docs, recompute); gdn > 0) {
            reserved_gdn += gdn;
            continue;
        }
        const int idx = op_slot(store, &graph, op);
        if (idx < 0) continue;
        const kg::OpFacts f = op_facts(op);
        const int kind = kg::keepable_kind(f);
        const TensorRef& kept = op.outputs[static_cast<std::size_t>(kg::kept_output(f))];
        kg::Candidate c;
        c.layer = op.attrs.layer_idx;
        c.kind = kind;
        c.ordinal = kg::slot_ordinal(idx);
        c.bytes = ref_bytes(kept);
        c.in_features = op.inputs[0].shape.empty() ? 0 : op.inputs[0].shape.back();
        c.elem_bytes = get_dtype_size(kept.dtype);
        if (c.bytes == 0 || c.in_features <= 0) continue;
        cands.push_back(c);
    }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        free_b = 0;
    }
    const std::size_t margin = kg::margin_bytes(total_b, std::getenv(kg::kMarginSwitch));
    const std::size_t budget = kg::budget(free_b, margin, reserved + reserved_gdn);
    store.plan.set(cands, kg::plan(cands, budget));
    std::fprintf(stderr,
                 "[fork T130] keep GEMM: plan keeps %d of %zu projection outputs, %zu MiB (free %zu MiB, margin %zu "
                 "MiB, reserved for T117 %zu MiB, for T133 %zu MiB, T=%ld)\n",
                 store.plan.count(), cands.size(), store.plan.bytes() >> 20, free_b >> 20, margin >> 20,
                 reserved >> 20, reserved_gdn >> 20, row_len);
}

// Ledger T152: the one line when the switch acts, printed with the plan of an fp8-hybrid run; a plan that keeps
// nothing gets the "on but cannot act" line instead.
static void note_keep_gemm_fp8_acts(const kg::Store& store) {
    if (const char* why = kf::plan_idle_reason(store.plan.count())) {
        std::fprintf(stderr, "[fork T152] keep GEMM FP8: on but cannot act: %s\n", why);
        return;
    }
    std::fprintf(stderr,
                 "[fork T152] keep GEMM FP8: T130 keeps %d projection outputs (%zu MiB) under the fp8-hybrid recipe; "
                 "their replay skips the FP8 GEMM, its input quantization and the LoRA forward\n",
                 store.plan.count(), store.plan.bytes() >> 20);
}

// A slot block of `want` bytes for (layer, kind), or nullptr when it would leave less than the margin free (the
// output then stays recomputed) or cudaMalloc refuses. Never called inside a capture (the Book only allocates
// outside one).
static void* fork_keep_gemm_alloc(kg::Store& store, int layer, int kind, std::size_t want) {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    if (!kg::fits(free_b, want, kg::margin_bytes(total_b, std::getenv(kg::kMarginSwitch)))) {
        std::fprintf(stderr,
                     "[fork T130] keep GEMM: layer %d %s not kept (%zu MiB would leave %zu MiB free, below the "
                     "margin); it is recomputed\n",
                     layer, kg::kind_name(kind), want >> 20, (free_b > want ? free_b - want : 0) >> 20);
        return nullptr;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, want) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    store.bytes += want;
    kg::kept_bytes_total() += want;
    return p;
}

// Before a forward, outside any capture (GraphExecutor::execute_forward): at a training forward, make the plan once
// and give every planned output a block that fits this geometry. The forward's matmuls may then run inside a
// capture (the captured split-attention segments of a document-masked packed row, or the full-step capture) and
// still record: the Book only refuses to allocate inside a capture, a fitting block is written there and pinned.
void CompiledExecutor::fork_keep_gemm_prepare(const CompiledGraph& graph, long T) {
    if (!mInReplay) note_keep_gemm_fp8(mRecipe, mRecomputeEnabled);  // ledger T152
    if (!kg::enabled() || mInReplay || capturing(mRunState.MainStream)) return;
    // Only a training forward plans or keeps. Decided from the request before the LoRA check: a scoring pass of the
    // base model in a LoRA run (compute_logprobs with use_lora=false) detaches the LoRA state for that one forward.
    if (mExecutionRequest == nullptr ||
        !ka::is_training_forward(mExecutionRequest->mode == ExecutionMode::Forward,
                                 mExecutionRequest->disable_forward_saves,
                                 mExecutionRequest->reduce_loss_on_completion, false, false)) {
        return;
    }
    if (mLoRAConfig == nullptr) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                         "[fork T130] keep GEMM: off in this run: no LoRA (a full fine-tune allocates its optimizer "
                         "state after the first forward, into the memory the slots would take)\n");
        }
        return;
    }
    note_off_in_run(fork_keep_gemm_run_facts(mRecipe, mRunState, mWeightManager, &graph, true));
    if (fork_keep_gemm_route(mOptions, mExecutionRequest, mRecipe, mRunState, mWeightManager, &graph,
                             mLoRAConfig != nullptr, mLoRARunState != nullptr, mRecomputeEnabled, mInReplay,
                             sequence_chunk_active(), T) != ka::Route::Record) {
        return;
    }
    if (!mForkKeepGemm) mForkKeepGemm = std::make_shared<kg::Store>();
    kg::Store& store = *mForkKeepGemm;
    if (!store.plan.planned()) {
        fork_keep_gemm_make_plan(store, graph, T, mRecomputeEnabled,
                                 gdn_plan_docs(mLoRAConfig != nullptr, mCuSeqlensGpu != nullptr, mNumDocs));
        if (fork_keep_gemm_run_facts(mRecipe, mRunState, mWeightManager, &graph, true).fp8_hybrid_lifted) {
            note_keep_gemm_fp8_acts(store);
        }
    }
    // The graph cache this forward's matmuls replay from, if they replay (set_split_attention_graphs ran for it).
    // A dispatch-PP sub-range runs part of the graph only: nothing is rearmed there.
    const int cache = mForceLinear ? -1 : (mSplitAttentionGraphs ? kg::kSegments : kg::kFullForward);
    for (const CompiledOp& op : graph.ops) {
        const int idx = op_slot(store, &graph, op);
        if (!store.plan.keeps_slot(idx)) continue;
        const kg::OpFacts f = op_facts(op);
        const std::size_t want = ref_bytes(op.outputs[static_cast<std::size_t>(kg::kept_output(f))]);
        if (want == 0) continue;
        const int kind = kg::keepable_kind(f);
        const int layer = op.attrs.layer_idx;
        auto slot_of = [&]() -> const ka::Slot* {
            const auto& slots = store.book.slots();
            return static_cast<std::size_t>(idx) < slots.size() ? &slots[static_cast<std::size_t>(idx)] : nullptr;
        };
        if (kg::prepare_needs_block(slot_of(), want)) {
            store.book.slot_for_record(idx, want, 0, false,
                                       [&](std::size_t n) { return fork_keep_gemm_alloc(store, layer, kind, n); });
            continue;
        }
        // A replay of the captured graph runs no host record: stand in for it (keep_gemm.h, rearm). A forward that
        // runs eagerly or captures anew records on the host afterwards and sets `valid` itself.
        switch (kg::rearm(slot_of(), store.captures.of(idx, cache), want)) {
            case kg::Rearm::Valid:
                if (ka::Slot* s = store.book.slot_for_record(idx, want, 0, false, [](std::size_t) -> void* { return nullptr; })) {
                    store.book.mark_recorded(*s, want, 0);
                }
                break;
            case kg::Rearm::Invalid: {
                store.book.invalidate(idx);
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr,
                                 "[fork T130] keep GEMM: layer %d %s: the forward graph this training forward replays "
                                 "was captured by a forward that does not record (an evaluation); such outputs are "
                                 "recomputed in this forward (logged once)\n",
                                 layer, kg::kind_name(kind));
                }
                break;
            }
            case kg::Rearm::Keep: break;
        }
    }
}

// Before a training forward, outside any capture and before GraphExecutor decides whether it captures
// (GraphExecutor::execute_forward): true when the graph cache this forward would replay (`split`: the segments,
// else `full_replays`: the full-forward graph exists) was captured by an evaluation and a kept slot's op there skips
// the copy (keep_gemm.h, wants_recapture). The caller then resets its CUDA graphs, as it does when B or T change,
// and this forward captures them anew with its records; the notes of the destroyed graphs are forgotten.
bool CompiledExecutor::fork_keep_gemm_recapture(const CompiledGraph& graph, long T, bool split, bool full_replays) {
    // No store before the first prepare (which parses the switch and throws on a wrong value) or with the switch off.
    if (!mForkKeepGemm || !kg::enabled() || mInReplay || mForceLinear || capturing(mRunState.MainStream)) return false;
    if (mExecutionRequest == nullptr ||
        !ka::is_training_forward(mExecutionRequest->mode == ExecutionMode::Forward,
                                 mExecutionRequest->disable_forward_saves,
                                 mExecutionRequest->reduce_loss_on_completion, false, false)) {
        return false;
    }
    const int cache = split ? kg::kSegments : full_replays ? kg::kFullForward : -1;
    kg::Store& store = *mForkKeepGemm;
    if (cache < 0 || mLoRAConfig == nullptr || !store.plan.planned() || !store.captures.foreign(cache)) return false;
    if (fork_keep_gemm_route(mOptions, mExecutionRequest, mRecipe, mRunState, mWeightManager, &graph,
                             mLoRAConfig != nullptr, mLoRARunState != nullptr, mRecomputeEnabled, mInReplay,
                             sequence_chunk_active(), T) != ka::Route::Record) {
        return false;
    }
    std::vector<int> kept;
    for (const CompiledOp& op : graph.ops) {
        const int idx = op_slot(store, &graph, op);
        if (store.plan.keeps_slot(idx)) kept.push_back(idx);
    }
    if (!kg::wants_recapture(store.captures, cache, kept)) return false;
    store.captures.forget();
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr,
                     "[fork T130] keep GEMM: the %s graph this training forward would replay was captured by an "
                     "evaluation, which does not record; its CUDA graphs are dropped and captured again by this "
                     "forward (logged once)\n",
                     cache == kg::kSegments ? "split-attention segment" : "full-forward");
    }
    return true;
}

void CompiledExecutor::fork_keep_gemm_record(const CompiledOp& op, const Tensor& out) {
    // A full fine-tune never keeps a slot (RunFacts::full_finetune): nothing to invalidate or poison.
    if (!kg::enabled() || mInReplay || mLoRAConfig == nullptr) return;
    const int kind = kg::keepable_kind(op_facts(op));
    if (kind < 0) return;
    const int layer = op.attrs.layer_idx;
    const ka::Route r = fork_keep_gemm_route(mOptions, mExecutionRequest, mRecipe, mRunState, mWeightManager,
                                             mCurrentGraph, mLoRAConfig != nullptr, mLoRARunState != nullptr,
                                             mRecomputeEnabled, mInReplay, sequence_chunk_active(),
                                             static_cast<long>(mT));
    const bool cap = capturing(mRunState.MainStream);
    // Where the run conditions keep T130 off (an FP8/FP4 recipe, ...), no Store: nothing is kept, so a captured
    // forward poisons nothing and prints no poison line (prepare printed the "off in this run" line).
    const bool run_allowed =
        kg::run_allows(fork_keep_gemm_run_facts(mRecipe, mRunState, mWeightManager, mCurrentGraph, true));
    if (!mForkKeepGemm && !run_allowed) return;
    // A decode variant executor (one per (batch, sequence, limit)) only runs decode forwards: it never keeps a slot,
    // so it creates no Store and its captured token steps print no poison line.
    if (!mForkKeepGemm && mExecutionRequest != nullptr && mExecutionRequest->decoding()) return;
    if (!mForkKeepGemm && kg::record_needs_store(run_allowed, cap, r == ka::Route::Record)) {
        mForkKeepGemm = std::make_shared<kg::Store>();
    }
    const int idx = mForkKeepGemm ? op_slot(*mForkKeepGemm, mCurrentGraph, op) : -1;
    // The graph cache this capture fills (none for an outer capture: GraphExecutor then neither splits nor captures
    // itself, and prepare never sees that graph's replays). Every capture of a keyed op is noted; a record that
    // copies below notes Writes afterwards.
    const int cap_cache = !cap ? -1 : mSplitAttentionGraphs ? kg::kSegments : mCapturing ? kg::kFullForward : -1;
    if (mForkKeepGemm && idx >= 0) mForkKeepGemm->captures.note(idx, cap_cache, false);
    // A capture by a forward that never records here (an evaluation): fork_keep_gemm_recapture drops it before the
    // next training forward that would replay it.
    if (mForkKeepGemm && idx >= 0 && r != ka::Route::Record) mForkKeepGemm->captures.note_foreign(cap_cache);
    // An op this executor cannot key (not an op of the graph it runs): no slot of its (layer, kind) holds this
    // forward any more, and inside a capture none ever will.
    auto forget_layer_kind = [&]() {
        if (!mForkKeepGemm) return;
        const int before = mForkKeepGemm->book.poisoned_layers();
        for (int o = 0; o < kg::kMaxPerKind; ++o) mForkKeepGemm->book.forward_without_record(kg::slot_index(layer, kind, o), cap);
        note_poisoned_gemm(mForkKeepGemm.get(), before, layer, kind);
    };
    if (r != ka::Route::Record) {
        // As T117: the evaluation only invalidates; any other non-recording forward poisons inside a capture.
        if (mExecutionRequest != nullptr &&
            ka::is_eval_forward(mExecutionRequest->mode == ExecutionMode::Forward,
                                mExecutionRequest->reduce_loss_on_completion)) {
            if (!mForkKeepGemm) return;
            if (idx < 0) {
                for (int o = 0; o < kg::kMaxPerKind; ++o) mForkKeepGemm->book.eval_forward(kg::slot_index(layer, kind, o));
            } else {
                mForkKeepGemm->book.eval_forward(idx);
            }
            return;
        }
        if (!mForkKeepGemm) return;
        if (idx < 0) {
            forget_layer_kind();
            return;
        }
        const int before = mForkKeepGemm->book.poisoned_layers();
        mForkKeepGemm->book.forward_without_record(idx, cap);
        note_poisoned_gemm(mForkKeepGemm.get(), before, layer, kind);
        return;
    }
    kg::Store& store = *mForkKeepGemm;
    if (idx < 0) {
        forget_layer_kind();
        return;
    }
    if (!store.plan.planned()) {
        if (cap || mCurrentGraph == nullptr) {
            // No plan inside a capture (no memory may be taken there): nothing is recorded, so the output is poisoned.
            // fork_keep_gemm_prepare plans before the forward, so this is a forward that bypassed it.
            const int before = store.book.poisoned_layers();
            store.book.forward_without_record(idx, cap);
            note_poisoned_gemm(&store, before, layer, kind);
            return;
        }
        fork_keep_gemm_make_plan(store, *mCurrentGraph, static_cast<long>(mT), mRecomputeEnabled,
                                 gdn_plan_docs(mLoRAConfig != nullptr, mCuSeqlensGpu != nullptr, mNumDocs));
    }
    if (!store.plan.keeps_slot(idx)) return;
    const int poisoned_before = store.book.poisoned_layers();
    const std::size_t bytes = out.bytes();
    ka::Slot* s = store.book.slot_for_record(idx, bytes, 0, cap,
                                             [&](std::size_t n) { return fork_keep_gemm_alloc(store, layer, kind, n); });
    note_poisoned_gemm(&store, poisoned_before, layer, kind);
    if (s == nullptr) return;
    CUDA_CHECK(cudaMemcpyAsync(s->att, out.Data, bytes, cudaMemcpyDeviceToDevice, mRunState.MainStream));
    store.book.mark_recorded(*s, bytes, 0);
    if (!s->poisoned) store.captures.note(idx, cap_cache, true);
}

bool CompiledExecutor::fork_keep_gemm_restore(const CompiledOp& op) {
    if (!kg::enabled() || !mInReplay || !mForkKeepGemm) return false;
    const int kind = kg::keepable_kind(op_facts(op));
    if (kind < 0) return false;
    if (fork_keep_gemm_route(mOptions, mExecutionRequest, mRecipe, mRunState, mWeightManager, mCurrentGraph,
                             mLoRAConfig != nullptr, mLoRARunState != nullptr, mRecomputeEnabled, mInReplay,
                             sequence_chunk_active(), static_cast<long>(mT)) != ka::Route::Restore) {
        return false;
    }
    // replay_layer_forward sets mCurrentGraph to the forward graph whose op this is
    const int idx = op_slot(*mForkKeepGemm, mCurrentGraph, op);
    if (idx < 0) return false;
    const int layer = op.attrs.layer_idx;
    const kg::OpFacts f = op_facts(op);
    const TensorRef& kept_ref = op.outputs[static_cast<std::size_t>(kg::kept_output(f))];
    Tensor kept = ensure_output_tensor(kept_ref);
    const ka::Slot* s = mForkKeepGemm->book.slot_for_restore(idx, kept.bytes(), 0, capturing(mRunState.MainStream));
    if (s == nullptr) return false;
    // Ledger T152: the skipped matmul consumes the FP8 pre-quantized-input flag dispatch_matmul would have consumed
    // (T31's rule), so no later matmul reads that buffer as ready (only JIT scaling sets flags; fp8-hybrid has none).
    if (kf::restore_consumes_ready_flag(mRecipe != nullptr && mRecipe->uses_fp8_forward(), f.gate_weight) &&
        op.attrs.matmul_op.has_value()) {
        const DslRunState::FP8BufferReady flag = fp8_ready_flag_for_matmul_op(*op.attrs.matmul_op);
        if (flag != DslRunState::FP8Ready_None) mRunState.consume_fp8_buffer_ready(flag);
    }
    // Zero-copy: the op's output is the slot's block, for the replay's later ops and (through mSaved) the backward.
    kept.Data = static_cast<std::byte*>(s->att);
    store_tensor(kept_ref, kept);
    if (f.fused_swiglu) {
        // dispatch_matmul_swiglu's activation, same call and shapes. Its FP8 pre-quantization for the down matmul is
        // not repeated (ledger T152): under delayed scaling it never runs, and under JIT scaling the down matmul,
        // dropped by T31 or run, quantizes the same bytes with the same abs_max + quantize_with_abs_max kernels.
        Tensor& out = ensure_output_tensor(op.outputs[0]);
        const long N = kept.Sizes[kept.Rank - 1];
        const long D = N / 2;
        Tensor up_3d = view_tensor(kept, {mB, mT, N});
        Tensor out_3d = view_tensor(out, {mB, mT, D});
        swiglu_forward(out_3d, up_3d, nullptr, static_cast<int>(mB), static_cast<int>(mT), static_cast<int>(D),
                       mRunState.MainStream);
        store_tensor(op.outputs[0], out);
    }
    // The same rebind dispatch_matmul does for its hook point, so slot-keyed readers see the kept block.
    if (op.attrs.forward_hook_point.has_value() && layer < mConfig.NumLayers) {
        TensorSlot slot = TensorSlot::Mapped;
        switch (*op.attrs.forward_hook_point) {
            case modules::ForwardHookPoint::AfterQKVProjection: slot = TensorSlot::BlockQKV; break;
            case modules::ForwardHookPoint::AfterAttnOutProjection: slot = TensorSlot::BlockAttOut; break;
            case modules::ForwardHookPoint::AfterMLPUpProjection: slot = TensorSlot::BlockMLPUp; break;
            default: break;
        }
        if (slot != TensorSlot::Mapped) {
            if (Tensor* t = block_activation_ptr(mRunState, layer, slot)) t->Data = kept.Data;
        }
    }
    return true;
}

// Ledger T152: whether GraphExecutor::execute_forward must prime the backward's FP8 W^T images before this forward,
// because T130 is about to plan its slots under the fp8-hybrid recipe (only until the plan exists: the images then
// exist too).
bool CompiledExecutor::fork_keep_gemm_fp8_primes(const CompiledGraph& graph, long T) {
    if (!kg::enabled() || !kf::enabled() || mInReplay || capturing(mRunState.MainStream) || mLoRAConfig == nullptr) {
        return false;
    }
    if (mForkKeepGemm && mForkKeepGemm->plan.planned()) return false;
    if (!fork_keep_gemm_run_facts(mRecipe, mRunState, mWeightManager, &graph, true).fp8_hybrid_lifted) return false;
    return fork_keep_gemm_route(mOptions, mExecutionRequest, mRecipe, mRunState, mWeightManager, &graph,
                                mLoRAConfig != nullptr, mLoRARunState != nullptr, mRecomputeEnabled, mInReplay,
                                sequence_chunk_active(), T) == ka::Route::Record;
}

bool CompiledExecutor::fork_keep_gemm_owns(const std::byte* ptr) const {
    if (!mForkKeepGemm || ptr == nullptr) return false;
    for (const ka::Slot& s : mForkKeepGemm->book.slots()) {
        if (!s.att) continue;
        const std::byte* begin = static_cast<const std::byte*>(s.att);
        if (ptr >= begin && ptr < begin + s.att_cap) return true;
    }
    return false;
}

}  // namespace dsl
