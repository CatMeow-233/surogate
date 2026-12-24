// Fork ledger T132: the CompiledExecutor side of rematerializing X and A of routed-expert layers in the backward
// (surogate_fork/moe_lean_saves.h). GraphExecutor::init calls fork_moe_lean_rewrite on the derived backward graph; the
// rewritten graph runs fork_dispatch_moe_remat before each rewritten layer's down-GEMM backward. The graph patterns,
// the run conditions and the copy-skip predicate are the header's pure functions (run by the host check); this file
// builds the ops, writes the one log line and moves the bytes with the forward's own functions.

#include "runtime/executor/compiled_ops.h"

#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "kernels/kernels.h"
#include "runtime/dsl/autodiff.h"
#include "runtime/dsl/buffer_plan.h"
#include "runtime/dsl/dsl_run_state.h"
#include "runtime/executor/graph_executor_utils.h"
#include "runtime/executor/op_registry.h"
#include "runtime/training/runtime_options.h"
#include "surogate_fork/moe_lean_saves.h"
#include "utilities/dtype.h"
#include "utilities/stack.h"
#include "utilities/utils.h"

namespace dsl {
namespace mls = surogate_fork::moe_lean_saves;

namespace {

// One stderr line per distinct decision in the process (the T93 probe trainer and the real trainer usually agree).
void log_once(const std::string& line) {
    static std::mutex mutex;
    static std::string last;
    std::lock_guard<std::mutex> lock(mutex);
    if (line == last) return;
    last = line;
    std::fprintf(stderr, "%s\n", line.c_str());
}

int layer_of(const CompiledOp& op) {
    if (op.attrs.layer_idx >= 0) return op.attrs.layer_idx;
    for (const auto& ref : op.inputs) {
        std::string_view name = ref.name;
        if (name.rfind("saved.", 0) == 0) name.remove_prefix(6);
        int layer = -1;
        std::string field;
        if (parse_block_param(name, layer, field) && layer >= 0) return layer;
    }
    return -1;
}

}  // namespace

namespace {

mls::RunState run_state(const RuntimeOptions& options, const std::string& model_type, bool derived_backward) {
    return mls::RunState{mls::enabled(), options.Recompute == RecomputeLevel::None, derived_backward,
                         options.EPSize > 1, model_type == "glm5_next"};
}

}  // namespace

void fork_moe_lean_module_backward(const RuntimeOptions& options, const std::string& model_type) {
    // Reads the switch here too, so a wrong value is refused before the first forward with a module backward as well.
    const mls::RunState run = run_state(options, model_type, /*derived_backward=*/false);
    if (!run.switch_on) return;
    log_once(std::string("[fork T132] MoE lean saves: off for this run (") + mls::declined_because(run) + ")");
}

int fork_moe_lean_rewrite(const Graph& forward, Graph& backward, const RuntimeOptions& options,
                          const std::string& model_type) {
    const mls::RunState run = run_state(options, model_type, /*derived_backward=*/true);
    if (!run.switch_on) return 0;
    if (!mls::rewrite_allowed(run)) {
        log_once(std::string("[fork T132] MoE lean saves: off for this run (") + mls::declined_because(run) + ")");
        return 0;
    }
    const std::size_t chains = mls::find_chains(forward).size();
    const int rewritten = mls::rewrite_backward(
        forward, backward,
        [](const std::string& id, const std::vector<std::string>& inputs, const std::vector<std::string>& outputs) {
            return make_operation(id, mls::kRematOp, mls::kRematOp, inputs, outputs);
        });
    if (rewritten > 0) backward.save = compute_required_saves(forward, backward);
    log_once("[fork T132] MoE lean saves: on, " + std::to_string(rewritten) + " of " + std::to_string(chains) +
             " routed-expert layers rematerialize permuted_input and expert_act in the backward (recompute off)");
    return rewritten;
}

// inputs: saved x (token order, [N, C]), saved scatter indices ([N*K]), saved H ([N*K, 2M]);
// outputs: X' ([N*K, C], the forward's moe_permute output) and A' ([N*K, M], the forward's swiglu output).
void CompiledExecutor::fork_dispatch_moe_remat(const CompiledOp& op) {
    if (op.inputs.size() != 3 || op.outputs.size() != 2) {
        throw std::runtime_error("fork_moe_remat (T132): expects 3 inputs and 2 outputs");
    }
    Tensor& x = resolve_tensor(op.inputs[0]);
    Tensor& scatter = resolve_tensor(op.inputs[1]);
    Tensor& h = resolve_tensor(op.inputs[2]);
    if (!x.Data || !scatter.Data || !h.Data || x.Rank != 2 || h.Rank != 2) {
        throw std::runtime_error("fork_moe_remat (T132): saved x, scatter indices or H missing or not 2-D");
    }
    const long num_tokens = x.Sizes[0];
    const long hidden = x.Sizes[1];
    const long total = static_cast<long>(scatter.nelem());
    if (num_tokens <= 0 || total % num_tokens != 0 || h.Sizes[0] != total || h.Sizes[1] % 2 != 0) {
        throw std::runtime_error("fork_moe_remat (T132): saved shapes do not form one routed-expert layer");
    }
    const int top_k = static_cast<int>(total / num_tokens);

    // The forward's gather indices, persisted per layer by dispatch_moe_permute (moe_permute_backward reads the same).
    const int layer = layer_of(op);
    void* gather = nullptr;
    if (layer >= 0) {
        auto it = mSavedCache.buffers().find(moe_saved_key(layer, "moe_gather_indices"));
        if (it == mSavedCache.buffers().end()) {
            it = mSavedCache.buffers().find("blocks[" + std::to_string(layer) + "].moe_gather_indices");
        }
        if (it != mSavedCache.buffers().end()) gather = it->second;
    }
    if (gather == nullptr) {
        throw std::runtime_error("fork_moe_remat (T132): no saved gather indices for layer " + std::to_string(layer));
    }

    // X' = moe_permute_tokens over the forward's gather indices: dispatch_moe_permute's call, same arguments.
    Tensor x_r = mRunState.temp_alloc(x.DType, {total, hidden}, "fork_moe_remat_x");
    mTemps.push_back(x_r);
    if (x.DType == ETensorDType::BF16) {
        moe_permute_tokens(x_r.get<nv_bfloat16>(), x.get<nv_bfloat16>(), static_cast<const int*>(gather),
                           static_cast<int>(total), static_cast<int>(num_tokens), static_cast<int>(hidden), top_k,
                           mRunState.MainStream);
    } else if (x.DType == ETensorDType::FP32) {
        moe_permute_tokens(x_r.get<float>(), x.get<float>(), static_cast<const int*>(gather), static_cast<int>(total),
                           static_cast<int>(num_tokens), static_cast<int>(hidden), top_k, mRunState.MainStream);
    } else {
        throw std::runtime_error("fork_moe_remat (T132): x must be BF16 or FP32, as moe_permute requires");
    }

    // A' = swiglu(H): dispatch_swiglu's 2-D call (B = 1, T = rows, no amax), same arguments.
    const long d = h.Sizes[1] / 2;
    Tensor a_r = mRunState.temp_alloc(h.DType, {total, d}, "fork_moe_remat_act");
    mTemps.push_back(a_r);
    swiglu_forward(a_r, h, nullptr, 1, static_cast<int>(total), static_cast<int>(d), mRunState.MainStream);

    store_tensor(op.outputs[0], x_r);
    store_tensor(op.outputs[1], a_r);
}

namespace {

void fork_bwd_moe_remat(CompiledExecutor& exec, const CompiledOp& op, const void* /*hook*/) {
    exec.fork_dispatch_moe_remat(op);
}

// X' and A' live on the stack until the layer's gate/up backward. An output ref with a shape (GraphCompiler::compile's
// T132 rule, mls::remat_output_shape) is counted with the graph's Mapped outputs already; the bound holds only the
// bytes of an output whose ref carries no shape.
long fork_moe_remat_stack_bound(const CompiledOp& op, const BufferPlan& plan) {
    const long rows = plan.B * plan.T * plan.TopK;
    const long elem = static_cast<long>(get_dtype_size(plan.act_dtype));
    auto unshaped = [&](std::size_t i) { return i >= op.outputs.size() || op.outputs[i].shape.empty(); };
    return (unshaped(0) ? align_stack_bytes(rows * plan.C * elem) : 0) +
           (unshaped(1) ? align_stack_bytes(rows * plan.MoeM * elem) : 0);
}

}  // namespace

}  // namespace dsl

REGISTER_COMPILED_OP_NO_COMM("fork_moe_remat", ForkMoERemat, nullptr, ::dsl::fork_bwd_moe_remat, MoE);
REGISTER_STACK_BOUND("fork_moe_remat", ForkMoERemat, ::dsl::fork_moe_remat_stack_bound);
