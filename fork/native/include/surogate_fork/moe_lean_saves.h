// Fork-owned (ledger T132). Without recompute, the backward of a routed-expert layer rematerializes the permuted
// expert input X and the expert activation A instead of reading saved copies of them.
//
// Upstream (35ef8825): the backward rules of moe_grouped_gemm_gate_up and moe_grouped_gemm_down read their activation
// input from the save list (saved_ref(inp), moe_grouped_gemm_gate_up.cpp / moe_grouped_gemm_down.cpp), so with
// recompute off the save list holds, per MoE layer, X = moe_permute(x)[0] ([B*T*K, C]) and A = swiglu(H) ([B*T*K, M])
// next to H = gate_up(X) ([B*T*K, 2M]) and Y = down(A). CompiledExecutor::save_moe_layer_tensors D2D-copies every
// MoE-named tensor of the finished layer into the saved-tensor cache. Only the expert LoRA (and, in full training, the
// expert weight gradient) reads X and A in the backward: the frozen experts' input gradient does not.
//
// Both are cheap to rebuild from tensors the backward keeps anyway: X = rows of x (the router's matmul input, saved for
// the router's backward) gathered by the layer's gather indices (persisted by dispatch_moe_permute in the saved-tensor
// cache, read again by moe_permute_backward), and A = swiglu(H) (H is saved for swiglu's backward). The rebuild calls the
// forward's own functions with the forward's arguments (moe_permute_tokens over the same gather indices, swiglu_forward
// with B = 1, T = rows, D = M), so it writes the forward's bits: a gather copies elements, and swiglu_forward is
// elementwise with no reduction when no amax pointer is passed.
//
// SUROGATE_FORK_MOE_LEAN_SAVES=1 (default unset, empty or 0: upstream; any other value throws std::invalid_argument
// naming the variable when GraphExecutor derives the backward, before the first forward) rewrites the derived backward
// graph once: for every layer whose forward is exactly
//     X, S = moe_permute(x, idx)   G: H = moe_grouped_gemm_gate_up(X, W1, S)   A = swiglu(H)   D: Y = moe_grouped_gemm_down(A, W2, S)
// (X read only by G, H only by the swiglu, A only by D, the swiglu without a `limit`), one op
//     fork_moe_remat(saved.x, saved.S, saved.H) -> (X', A')
// goes right before the down GEMM's backward, which then reads A', and the gate/up GEMM's backward reads X'. The save
// list is recomputed from the rewritten graph (compute_required_saves), so X and A leave it unless another backward op
// still reads them; save_moe_layer_tensors then skips the copy of a tensor this header names a rematerialization
// candidate that a rewrite replaced, that is not in the save list and that nothing outside its layer reads (T30's
// layer_local_owners).
// The caller adds the run conditions (recompute off, no expert parallelism, a derived backward, no routed-FFN tiling).
#pragma once

#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "surogate_fork/moe_replay_saves.h"

namespace surogate_fork::moe_lean_saves {

inline constexpr const char* kSwitchName = "SUROGATE_FORK_MOE_LEAN_SAVES";
/// Op name and kernel type of the rematerialization op in the backward graph.
inline constexpr const char* kRematOp = "fork_moe_remat";
/// Field prefix of the two outputs: blocks[L].fork_remat_<forward field>.
inline constexpr const char* kRematPrefix = "fork_remat_";

/// "1" turns the rewrite on; unset, empty or "0" keeps upstream. Anything else throws, naming the variable.
inline bool parse_switch(const char* value) {
    if (value == nullptr) return false;
    const std::string_view v(value);
    if (v.empty() || v == "0") return false;
    if (v == "1") return true;
    throw std::invalid_argument(std::string(kSwitchName) + "=" + std::string(v) +
                                ": expected 1 (rematerialize X and A in the MoE backward) or 0/unset (upstream)");
}

/// Read once per process. A wrong value throws on every call (the static's initialization is retried).
inline bool enabled() {
    static const bool on = parse_switch(std::getenv(kSwitchName));
    return on;
}

/// One routed-expert layer whose X and A the backward can rematerialize. Names are forward tensor names.
struct Chain {
    std::string x_src;    ///< moe_permute's input 0 (the token-order activation)
    std::string x;        ///< moe_permute's output 0 = gate_up's input 0
    std::string scatter;  ///< moe_permute's output 1 = gate_up's and down's input 2
    std::string h;        ///< gate_up's output = the swiglu's input
    std::string a;        ///< the swiglu's output = down's input 0
};

/// The op's type as the graph compiler classifies it.
template <class Op>
const std::string& op_type(const Op& op) {
    return (op.kernel_type.empty() || op.kernel_type == "custom") ? op.name : op.kernel_type;
}

/// "saved.<name>", as autodiff's saved_ref writes it.
inline std::string saved(const std::string& name) {
    return "saved." + name;
}

/// "blocks[L].<field>" -> "blocks[L].fork_remat_<field>"; any other name gets the prefix in front.
inline std::string remat_name(const std::string& name) {
    const auto dot = name.find('.');
    if (dot == std::string::npos) return std::string(kRematPrefix) + name;
    return name.substr(0, dot + 1) + kRematPrefix + name.substr(dot + 1);
}

/// Every layer of the forward IR graph whose X and A may be rematerialized. `Graph` needs `operations` (ops with `name`,
/// `kernel_type`, `inputs`, `outputs` of strings and `attrs` with `count`) and `outputs` (a map with `count`).
template <class Graph>
std::vector<Chain> find_chains(const Graph& fwd) {
    const auto& ops = fwd.operations;
    std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> producer;  // name -> (op, output index)
    std::unordered_map<std::string, std::vector<std::pair<std::size_t, std::size_t>>> readers;
    bool ambiguous = false;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        for (std::size_t k = 0; k < ops[i].outputs.size(); ++k) {
            if (!producer.emplace(ops[i].outputs[k], std::make_pair(i, k)).second) ambiguous = true;
        }
        for (std::size_t k = 0; k < ops[i].inputs.size(); ++k) readers[ops[i].inputs[k]].emplace_back(i, k);
    }
    std::vector<Chain> chains;
    if (ambiguous) return chains;  // not SSA: decline the whole graph

    auto sole_reader = [&](const std::string& name, std::size_t& op_idx) {
        const auto it = readers.find(name);
        if (it == readers.end() || it->second.size() != 1 || it->second.front().second != 0) return false;
        op_idx = it->second.front().first;
        return true;
    };
    for (std::size_t g = 0; g < ops.size(); ++g) {
        const auto& gate_up = ops[g];
        if (op_type(gate_up) != "moe_grouped_gemm_gate_up" || gate_up.inputs.size() != 3 || gate_up.outputs.size() != 1)
            continue;
        Chain c;
        c.x = gate_up.inputs[0];
        c.scatter = gate_up.inputs[2];
        c.h = gate_up.outputs[0];
        const auto p = producer.find(c.x);
        if (p == producer.end() || p->second.second != 0) continue;
        const auto& permute = ops[p->second.first];
        if (op_type(permute) != "moe_permute" || permute.inputs.size() != 2 || permute.outputs.size() != 2 ||
            permute.outputs[1] != c.scatter)
            continue;
        c.x_src = permute.inputs[0];
        std::size_t idx = 0;
        if (!sole_reader(c.x, idx) || idx != g) continue;
        std::size_t s = 0;
        if (!sole_reader(c.h, s)) continue;
        const auto& act = ops[s];
        if (op_type(act) != "swiglu" || act.inputs.size() != 1 || act.outputs.size() != 1 || act.attrs.count("limit"))
            continue;
        c.a = act.outputs[0];
        std::size_t d = 0;
        if (!sole_reader(c.a, d)) continue;
        const auto& down = ops[d];
        if (op_type(down) != "moe_grouped_gemm_down" || down.inputs.size() != 3 || down.inputs[2] != c.scatter) continue;
        if (fwd.outputs.count(c.x) || fwd.outputs.count(c.h) || fwd.outputs.count(c.a)) continue;
        chains.push_back(std::move(c));
    }
    return chains;
}

/// Forward tensor names whose backward reads were rewritten to the remat op in this process (by any GraphExecutor).
/// save_moe_layer_tensors skips only these, so a module-provided backward that reads saved X without listing it keeps
/// upstream's copy.
class Rewritten {
public:
    static Rewritten& instance() {
        static Rewritten r;
        return r;
    }
    void add(const std::string& name) {
        std::lock_guard<std::mutex> lock(mMutex);
        mNames.insert(name);
    }
    bool contains(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mNames.count(name) > 0;
    }

private:
    mutable std::mutex mMutex;
    std::unordered_set<std::string> mNames;
};

/// Rewrites the derived backward graph for every chain whose two backward ops read saved X and saved A, each exactly
/// once: inserts the remat op before the down backward and points both backward ops at its outputs. Returns the number
/// of rewritten layers. `make_op(name, inputs, outputs)` builds a backward op (autodiff's make_operation). The caller
/// recomputes the save list afterwards.
template <class Graph, class MakeOp>
int rewrite_backward(const Graph& fwd, Graph& bwd, MakeOp make_op) {
    int rewritten = 0;
    for (const Chain& c : find_chains(fwd)) {
        const std::string sx = saved(c.x);
        const std::string sa = saved(c.a);
        std::size_t gate_up_bwd = 0, down_bwd = 0;
        int n_gate_up = 0, n_down = 0, other_readers = 0;
        for (std::size_t i = 0; i < bwd.operations.size(); ++i) {
            const auto& op = bwd.operations[i];
            const std::string& type = op_type(op);
            for (std::size_t k = 0; k < op.inputs.size(); ++k) {
                const std::string& in = op.inputs[k];
                if (in != sx && in != sa) continue;
                if (in == sx && k == 1 && type == "moe_grouped_gemm_gate_up_backward") {
                    gate_up_bwd = i;
                    ++n_gate_up;
                } else if (in == sa && k == 1 && type == "moe_grouped_gemm_down_backward") {
                    down_bwd = i;
                    ++n_down;
                } else {
                    ++other_readers;
                }
            }
        }
        // The gate/up backward follows the down backward (reverse order); anything else is not the layout assumed.
        if (n_gate_up != 1 || n_down != 1 || other_readers != 0 || gate_up_bwd < down_bwd) continue;
        const std::string x_r = remat_name(c.x);
        const std::string a_r = remat_name(c.a);
        bwd.operations[gate_up_bwd].inputs[1] = x_r;
        bwd.operations[down_bwd].inputs[1] = a_r;
        Rewritten::instance().add(c.x);
        Rewritten::instance().add(c.a);
        bwd.operations.insert(bwd.operations.begin() + static_cast<std::ptrdiff_t>(down_bwd),
                              make_op(std::string(kRematOp) + "_" + std::to_string(rewritten),
                                      std::vector<std::string>{saved(c.x_src), saved(c.scatter), saved(c.h)},
                                      std::vector<std::string>{x_r, a_r}));
        ++rewritten;
    }
    return rewritten;
}

/// Run conditions under which GraphExecutor rewrites the derived backward.
struct RunState {
    bool switch_on = false;          ///< enabled()
    bool recompute_off = false;      ///< RecomputeLevel::None: no replay regenerates X and A anyway
    bool derived_backward = false;   ///< the backward comes from autodiff, not the module
    bool expert_parallel = false;    ///< EPSize > 1: the GEMM input is ep_dispatch's, not moe_permute's
    bool routed_ffn_tiling = false;  ///< glm5_next's routed-FFN tile groups slice the backward GEMM inputs
};

inline bool rewrite_allowed(const RunState& s) {
    return s.switch_on && s.recompute_off && s.derived_backward && !s.expert_parallel && !s.routed_ffn_tiling;
}

/// Why the rewrite does not run (for the one log line), or nullptr when it runs.
inline const char* declined_because(const RunState& s) {
    if (!s.switch_on) return "switch off";
    if (!s.recompute_off) return "recompute is on (the replay regenerates X and A)";
    if (!s.derived_backward) return "the module brings its own backward";
    if (s.expert_parallel) return "expert parallelism";
    if (s.routed_ffn_tiling) return "routed-FFN tiling (glm5_next)";
    return nullptr;
}

/// Per tensor id of the compiled forward graph: whether the tensor is X (output 0 of a moe_permute op read only by
/// gate/up GEMMs at input 0) or A (the output of a swiglu read only by down GEMMs at input 0), and nothing outside its
/// layer reads it or a view of it. `role(op)` maps an op to one of the Role values; `is_alias(op)` as in T30.
enum class Role { Other, Permute, GateUp, SwiGLU, Down };

template <class Graph, class RoleOf, class IsAlias>
std::vector<char> remat_candidates(const Graph& graph, RoleOf role, IsAlias is_alias) {
    const int n = graph.num_tensors > 0 ? graph.num_tensors : 0;
    std::vector<char> produced_as(static_cast<std::size_t>(n), 0);  // 1: X, 2: A, 3: neither / several producers
    auto valid = [&](int tid) { return tid >= 0 && tid < n; };
    for (const auto& op : graph.ops) {
        const Role r = role(op);
        for (std::size_t k = 0; k < op.outputs.size(); ++k) {
            const int t = op.outputs[k].tensor_id;
            if (!valid(t)) continue;
            char kind = 3;
            if (r == Role::Permute && k == 0) kind = 1;
            if (r == Role::SwiGLU && k == 0) kind = 2;
            char& p = produced_as[static_cast<std::size_t>(t)];
            p = (p == 0) ? kind : 3;
        }
    }
    std::vector<char> read_ok(static_cast<std::size_t>(n), 0);  // 0: unread, 1: only by the expected op, 2: other reader
    for (const auto& op : graph.ops) {
        const Role r = role(op);
        for (std::size_t k = 0; k < op.inputs.size(); ++k) {
            const int t = op.inputs[k].tensor_id;
            if (!valid(t)) continue;
            const char p = produced_as[static_cast<std::size_t>(t)];
            const bool expected = k == 0 && ((p == 1 && r == Role::GateUp) || (p == 2 && r == Role::Down));
            char& s = read_ok[static_cast<std::size_t>(t)];
            s = expected ? (s == 0 ? 1 : s) : 2;
        }
    }
    const std::vector<int> owners = surogate_fork::moe_replay_saves::layer_local_owners(graph, is_alias);
    std::vector<char> result(static_cast<std::size_t>(n), 0);
    for (int t = 0; t < n; ++t) {
        const auto ti = static_cast<std::size_t>(t);
        const char p = produced_as[ti];
        result[ti] = (p == 1 || p == 2) && read_ok[ti] == 1 && ti < owners.size() && owners[ti] >= 0;
    }
    return result;
}

/// The answer of remat_candidates for one graph, kept until the graph's identity changes (as T30's Cache).
struct Cache {
    const void* graph = nullptr;
    std::size_t n_ops = 0;
    int n_tensors = 0;
    std::vector<std::size_t> starts;
    std::vector<std::size_t> ends;
    std::vector<char> candidates;

    template <class Graph, class RoleOf, class IsAlias>
    const std::vector<char>& get(const Graph& g, RoleOf role, IsAlias is_alias) {
        if (graph != static_cast<const void*>(&g) || n_ops != g.ops.size() || n_tensors != g.num_tensors ||
            starts != g.layer_start_indices || ends != g.layer_end_indices) {
            candidates = remat_candidates(g, role, is_alias);
            graph = &g;
            n_ops = g.ops.size();
            n_tensors = g.num_tensors;
            starts = g.layer_start_indices;
            ends = g.layer_end_indices;
        }
        return candidates;
    }
};

/// Whether save_moe_layer_tensors may skip the persistent copy of tensor `tid` named `name`: the switch is on, the
/// backward does not read it (not in the save list), it is a layer-local rematerialization candidate and a rewrite
/// replaced its backward reads.
inline bool skip_copy(bool switch_on, bool in_save_list, const std::vector<char>& candidates, int tid,
                      const std::string& name) {
    return switch_on && !in_save_list && tid >= 0 && static_cast<std::size_t>(tid) < candidates.size() &&
           candidates[static_cast<std::size_t>(tid)] != 0 && Rewritten::instance().contains(name);
}

/// Bytes of the two rematerialized tensors per layer (the remat op's stack bound): rows = B*T*K, X is [rows, C] and A
/// is [rows, M], both in the activation dtype of `elem_bytes` bytes.
inline long remat_bytes(long rows, long hidden, long moe_m, long elem_bytes) {
    return rows > 0 && hidden > 0 && moe_m > 0 && elem_bytes > 0 ? rows * (hidden + moe_m) * elem_bytes : 0;
}

/// Compile-time shape of the remat op's output `index` (0: X' = [rows, C], 1: A' = [rows, M]) from the shapes of its
/// inputs (saved x [N, C], saved scatter indices [N*K], saved H [N*K, 2M]). GraphCompiler::compile gives the two Mapped
/// output refs these shapes, the ones the saved X and A carried (the DSL's B*T*K x C and B*T*K x M), so the readers'
/// refs and the backward stack count see the same sizes as upstream; without a rule they would take the {B,T,C}
/// default, which the compiler refuses for backward outputs. Empty when the inputs do not tell (the remat op's stack
/// bound then holds that output's bytes).
inline std::vector<long> remat_output_shape(std::size_t index, const std::vector<long>& x,
                                            const std::vector<long>& scatter, const std::vector<long>& h) {
    long rows = 0;
    if (h.size() == 2 && h[0] > 0) {
        rows = h[0];
    } else if (!scatter.empty()) {
        rows = 1;
        for (const long d : scatter) rows = d > 0 ? rows * d : 0;
    }
    long cols = 0;
    if (index == 0 && !x.empty()) cols = x.back();
    if (index == 1 && h.size() == 2 && h[1] > 0 && h[1] % 2 == 0) cols = h[1] / 2;
    if (rows <= 0 || cols <= 0) return {};
    return {rows, cols};
}

}  // namespace surogate_fork::moe_lean_saves
