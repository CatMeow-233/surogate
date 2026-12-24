// Fork-owned (ledger T133). Keep the gated delta rule's core output o, its chunk states H and its corrected values
// VNew from the training forward, so that the recompute replay launches no GDN kernel and the backward skips the
// serial gdr_vl_fwd_h recurrence (an extension of T102's varlen plan, with T117's slot bookkeeping).
//
// Upstream (with T102, SUROGATE_GDN_VARLEN=1): with recompute on, replay_layer_forward reruns chunk_gated_delta_rule
// before every GDN layer's backward (the op is not on T31's prunable list; the per-layer `out` the module saves is the
// mixer output after out_proj, not the core o), and the backward op recomputes the forward intermediates before its
// own kernels (gdn_varlen.h plan_backward: cumsum, kkt, solve_tril, wy_fwd and the serial fwd_h). So the forward's
// six kernels run three times per micro-step and its serial recurrence over every chunk three times.
//
// SUROGATE_FORK_GDN_KEEP=1|on (read once per process; unset, "", "0" or "off" = off; any other value throws
// std::invalid_argument naming the variable when the executor is built, GraphExecutor::init_compiled_execution):
// where T102's plan runs a training forward (ExecutionMode::Forward with saves on and the LoRA run state attached;
// not an evaluation, a scoring pass or the DPO reference forward), the op binds H and VNew of its plan to the layer's
// slot instead of stack temporaries (zero-copy) and copies o (only with recompute on) and the final state Ht there
// after the plan; the replay of that layer copies o and Ht back into the op's outputs and returns before the L2 norm
// (no GDN kernel at all); the backward runs plan_backward(kept_h): the prefix without gdr_vl_fwd_h, H and VNew bound
// to the slot. Only with LoRA: a full fine-tune allocates its optimizer state after the first forward, into the
// memory the slots would take (T130's rule; one log line).
//
// Slot per GDN layer, one cudaMalloc at the first such forward outside a capture (the eager warmup of
// train_step_graphed, or the eager GDN op of the split-attention forward), while at least the margin stays free
// afterwards (SUROGATE_FORK_GDN_KEEP_MARGIN_MIB, default max(2 GiB, 6% of the card), T93's and T117's rule; a number
// of MiB, anything else throws when the executor is built): o B*T*H*V*2 (0 with recompute off), Ht B*H*K*V*4,
// H cap*H*K*V*2 with cap the chunk slots of max(N, bound_documents()) documents (so the size does not change with a
// micro-step's document count while it stays at most the graph cap, 64 by default; above it N is rounded up to a
// multiple of 64 and the too-small block, which no capture used, is freed before the larger one is allocated),
// VNew B*T*H*V*2. Qwen3.5-0.8B at
// one 32k row (H 16, K = V 128): 128 + 1 + 287.5 + 128 MiB = 544.5 MiB per layer, 9.57 GiB over 18 GDN layers.
// The stack temporaries of the plan stay as they are (H and VNew are still allocated, unused), so the stack the
// warmup measures (T20's shrink) and T102's free-stack decision are the same as without the switch.
//
// Bits: the kept H/VNew are written by the training forward's gdr_vl_fwd_h launch; the dropped backward launch is the
// same kernel, grid and arguments except the final-state pointer and ht_row, which only mask the Ht store (K_ht in
// gdn_varlen_kernels.py), on inputs the backward recomputes from the same tensors with the same deterministic kernels
// (the L2 norm, cumsum, kkt, solve_tril, wy_fwd). With recompute those tensors are the replay's, which the recompute
// contract makes the forward's (T117 relies on the same); the replayed o is what the replay's fwd_o would produce.
// Where the replay does not reproduce the forward, the backward now reads the forward's o, H and VNew.
// Not used (T102's or upstream's path): the switch off, T102 off or not applicable (no documents, sequence chunks,
// an initial state or a final-state gradient, MoE rollout parity, decoding), no LoRA. With recompute off there is
// no replay; the backward still skips fwd_h and o is not kept.
//
// Graphs: the slots and their rules are T117's Book (keep_attention.h): an evaluation invalidates a layer, a capture
// that reaches the record point without a slot (or a forward without record a backward can follow) poisons it, a
// block a capture used never moves. Every training forward that has a fitting slot writes it (H/VNew directly, o and
// Ht by copy), so a captured restore or kept backward reads the latest forward.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "surogate_fork/gdn_varlen.h"
#include "surogate_fork/keep_attention.h"

namespace surogate_fork::gdn_keep {

inline constexpr const char* kSwitch = "SUROGATE_FORK_GDN_KEEP";
inline constexpr const char* kMarginSwitch = "SUROGATE_FORK_GDN_KEEP_MARGIN_MIB";

/// The switch: nullptr, "", "0", "off" = off; "1", "on" = on; anything else throws.
inline bool parse_switch(const char* value) {
    if (value == nullptr) return false;
    const std::string_view v(value);
    if (v.empty() || v == "0" || v == "off") return false;
    if (v == "1" || v == "on") return true;
    throw std::invalid_argument(std::string(kSwitch) + "='" + std::string(v) +
                                "' is not one of 0, off, 1, on (fork ledger T133)");
}

/// The margin in MiB: -1 = the default (unset or empty), otherwise a decimal number of MiB; anything else throws.
inline long long parse_margin_mib(const char* value) {
    if (value == nullptr || *value == '\0') return -1;
    const std::string_view v(value);
    long long n = 0;
    for (char c : v) {
        if (c < '0' || c > '9' || n > (1LL << 40))
            throw std::invalid_argument(std::string(kMarginSwitch) + "='" + std::string(v) +
                                        "' is not a number of MiB (fork ledger T133)");
        n = n * 10 + (c - '0');
    }
    return n;
}

struct Switches {
    bool on = false;
    long long margin_mib = -1;
};

inline Switches read_switches(const char* on, const char* margin) {
    Switches s;
    s.on = parse_switch(on);
    s.margin_mib = parse_margin_mib(margin);
    return s;
}

/// The process-wide reading (once; a wrong value throws at every call, so the first caller sees it).
inline const Switches& switches() {
    static const Switches s = read_switches(std::getenv(kSwitch), std::getenv(kMarginSwitch));
    return s;
}

/// GraphExecutor::init_compiled_execution calls this: a wrong value fails when the executor is built.
inline void validate_switches() {
    (void)switches();
}

inline bool enabled() {
    return switches().on;
}

/// GraphExecutor primes the decided FP8 W^T images before a forward that may allocate slots (T117's may_keep does the
/// same for its slots): the switch, T102 and LoRA on, and a forward that saves for a backward. Otherwise the first
/// backward builds them (T35's decision) after the slots took the free memory down to the margin.
inline bool may_keep(bool save_forward, bool lora) {
    return save_forward && lora && enabled() && gdn_varlen::enabled();
}

/// Bytes that must stay free after a slot is allocated (T117's default rule).
inline std::size_t margin_bytes(std::size_t total, long long margin_mib) {
    if (margin_mib >= 0) return static_cast<std::size_t>(margin_mib) << 20;
    return keep_attention::margin_bytes(total, nullptr);
}

inline bool fits(std::size_t free_bytes, std::size_t total_bytes, std::size_t want, long long margin_mib) {
    const std::size_t margin = margin_bytes(total_bytes, margin_mib);
    return free_bytes >= want && free_bytes - want >= margin;
}

/// Documents the kept H of a geometry with `n` documents is sized for: the graph cap while n stays at most the cap,
/// otherwise n rounded up to a power of two. That is the cap train_step_graphed raises itself to when
/// SUROGATE_OUTER_CAPTURE_MAX_DOCS is unset (round_up_pow2_int of the step's largest count, py_train.cpp), so the
/// slot its eager warmup allocates for the exact count already holds the capture's padded geometry: a capture cannot
/// allocate, and a smaller slot would poison the layer. A rising count of the eager split-attention forward regrows
/// a layer's slot once per doubling, not at every new maximum.
inline long slot_documents(long n, long bound) {
    if (n <= bound) return bound;
    long docs = 1;
    while (docs < n) docs <<= 1;
    return docs;
}

/// Chunk slots of the kept H: T102's capacity for slot_documents(N, bound_documents()) documents, so that the slot of
/// a layer keeps its size while a micro-step's document count stays at most the graph cap, and above it grows to
/// the next power of two.
inline int slot_chunk_cap(const gdn_varlen::Geometry& g) {
    const long docs = slot_documents(g.N, gdn_varlen::bound_documents());
    return static_cast<int>(
        std::min<long>(g.tokens, gdn_varlen::cdiv(g.tokens, gdn_varlen::kChunk) + docs - 1));
}

constexpr std::size_t kAlign = 256;
inline std::size_t aligned(std::size_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

/// One layer's slot: [o | Ht | H | VNew], each part 256-byte aligned. keep_o = recompute on (only the replay reads o).
struct Layout {
    std::size_t o = 0, ht = 0, h = 0, vnew = 0;
    [[nodiscard]] std::size_t o_off() const { return 0; }
    [[nodiscard]] std::size_t ht_off() const { return aligned(o); }
    [[nodiscard]] std::size_t h_off() const { return ht_off() + aligned(ht); }
    [[nodiscard]] std::size_t vnew_off() const { return h_off() + aligned(h); }
    [[nodiscard]] std::size_t total() const { return vnew_off() + aligned(vnew); }
};

inline Layout layout(const gdn_varlen::Geometry& g, bool keep_o) {
    namespace gv = gdn_varlen;
    auto bytes = [&](gv::Buf b) {
        const gv::BufSpec s = gv::buffer_spec(b, g);
        return static_cast<std::size_t>(s.elems) * static_cast<std::size_t>(s.bytes);
    };
    Layout l;
    l.o = keep_o ? bytes(gv::Buf::O) : 0;
    l.ht = bytes(gv::Buf::Ht);
    l.h = static_cast<std::size_t>(slot_chunk_cap(g)) * static_cast<std::size_t>(g.H * g.K * g.V) * 2;
    l.vnew = bytes(gv::Buf::VNew);
    return l;
}

/// Bytes of the slot a GDN forward of this shape keeps (layout().total() of its geometry), or 0 when T102 would refuse
/// the geometry (then nothing is kept). T130's plan reserves this per GDN layer before it spends free memory on its
/// own slots, as it does for T117's; with N at most the graph cap it is the slot's final size, above the cap a
/// lower bound until the count settles.
inline std::size_t slot_bytes(long B, long T, long H, long K, long V, int num_docs, bool keep_o) {
    gdn_varlen::Geometry g;
    if (num_docs <= 0 || !gdn_varlen::try_geometry(B, T, H, K, V, num_docs, 1, 1, 1, 32, g).empty()) return 0;
    return layout(g, keep_o).total();
}

/// What a record was made for; a restore or a kept backward needs the same.
struct Key {
    long B = 0, T = 0, H = 0, K = 0, V = 0;
    int N = 0;
    bool keep_o = false;
    bool operator==(const Key&) const = default;
};

inline Key key_of(const gdn_varlen::Geometry& g, bool keep_o) {
    return Key{g.B, g.T, g.H, g.K, g.V, g.N, keep_o};
}

enum class Route {
    Off,       ///< T102's (or upstream's) path, nothing kept or read
    Record,    ///< training forward: H/VNew into the slot, o and Ht copied after the plan
    Restore,   ///< replay: copy o and Ht back, no GDN kernel
    KeptBack,  ///< backward: plan_backward(kept_h) on the slot
};

struct RouteInputs {
    bool on = false;                ///< the switch
    bool varlen = false;            ///< T102 can run this call (switch, documents, no chunks/state/parity/decoding)
    bool lora = false;              ///< LoRA configured (a full fine-tune is off)
    bool recompute = false;         ///< the executor replays layers before their backward
    bool in_replay = false;
    bool training_forward = false;  ///< keep_attention::is_training_forward
    bool backward = false;          ///< the backward op
};

inline Route route(const RouteInputs& in) {
    if (!in.on || !in.varlen || !in.lora) return Route::Off;
    if (in.backward) return in.in_replay ? Route::Off : Route::KeptBack;
    if (in.in_replay) return in.recompute ? Route::Restore : Route::Off;
    return in.training_forward ? Route::Record : Route::Off;
}

/// The host bookkeeping of one executor's slots, independent of CUDA (the dispatch passes the allocator and moves
/// the bytes). The order of calls per layer is the executor's: forward_begin at the forward op's start (every
/// forward, replay included); record_slot and record_done around T102's forward plan when forward_begin said Record;
/// lookup for the replay's restore and for the backward's kept plan.
class Keeper {
public:
    keep_attention::Book book;  ///< indexed by layer; the whole slot is the `att` part (lse 0 bytes)
    std::vector<Key> keys;      ///< what each layer's latest record was made for

    /// The route of a forward op of layer `layer`. A forward that does not record leaves no record behind: Record
    /// invalidates until record_done (T102 may still run upstream's loops for this call), the evaluation only
    /// invalidates (no backward follows it or its graph's replays, and a training forward records again first), any
    /// other forward invalidates and, inside a capture, poisons the layer (a backward can follow its graph's replays).
    Route forward_begin(int layer, const RouteInputs& in, bool eval, bool capturing) {
        RouteInputs f = in;
        f.backward = false;
        const Route r = route(f);
        if (layer < 0 || !in.on || !in.lora || r == Route::Restore || in.in_replay) return r;
        if (r == Route::Record) {
            book.invalidate(layer);
        } else if (eval) {
            book.eval_forward(layer);
        } else {
            book.forward_without_record(layer, capturing);
        }
        return r;
    }

    /// The block T102's forward writes H and VNew into, or nullptr (then nothing is kept for this forward). `total` is
    /// layout().total(); allocation through alloc(bytes) -> void* only outside a capture (T117's Book rules). A block
    /// too small for this geometry that no capture used is handed to release(void*) before the new block is
    /// allocated (the dispatch frees it, so a regrowth does not hold both blocks and the margin sees the freed bytes);
    /// T117's Book alone would keep it until the executor goes.
    template <class Alloc, class Release>
    keep_attention::Slot* record_slot(int layer, std::size_t total, bool capturing, Alloc&& alloc, Release&& release) {
        if (void* old = book.release_too_small(layer, total, 0, capturing)) release(old);
        return book.slot_for_record(layer, total, 0, capturing, std::forward<Alloc>(alloc));
    }

    /// After the forward plan and the o/Ht copies: the layer holds this forward's record (unless poisoned).
    void record_done(int layer, std::size_t total, const Key& key) {
        if (layer < 0) return;
        keep_attention::Slot* s = book.slot_for_record(layer, total, 0, false, [](std::size_t) -> void* { return nullptr; });
        if (s == nullptr) return;
        book.mark_recorded(*s, total, 0);
        if (keys.size() <= static_cast<std::size_t>(layer)) keys.resize(static_cast<std::size_t>(layer) + 1);
        keys[static_cast<std::size_t>(layer)] = key;
    }

    /// The slot holding layer `layer`'s record for this geometry, or nullptr (the replay runs the GDN op, the backward
    /// recomputes H and VNew). A lookup inside a capture pins the block.
    const keep_attention::Slot* lookup(int layer, std::size_t total, const Key& key, bool capturing) {
        if (layer < 0 || static_cast<std::size_t>(layer) >= keys.size() ||
            !(keys[static_cast<std::size_t>(layer)] == key))
            return nullptr;
        return book.slot_for_restore(layer, total, 0, capturing);
    }
};

}  // namespace surogate_fork::gdn_keep
