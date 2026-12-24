// Fork-owned (ledger T102). Varlen chunked gated delta rule for packed documents: the launch plan.
//
// Upstream's chunked pipeline for packed documents (csrc/src/runtime/ops/gated_delta_rule.cpp, the
// GdnDocument loops) launches every kernel once per document: 6 forward and 11 backward kernels plus
// the per-document dg reduction and reverse cumsum, ~24 launches per document and layer with ~H CTAs
// each, and it reads the document layout from the host, so the op cannot be captured. With
// SUROGATE_GDN_VARLEN=1 the op runs the plan below instead: each stage is one launch over all
// documents (kernels gdr_vl_*, generated from the upstream kernels by surogate/_fork/
// gdn_varlen_kernels.py), and the layout comes from the device cu_seqlens through two metadata
// kernels, so the plan replays in a CUDA graph for any layout of at most N documents (the executor's
// document count; under the full-step graph the captured cap, padded with empty documents).
//
// Every CTA of a varlen launch computes what the CTA of the per-document launch it replaces computes
// (same kernel body, same tiles, same buffers at the same offsets), so the outputs equal the
// per-document path's bit for bit. Host check: fork/patches/tests/native/test_gdn_varlen.py runs this
// plan (printed by fork/native/tests/host/gdn_varlen_plan.cpp) and upstream's per-document loop in
// the Triton interpreter and compares bits.
//
// This header has no CUDA dependency: it describes buffers, launches, grids and arguments. The
// executor that binds the buffers to device memory is fork/native/src/gdn_varlen.cpp.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace surogate_fork::gdn_varlen {

/// SUROGATE_GDN_VARLEN=1 (read once per process): packed documents run the varlen plan. Unset or any
/// other value: upstream's per-document loops.
inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SUROGATE_GDN_VARLEN");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

constexpr int kChunk = 64;  ///< BT of every upstream kernel

/// Buffers a plan refers to. The first group are the op's tensors (the caller's), the rest are
/// temporaries the executor allocates with buffer_spec().
enum class Buf : int {
    // forward inputs and outputs
    Q,
    K,
    V,
    GIn,
    Beta,
    O,
    Ht,
    // backward inputs and outputs (Q, K, V, GIn, Beta as above)
    DO,
    DQ,
    DK,
    DV,
    DG,
    DB,
    // temporaries
    GCum,
    A,
    Ai,
    W,
    U,
    H,
    VNew,
    H0,
    Cu,
    Offsets,
    Indices,
    Status,
    DH,
    DV2,
    DW,
    DGWy,
    DGNk,
    DGOut,
    DHt,
    Scratch,
    Count
};

inline const char* buf_name(Buf b) {
    static const char* names[] = {"Q",  "K",    "V",    "GIn",   "Beta",    "O",       "Ht",     "DO", "DQ",
                                  "DK", "DV",   "DG",   "DB",    "GCum",    "A",       "Ai",     "W",  "U",
                                  "H",  "VNew", "H0",   "Cu",    "Offsets", "Indices", "Status", "DH", "DV2",
                                  "DW", "DGWy", "DGNk", "DGOut", "DHt",     "Scratch"};
    static_assert(sizeof(names) / sizeof(names[0]) == static_cast<int>(Buf::Count));
    return names[static_cast<int>(b)];
}

/// Shapes of one op. num_docs is the executor's document count (padded slots included); the
/// tiles are the autotuned constants of the loaded manifests (grid math must use them).
struct Geometry {
    long B = 0, T = 0, H = 0, K = 0, V = 0;
    int N = 0;        ///< documents (cu_seqlens has N+1 entries)
    long tokens = 0;  ///< B*T
    int NT_cap = 0;   ///< chunk slots: upper bound of sum ceil(len/64) over any layout of N documents
    int BV_h = 0, BV_o = 0, BV_dhu = 0, BK_bwd = 0, NK = 0;
};

inline int cdiv(long a, long b) {
    return static_cast<int>((a + b - 1) / b);
}

/// Completes a geometry and checks it. Returns an empty string when the kernels can run it, otherwise why not: an
/// index the kernels compute in 32 bits could overflow, or a grid dimension exceeds the CUDA limit. The executor
/// falls back to upstream's per-document loops on a refusal outside a CUDA graph capture and throws inside one.
inline std::string try_geometry(long B,
                                long T,
                                long H,
                                long K,
                                long V,
                                int num_docs,
                                int BV_h,
                                int BV_o,
                                int BV_dhu,
                                int BK_bwd,
                                Geometry& g) {
    if (B <= 0 || T <= 0 || H <= 0 || K <= 0 || V <= 0 || num_docs <= 0 || BV_h <= 0 || BV_o <= 0 || BV_dhu <= 0 ||
        BK_bwd <= 0)
        return "gdn_varlen: invalid geometry";
    if (K > 256) return "gdn_varlen: K > 256 is not supported by the upstream kernels";
    g = Geometry{};
    g.B = B, g.T = T, g.H = H, g.K = K, g.V = V, g.N = num_docs;
    g.tokens = B * T;
    // sum ceil(l_i/64) <= ceil(sum l_i / 64) + (documents - 1), and <= tokens (each chunk holds a token).
    const long cap = std::min<long>(g.tokens, cdiv(g.tokens, kChunk) + static_cast<long>(num_docs) - 1);
    g.NT_cap = static_cast<int>(cap);
    g.BV_h = BV_h, g.BV_o = BV_o, g.BV_dhu = BV_dhu, g.BK_bwd = BK_bwd;
    g.NK = cdiv(K, BK_bwd);
    const long widest = std::max<long>({K, V, kChunk});
    constexpr long i32max = std::numeric_limits<std::int32_t>::max();
    if (g.tokens * H * widest > i32max || g.tokens * H * g.NK > i32max || g.B * H * K * V > i32max)
        return "gdn_varlen: " + std::to_string(g.tokens) + " tokens x " + std::to_string(H) +
               " heads overflow the kernels' 32-bit element offsets";
    if (static_cast<long>(num_docs) * H > 65535 || cap > 65535)
        return "gdn_varlen: " + std::to_string(num_docs) + " documents x " + std::to_string(H) + " heads (or " +
               std::to_string(cap) + " chunk slots) exceed a CUDA grid's y limit";
    return {};
}

/// try_geometry that throws its refusal.
inline Geometry
make_geometry(long B, long T, long H, long K, long V, int num_docs, int BV_h, int BV_o, int BV_dhu, int BK_bwd) {
    Geometry g;
    const std::string refusal = try_geometry(B, T, H, K, V, num_docs, BV_h, BV_o, BV_dhu, BK_bwd, g);
    if (!refusal.empty()) throw std::runtime_error(refusal);
    return g;
}

/// Element count and element size of a buffer (0 elements: not used by this geometry).
struct BufSpec {
    long elems = 0;
    int bytes = 0;
};

inline BufSpec buffer_spec(Buf b, const Geometry& g) {
    const long th = g.tokens * g.H, hkv = g.H * g.K * g.V;
    switch (b) {
        case Buf::Q:
        case Buf::K:
        case Buf::DQ:
        case Buf::DK: return {th * g.K, 2};
        case Buf::V:
        case Buf::O:
        case Buf::DO:
        case Buf::DV: return {th * g.V, 2};
        case Buf::GIn:
        case Buf::DG: return {th, 4};
        case Buf::Beta:
        case Buf::DB: return {th, 2};
        case Buf::Ht: return {g.B * hkv, 4};
        case Buf::GCum:
        case Buf::DGWy:
        case Buf::DGOut: return {th, 4};
        case Buf::A: return {th * kChunk, 4};
        case Buf::Ai: return {th * kChunk, 2};
        case Buf::W:
        case Buf::DW: return {th * g.K, 2};
        case Buf::U:
        case Buf::VNew:
        case Buf::DV2: return {th * g.V, 2};
        case Buf::H:
        case Buf::DH: return {static_cast<long>(g.NT_cap) * hkv, 2};
        case Buf::H0: return {hkv, 2};
        case Buf::DHt:
        case Buf::Scratch: return {hkv, 4};
        case Buf::Cu:
        case Buf::Offsets: return {g.N + 1L, 4};
        case Buf::Indices: return {2L * g.NT_cap, 4};
        case Buf::Status: return {1, 4};
        case Buf::DGNk: return {static_cast<long>(g.NK) * th, 4};
        case Buf::Count: break;
    }
    return {};
}

/// The temporaries the executor allocates from the run state's stack, in allocation order.
inline const std::vector<Buf>& temporaries(bool backward) {
    static const std::vector<Buf> forward = {Buf::GCum,
                                             Buf::A,
                                             Buf::Ai,
                                             Buf::W,
                                             Buf::U,
                                             Buf::H,
                                             Buf::VNew,
                                             Buf::H0,
                                             Buf::Offsets,
                                             Buf::Indices,
                                             Buf::Status};
    static const std::vector<Buf> all = [] {
        std::vector<Buf> v = forward;
        v.insert(v.end(), {Buf::DH, Buf::DV2, Buf::DW, Buf::DGWy, Buf::DGNk, Buf::DGOut, Buf::DHt, Buf::Scratch});
        return v;
    }();
    return backward ? all : forward;
}

/// DeviceMemoryStack's alignment (utilities/stack.h kStackAlign; the executor asserts they are equal).
constexpr long kStackAlignBytes = 4096;
inline long stack_aligned(long bytes) {
    return (bytes + kStackAlignBytes - 1) / kStackAlignBytes * kStackAlignBytes;
}
inline long stack_bytes(Buf b, const Geometry& g) {
    const BufSpec s = buffer_spec(b, g);
    return stack_aligned(s.elems * s.bytes);
}

/// Stack bytes one forward or backward call takes for its temporaries.
inline long stack_bytes(const Geometry& g, bool backward) {
    long bytes = 0;
    for (Buf b : temporaries(backward))
        bytes += stack_bytes(b, g);
    return bytes;
}

/// Document count the stack bound plans for: the full-step graph's document cap (SUROGATE_OUTER_CAPTURE_MAX_DOCS,
/// default 64 in py_train.cpp's train_step_graphed). More documents (an eager batch, or a cap the graph raised
/// itself) are checked against the free stack at each call instead.
inline int bound_documents() {
    const char* v = std::getenv("SUROGATE_OUTER_CAPTURE_MAX_DOCS");
    const long n = v ? std::strtol(v, nullptr, 10) : 0;
    return n > 0 && n <= 65535 ? static_cast<int>(n) : 64;
}

/// Stack bytes the varlen backward takes beyond upstream's bound for the op (cgr_backward_stack_bound in
/// gated_delta_rule.cpp), which sizes h and dh at B*ceil(T/64) chunk slots and has no metadata buffers. Every other
/// temporary has the size of the upstream one it stands for (dg's partials: the bound's NK = ceil(K/32), so the
/// tile is taken as 32 here). 0 when the geometry is refused (that call falls back or throws, see try_geometry).
inline long stack_bytes_over_whole_row(long B, long T, long H, long K, long V, int num_docs) {
    Geometry g;
    if (!try_geometry(B, T, H, K, V, num_docs, 1, 1, 1, 32, g).empty()) return 0;
    const long whole_row = stack_aligned(B * cdiv(T, kChunk) * H * K * V * 2);
    long bytes = 0;
    for (Buf b : {Buf::H, Buf::DH})
        bytes += std::max(0L, stack_bytes(b, g) - whole_row);
    for (Buf b : {Buf::Offsets, Buf::Indices, Buf::Status})
        bytes += stack_bytes(b, g);
    return bytes;
}

/// What one call does with packed documents once the switch and the op's state allow the plan.
enum class Route {
    Varlen,    ///< run the plan
    Upstream,  ///< eager: upstream's per-document loops run this call (same bits)
    Refuse     ///< inside a CUDA graph capture: throw (upstream would fall back to the whole row there)
};
struct Decision {
    Route route = Route::Varlen;
    std::string reason;  ///< why not Varlen
};

/// Completes geo and decides the route: a geometry try_geometry refuses, or temporaries larger than the free stack
/// (the stack bound plans for bound_documents() documents; an eager batch or a graph cap raised past it can hold
/// more, and h/dh grow with the count), run upstream's loops eagerly and throw under a capture.
inline Decision decide(long B,
                       long T,
                       long H,
                       long K,
                       long V,
                       int num_docs,
                       int BV_h,
                       int BV_o,
                       int BV_dhu,
                       int BK_bwd,
                       bool backward,
                       long free_stack_bytes,
                       bool capturing,
                       Geometry& geo) {
    Decision d;
    d.reason = try_geometry(B, T, H, K, V, num_docs, BV_h, BV_o, BV_dhu, BK_bwd, geo);
    if (d.reason.empty()) {
        const long need = stack_bytes(geo, backward);
        if (need > free_stack_bytes)
            d.reason = "gdn_varlen: " + std::to_string(num_docs) + " document slots need " +
                       std::to_string(need >> 20) + " MiB of stack temporaries, " +
                       std::to_string(free_stack_bytes >> 20) + " MiB free";
    }
    if (!d.reason.empty()) d.route = capturing ? Route::Refuse : Route::Upstream;
    return d;
}

/// One kernel argument: a buffer (at an element offset), or a scalar.
struct Arg {
    enum class Kind {
        Ptr,
        I32,
        F32
    } kind = Kind::Ptr;
    Buf buf = Buf::Count;
    long offset = 0;  ///< elements of the buffer's type
    std::int32_t i = 0;
    float f = 0.0f;
};
inline Arg ptr(Buf b, long offset = 0) {
    Arg a;
    a.kind = Arg::Kind::Ptr, a.buf = b, a.offset = offset;
    return a;
}
inline Arg i32(long v) {
    Arg a;
    a.kind = Arg::Kind::I32, a.i = static_cast<std::int32_t>(v);
    return a;
}
inline Arg f32(float v) {
    Arg a;
    a.kind = Arg::Kind::F32, a.f = v;
    return a;
}

/// One stream operation. Launch: kernel(grid, args). Memset: dst[0, count) = 0. Copy: dst[dst_off,
/// +count) = src[src_off, +count). Axpy: dst[dst_off + i] += src[src_off + i] (FP32, alpha 1).
struct Step {
    enum class Kind {
        Launch,
        Memset,
        Copy,
        Axpy
    } kind = Kind::Launch;
    std::string kernel;
    unsigned grid[3] = {1, 1, 1};
    std::vector<Arg> args;
    Buf dst = Buf::Count, src = Buf::Count;
    long dst_off = 0, src_off = 0, count = 0;
};

namespace detail {
inline Step launch(const char* kernel, long x, long y, long z, std::vector<Arg> args) {
    Step s;
    s.kind = Step::Kind::Launch, s.kernel = kernel;
    s.grid[0] = static_cast<unsigned>(x), s.grid[1] = static_cast<unsigned>(y), s.grid[2] = static_cast<unsigned>(z);
    s.args = std::move(args);
    return s;
}
inline Step memset(Buf b, const Geometry& g) {
    Step s;
    s.kind = Step::Kind::Memset, s.dst = b, s.count = buffer_spec(b, g).elems;
    return s;
}
inline Step copy(Buf dst, Buf src, long src_off, long count) {
    Step s;
    s.kind = Step::Kind::Copy, s.dst = dst, s.src = src, s.src_off = src_off, s.count = count;
    return s;
}
inline Step axpy(Buf dst, Buf src, long src_off, long count) {
    Step s;
    s.kind = Step::Kind::Axpy, s.dst = dst, s.src = src, s.src_off = src_off, s.count = count;
    return s;
}

/// Metadata, the zeroed buffers and the five forward kernels both directions start with (upstream's
/// backward recomputes the forward intermediates the same way). ht_row: T to store each row's final
/// state into Ht, 0 to store none (the backward's recompute; upstream sends it to a scratch buffer).
/// fwd_h = false (T133's kept backward): H and VNew already hold what gdr_vl_fwd_h would write (the training
/// forward's, kept), so the serial recurrence is not launched; the chunk-parallel kernels before it still run
/// because the backward reads GCum, Ai and W (U is written by wy_fwd and then unused).
inline void prefix(std::vector<Step>& p, const Geometry& g, bool forward, bool fwd_h = true) {
    const long ntc = g.NT_cap, H = g.H, NH = static_cast<long>(g.N) * g.H;
    p.push_back(
        launch("gdr_vl_metadata",
               1,
               1,
               1,
               {ptr(Buf::Cu), ptr(Buf::Offsets), ptr(Buf::Status), i32(g.N), i32(g.tokens), i32(g.T), i32(g.NT_cap)}));
    p.push_back(
        launch("gdr_vl_indices", g.N + 1L, 1, 1, {ptr(Buf::Offsets), ptr(Buf::Indices), i32(g.N), i32(g.NT_cap)}));
    p.push_back(memset(Buf::Ai, g));  // the triangular solve writes only the lower blocks
    p.push_back(memset(Buf::H0, g));  // the zero initial state every document starts from
    p.push_back(
        launch("gdr_vl_cumsum_fwd", ntc, H, 1, {ptr(Buf::GIn), ptr(Buf::GCum), ptr(Buf::Cu), ptr(Buf::Indices)}));
    p.push_back(launch("gdr_vl_kkt_fwd",
                       ntc,
                       H,
                       1,
                       {ptr(Buf::K), ptr(Buf::GCum), ptr(Buf::Beta), ptr(Buf::A), ptr(Buf::Cu), ptr(Buf::Indices)}));
    p.push_back(launch("gdr_vl_solve_tril", ntc, H, 1, {ptr(Buf::A), ptr(Buf::Ai), ptr(Buf::Cu), ptr(Buf::Indices)}));
    p.push_back(launch("gdr_vl_wy_fwd",
                       ntc,
                       H,
                       1,
                       {ptr(Buf::K),
                        ptr(Buf::V),
                        ptr(Buf::Beta),
                        ptr(Buf::W),
                        ptr(Buf::U),
                        ptr(Buf::Ai),
                        ptr(Buf::GCum),
                        ptr(Buf::Cu),
                        ptr(Buf::Indices)}));
    if (!fwd_h) return;
    p.push_back(launch("gdr_vl_fwd_h",
                       cdiv(g.V, g.BV_h),
                       NH,
                       1,
                       {ptr(Buf::K),
                        ptr(Buf::U),
                        ptr(Buf::W),
                        ptr(Buf::VNew),
                        ptr(Buf::GCum),
                        ptr(Buf::H),
                        ptr(Buf::H0),
                        ptr(forward ? Buf::Ht : Buf::Scratch),
                        ptr(Buf::Cu),
                        ptr(Buf::Offsets),
                        i32(forward ? g.T : 0)}));
}
}  // namespace detail

/// The forward op: O and Ht from Q, K, V, GIn, Beta (Q/K already L2-normalized when the op asks).
inline std::vector<Step> plan_forward(const Geometry& g, float scale) {
    using namespace detail;
    std::vector<Step> p;
    detail::prefix(p, g, true);
    p.push_back(launch("gdr_vl_fwd_o",
                       cdiv(g.V, g.BV_o),
                       g.NT_cap,
                       g.H,
                       {ptr(Buf::Q),
                        ptr(Buf::K),
                        ptr(Buf::VNew),
                        ptr(Buf::H),
                        ptr(Buf::GCum),
                        ptr(Buf::O),
                        f32(scale),
                        ptr(Buf::Cu),
                        ptr(Buf::Indices)}));
    return p;
}

/// The backward op: DQ, DK, DV, DG, DB from DO (upstream's order of operations within a document;
/// documents are disjoint, so running each stage for all of them at once changes no value).
/// kept_h (T133, surogate_fork/gdn_keep.h): H and VNew are bound to the training forward's kept bytes, and the
/// recomputed gdr_vl_fwd_h is left out; every other step is the same, so the outputs are the same bits whenever
/// the kept H/VNew are the bits that launch would write (same kernel, same inputs: the forward's).
inline std::vector<Step> plan_backward(const Geometry& g, float scale, bool kept_h = false) {
    using namespace detail;
    std::vector<Step> p;
    const long ntc = g.NT_cap, H = g.H, NH = static_cast<long>(g.N) * g.H, th = g.tokens * g.H;
    p.push_back(memset(Buf::DHt, g));  // upstream's zero final-state gradient
    detail::prefix(p, g, false, !kept_h);
    p.push_back(launch("gdr_vl_bwd_dv_local",
                       ntc,
                       H,
                       1,
                       {ptr(Buf::Q),
                        ptr(Buf::K),
                        ptr(Buf::GCum),
                        ptr(Buf::DO),
                        ptr(Buf::DV),
                        f32(scale),
                        ptr(Buf::Cu),
                        ptr(Buf::Indices)}));
    p.push_back(launch("gdr_vl_bwd_dhu",
                       cdiv(g.V, g.BV_dhu),
                       NH,
                       1,
                       {ptr(Buf::Q),
                        ptr(Buf::K),
                        ptr(Buf::W),
                        ptr(Buf::GCum),
                        ptr(Buf::DHt),
                        ptr(Buf::Scratch),
                        ptr(Buf::DO),
                        ptr(Buf::DH),
                        ptr(Buf::DV),
                        ptr(Buf::DV2),
                        f32(scale),
                        ptr(Buf::Cu),
                        ptr(Buf::Offsets)}));
    p.push_back(launch("gdr_vl_bwd_dqkwg",
                       g.NK,
                       ntc,
                       H,
                       {ptr(Buf::Q),
                        ptr(Buf::K),
                        ptr(Buf::VNew),
                        ptr(Buf::GCum),
                        ptr(Buf::H),
                        ptr(Buf::DO),
                        ptr(Buf::DH),
                        ptr(Buf::DQ),
                        ptr(Buf::DK),
                        ptr(Buf::DW),
                        ptr(Buf::DV2),
                        ptr(Buf::DGNk),
                        f32(scale),
                        ptr(Buf::Cu),
                        ptr(Buf::Indices),
                        i32(g.tokens)}));
    // dg = sum over the K blocks, in upstream's order (block 0 copied, then each next block added).
    p.push_back(copy(Buf::DG, Buf::DGNk, 0, th));
    for (int nk = 1; nk < g.NK; ++nk)
        p.push_back(axpy(Buf::DG, Buf::DGNk, nk * th, th));
    p.push_back(launch("gdr_vl_bwd_wy",
                       ntc,
                       H,
                       1,
                       {ptr(Buf::K),
                        ptr(Buf::V),
                        ptr(Buf::Beta),
                        ptr(Buf::GCum),
                        ptr(Buf::Ai),
                        ptr(Buf::DW),
                        ptr(Buf::DV2),
                        ptr(Buf::DK),
                        ptr(Buf::DV),
                        ptr(Buf::DB),
                        ptr(Buf::DGWy),
                        ptr(Buf::Cu),
                        ptr(Buf::Indices)}));
    p.push_back(axpy(Buf::DG, Buf::DGWy, 0, th));
    p.push_back(
        launch("gdr_vl_cumsum_rev", ntc, H, 1, {ptr(Buf::DG), ptr(Buf::DGOut), ptr(Buf::Cu), ptr(Buf::Indices)}));
    p.push_back(copy(Buf::DG, Buf::DGOut, 0, th));
    return p;
}

/// Launches of upstream's per-document path for the same layout (documents = non-empty ones):
/// forward 6 kernels per document; backward 9 kernels (5 recomputed forward, dv_local, dhu, dqkwg,
/// wy) + 1 copy + (NK-1) axpy + 1 reverse cumsum per document, then 1 axpy and 1 copy. Both also
/// issue their few whole-batch memsets once. For the launch-count check and the card measurement.
inline long per_document_ops(int documents, int NK, bool backward) {
    if (!backward) return 6L * documents;
    return documents * (9L + 1 + (NK - 1) + 1) + 1 + 1;
}

/// The manifests the plan launches.
inline const std::vector<std::string>& kernel_names() {
    static const std::vector<std::string> names = {"gdr_vl_metadata",
                                                   "gdr_vl_indices",
                                                   "gdr_vl_cumsum_fwd",
                                                   "gdr_vl_cumsum_rev",
                                                   "gdr_vl_kkt_fwd",
                                                   "gdr_vl_solve_tril",
                                                   "gdr_vl_wy_fwd",
                                                   "gdr_vl_fwd_h",
                                                   "gdr_vl_fwd_o",
                                                   "gdr_vl_bwd_dv_local",
                                                   "gdr_vl_bwd_dhu",
                                                   "gdr_vl_bwd_dqkwg",
                                                   "gdr_vl_bwd_wy"};
    return names;
}

/// The loaded gdr_vl_* kernels (fork/native/src/gdn_varlen.cpp); nullptr unless every manifest is present.
class Kernels;
std::shared_ptr<Kernels> load_kernels(const std::unordered_map<std::string, std::string>& manifests);

}  // namespace surogate_fork::gdn_varlen
