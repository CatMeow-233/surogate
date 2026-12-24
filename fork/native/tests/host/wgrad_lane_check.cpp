// Copyright (c) 2026, Invergent SA
// SPDX-License-Identifier: Apache-2.0

// Host probe of the weight-gradient lane (fork ledger T147), built by fork/patches/tests/native/test_wgrad_lane.py.
//
// It compiles the real surogate_fork/wgrad_lane.h and the real bodies of Recipe::backward_matmul (recipe.cpp) and
// FP8HybridRecipe::backward_matmul (fp8_hybrid_recipe.cpp), cut from the sources by the test into
// wgrad_lane_bodies.inc, against a device model:
//   - streams and events with vector clocks (cudaEventRecord / cudaStreamWaitEvent semantics, which a CUDA graph
//     capture turns into the same edges), so "a happens before b" is exact;
//   - every kernel the bodies launch records the byte ranges it reads and writes (operands, Stats, workspace);
//   - the run state's stack is upstream's strict LIFO stack (DeviceMemoryStack::free throws on a wrong pointer), at
//     fake addresses, so a temporary freed on the host and handed out again lands on the same bytes.
// A race is two accesses to overlapping bytes, at least one a write, on different streams with neither ordered
// before the other. Each scenario runs a real call order (two layers of down, gate_up, o and qkv backwards, the
// dispatcher's temporaries around each call, two micro-steps so the second accumulates into dW, the E5M2 buffers
// shared per projection kind as fp8_grad_buffer shares them, a main-stream reader of every output at the end) in
// three builds of the bodies: upstream's text (the test strips the fork lines), the fork's with no lane, and the
// fork's with a lane. Checks:
//   - no races, in any build;
//   - with a lane, each call's wgrad GEMM is on the lane and not ordered against its dgrad GEMM (the overlap
//     exists), and in fp8-hybrid the wgrad quantize-and-transpose is not ordered against the dgrad GEMM either;
//   - with a lane, every read sees the same producer (kernel and tensor, by name and call) as in upstream's order,
//     so every value is the same (one writer per dW per call, in upstream's order);
//   - without a lane, the trace (streams, kernels, addresses) equals upstream's exactly.
// Prints "ok <scenario>" per scenario; any failure prints FAIL (races say "race") and exits 1.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "surogate_fork/wgrad_lane.h"

static int g_fail = 0;
#define CHECK(c, ...)                                         \
    do {                                                      \
        if (!(c)) {                                           \
            ++g_fail;                                         \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__);   \
            std::printf(__VA_ARGS__);                         \
            std::printf("\n");                                \
        }                                                     \
    } while (0)

// ---------------------------------------------------------------------------------------------------------------
// Types the bodies use
// ---------------------------------------------------------------------------------------------------------------
enum class ETensorDType : int { FP32, BF16, FP16, INT32, INT8, FP8_E4M3, FP8_E5M2, FP4_E2M1, BYTE };
static std::size_t dsize(ETensorDType t) {
    switch (t) {
        case ETensorDType::FP32: case ETensorDType::INT32: return 4;
        case ETensorDType::BF16: case ETensorDType::FP16: return 2;
        default: return 1;
    }
}
static const char* dtype_to_str(ETensorDType) { return "dtype"; }

struct Tensor {
    ETensorDType DType = ETensorDType::BYTE;
    std::array<long, 5> Sizes{};
    std::byte* Data = nullptr;
    float* Stats = nullptr;
    int Rank = 0;
    int Device = 0;
    std::string Name;
    static constexpr long STATS_FLOATS = 8;
    std::size_t nelem() const {
        std::size_t n = 1;
        for (int i = 0; i < Rank; ++i) n *= static_cast<std::size_t>(Sizes[static_cast<std::size_t>(i)]);
        return n;
    }
    std::size_t bytes() const { return nelem() * dsize(DType); }
    float* abs_max() { return Stats; }
    float* scale() { return Stats ? Stats + 4 : nullptr; }
    const float* scale() const { return Stats ? Stats + 4 : nullptr; }
    template <class T> T* get() { return reinterpret_cast<T*>(Data); }
};

enum class EMMTranspose { NN, NT, TN, TT };
using cublasLtHandle_t = void*;
struct cudaDeviceProp {};
struct FakeStream { int id; };
struct FakeEvent { std::vector<int> clock; };
using cudaStream_t = FakeStream*;
constexpr int cudaMemcpyDeviceToDevice = 3;
struct Caps { bool fp8 = true; };
static bool descriptor_allows_fp8(const Caps& c, const char*) { return c.fp8; }
static bool descriptor_allows_matmul_fp8_backward(const Caps& c, const char*) { return c.fp8; }

// ---------------------------------------------------------------------------------------------------------------
// The device model
// ---------------------------------------------------------------------------------------------------------------
constexpr int kStreams = 4;
struct Range {
    std::uintptr_t lo = 0, hi = 0;
    std::string name;
};
struct Op {
    int stream = 0;
    std::vector<int> clock;
    std::string kind;
    std::string label;  // kind(written names)@call
    std::vector<Range> reads, writes;
    int call = 0;
};

struct World {
    std::vector<std::vector<int>> vc = std::vector<std::vector<int>>(kStreams, std::vector<int>(kStreams, 0));
    std::vector<Op> ops;
    int call = 0;
    void issue(cudaStream_t s, const std::string& kind, std::vector<Range> reads, std::vector<Range> writes) {
        auto& c = vc[static_cast<std::size_t>(s->id)];
        ++c[static_cast<std::size_t>(s->id)];
        Op op;
        op.stream = s->id;
        op.clock = c;
        op.kind = kind;
        std::string names;
        for (const auto& w : writes) names += (names.empty() ? "" : ",") + w.name;
        op.label = kind + "(" + names + ")@" + std::to_string(call);
        op.reads = std::move(reads);
        op.writes = std::move(writes);
        op.call = call;
        ops.push_back(std::move(op));
    }
    void record(FakeEvent* e, cudaStream_t s) { e->clock = vc[static_cast<std::size_t>(s->id)]; }
    void wait(cudaStream_t s, FakeEvent* e) {
        auto& c = vc[static_cast<std::size_t>(s->id)];
        for (int i = 0; i < kStreams; ++i) {
            const auto u = static_cast<std::size_t>(i);
            if (u < e->clock.size()) c[u] = std::max(c[u], e->clock[u]);
        }
    }
};
static World* g_world = nullptr;

static bool hb(const Op& a, const Op& b) {
    const auto s = static_cast<std::size_t>(a.stream);
    return a.clock[s] <= b.clock[s];
}
static bool overlap(const Range& a, const Range& b) { return a.lo < b.hi && b.lo < a.hi; }

static Range whole(const Tensor& t, const std::string& suffix = "") {
    const auto lo = reinterpret_cast<std::uintptr_t>(t.Data);
    return Range{lo, lo + std::max<std::size_t>(t.bytes(), 1), t.Name + suffix};
}
static Range word(const void* p, const std::string& name) {
    const auto lo = reinterpret_cast<std::uintptr_t>(p);
    return Range{lo, lo + 4, name};
}

// Fake addresses: never dereferenced.
static std::uintptr_t g_persist_top = std::uintptr_t{1} << 40;
static std::byte* persist_bytes(std::size_t n) {
    auto* p = reinterpret_cast<std::byte*>(g_persist_top);
    g_persist_top += (n + 511) & ~std::size_t{255};
    return p;
}
static Tensor persist(ETensorDType dt, std::vector<long> shape, const std::string& name, bool stats = false) {
    Tensor t;
    t.DType = dt;
    t.Rank = static_cast<int>(shape.size());
    for (std::size_t i = 0; i < shape.size(); ++i) t.Sizes[i] = shape[i];
    t.Name = name;
    t.Data = persist_bytes(t.bytes());
    if (stats) t.Stats = reinterpret_cast<float*>(persist_bytes(Tensor::STATS_FLOATS * 4));
    return t;
}

// Kernels the bodies launch.
static void matmul(Tensor& c, const Tensor& a, const Tensor& b, std::optional<Tensor> bias, const float* sa,
                   const float* sb, cublasLtHandle_t, Tensor& ws, int, int, int, EMMTranspose, bool acc,
                   cudaStream_t s) {
    std::vector<Range> r{whole(a), whole(b)};
    if (sa) r.push_back(word(sa, a.Name + ".scale"));
    if (sb) r.push_back(word(sb, b.Name + ".scale"));
    if (bias) r.push_back(whole(*bias));
    if (acc) r.push_back(whole(c));
    const auto w = reinterpret_cast<std::uintptr_t>(ws.Data);
    g_world->issue(s, "matmul", r, {whole(c), Range{w, w + ws.bytes(), "workspace"}});
}
static void abs_max(float* out, const Tensor& in, long, const cudaDeviceProp&, cudaStream_t s) {
    g_world->issue(s, "abs_max", {whole(in)}, {word(out, in.Name + ".amax")});
}
static void quantize_with_abs_max(Tensor& out, float* scale, const Tensor& in, const float* amax, long,
                                  const cudaDeviceProp&, cudaStream_t s) {
    g_world->issue(s, "quantize", {whole(in), word(amax, "amax")}, {whole(out), word(scale, out.Name + ".scale")});
}
static void quantize_and_transpose_with_abs_max(Tensor& out, float* scale, const Tensor& in, const float* amax, int,
                                                int, const cudaDeviceProp&, cudaStream_t s) {
    g_world->issue(s, "quantize_t", {whole(in), word(amax, "amax")}, {whole(out), word(scale, out.Name + ".scale")});
}
static void transpose(Tensor& dst, const Tensor& src, int, int, cudaStream_t s) {
    g_world->issue(s, "transpose", {whole(src)}, {whole(dst)});
}
static int cudaMemcpyAsync(void* dst, const void* src, std::size_t n, int, cudaStream_t s) {
    const auto d = reinterpret_cast<std::uintptr_t>(dst), r = reinterpret_cast<std::uintptr_t>(src);
    g_world->issue(s, "memcpy", {Range{r, r + n, "src"}}, {Range{d, d + n, "scale_copy"}});
    return 0;
}
static void backward_bias(Tensor& dbias, const Tensor& dout, const float* sa, const float* sb, Tensor& buffer, int,
                          int, int, const cudaDeviceProp&, cudaStream_t s) {
    std::vector<Range> r{whole(dout)};
    if (sa) r.push_back(word(sa, "sa"));
    if (sb) r.push_back(word(sb, "sb"));
    g_world->issue(s, "bias", r, {whole(dbias), whole(buffer)});
}

struct IRunState {
    cublasLtHandle_t CublasLtHandle = nullptr;
    Tensor CuBlasWorkspace;
    cudaDeviceProp DeviceProp;
    std::uintptr_t base = std::uintptr_t{1} << 36, top = std::uintptr_t{1} << 36;
    std::vector<std::byte*> live;
    // Stack high water of one recipe call, split at the first wgrad temporary: `d_peak` the dgrad phase (from
    // `call_base`), `w_peak` the wgrad phase (from `w_base`, the top when the first wgrad temporary is allocated).
    std::uintptr_t call_base = 0, peak = 0, d_peak = 0, w_base = 0, w_peak = 0;
    bool in_wgrad = false;
    void begin_call() {
        call_base = peak = d_peak = w_base = w_peak = top;
        in_wgrad = false;
    }
    Tensor temp_alloc(ETensorDType dt, const std::vector<long>& shape, const char* name) {
        const std::string n = name;
        if (!in_wgrad && (n == "activation_tp" || n == "act_stats" || n == "grad_tp" || n == "grad_stats")) {
            in_wgrad = true;
            w_base = w_peak = top;
        }
        Tensor t;
        t.DType = dt;
        t.Rank = static_cast<int>(shape.size());
        for (std::size_t i = 0; i < shape.size(); ++i) t.Sizes[i] = shape[i];
        t.Name = name;
        t.Data = reinterpret_cast<std::byte*>(top);
        top += (t.bytes() + 255) & ~std::size_t{255};
        peak = std::max(peak, top);
        (in_wgrad ? w_peak : d_peak) = std::max(in_wgrad ? w_peak : d_peak, top);
        live.push_back(t.Data);
        return t;
    }
    void temp_free(Tensor& t) {
        if (!t.Data) return;
        if (live.empty() || live.back() != t.Data) throw std::logic_error("DeviceMemoryStack::free: wrong pointer");
        top = reinterpret_cast<std::uintptr_t>(t.Data);
        live.pop_back();
        t.Data = nullptr;
    }
};

namespace modules {
struct MatmulContext {
    Tensor* dinp = nullptr;
    Tensor* dweight = nullptr;
    Tensor* dbias = nullptr;
    Tensor* dout = nullptr;
    Tensor* inp = nullptr;
    Tensor* weight = nullptr;
    Tensor* bias_buffer = nullptr;
    Tensor* dout_quant = nullptr;
    Tensor* inp_quant = nullptr;
    const Tensor* cached_weight = nullptr;
    int B = 0, T = 0, C_in = 0, C_out = 0;
    IRunState* run_state = nullptr;
    cudaStream_t stream = nullptr;
    bool accumulate = false, skip_weight_grad = false, allow_fp8 = false;
    Caps op_caps, matmul_caps;
};
}  // namespace modules

// The lane API of the model.
struct FakeLane {
    cudaStream_t side;
    FakeEvent* fork;
    FakeEvent* join;
    Tensor workspace;
};
static std::map<cudaStream_t, FakeLane*> g_lanes;
struct FakeApi {
    using Stream = cudaStream_t;
    using Event = FakeEvent*;
    using Tensor = ::Tensor;
    using Lane = FakeLane;
    static Lane* find(cudaStream_t main) {
        auto it = g_lanes.find(main);
        return it == g_lanes.end() ? nullptr : it->second;
    }
    static void record(FakeEvent* e, cudaStream_t s) { g_world->record(e, s); }
    static void wait(cudaStream_t s, FakeEvent* e) { g_world->wait(s, e); }
    static Tensor& workspace(Lane& l) { return l.workspace; }
};
namespace surogate_fork::wgrad_lane {
using Pair = BasicPair<FakeApi>;
}

// wgrad_lane_bodies.inc defines, from the real sources:
//   namespace up   { void bf16(modules::MatmulContext&); void fp8(modules::MatmulContext&); }  upstream's text
//   namespace fork { void bf16(modules::MatmulContext&); void fp8(modules::MatmulContext&); }  the fork's text
#include "wgrad_lane_bodies.inc"

// ---------------------------------------------------------------------------------------------------------------
// Scenarios
// ---------------------------------------------------------------------------------------------------------------
enum class Build { Upstream, ForkNoLane, ForkLane };
enum class WeightKind { Bf16, CachedNK, CachedKN, Fp8 };

struct Config {
    bool fp8 = false;          // FP8HybridRecipe; false: Recipe (BF16)
    bool allow_fp8 = true;     // false: the FP8 recipe's BF16 fallback
    WeightKind weight = WeightKind::Bf16;
    bool inp_quant = false;
    bool bias = false;
    bool skip_wgrad = false;
    bool lane_on_other_stream = false;
};

struct Linear {
    std::string name;
    int K, N;  // C_in, C_out
    int kind;  // E5M2 buffer shared per kind
};

// Stack bytes of one recipe call above the stack top at its start: the call's peak, the dgrad phase's peak, the
// wgrad phase's peak above the top it starts from.
struct CallMem {
    std::size_t peak, dgrad, wgrad;
};

struct Trace {
    std::vector<Op> ops;
    std::vector<CallMem> mem;
    int races = 0;
};

static Trace run(const Config& cfg, Build build) {
    World world;
    g_world = &world;
    g_persist_top = std::uintptr_t{1} << 40;
    FakeStream main{0}, side{1}, other{2};
    FakeEvent fork_ev, join_ev;
    IRunState rs;
    rs.CuBlasWorkspace = persist(ETensorDType::BYTE, {4096}, "ws_main");
    FakeLane lane{&side, &fork_ev, &join_ev, persist(ETensorDType::BYTE, {4096}, "ws_lane")};
    g_lanes.clear();
    if (build == Build::ForkLane) g_lanes[cfg.lane_on_other_stream ? &other : &main] = &lane;

    const int B = 2, T = 32, M = B * T;
    std::vector<CallMem> mem;
    const std::vector<Linear> lin{{"down", 96, 48, 0}, {"gate_up", 48, 192, 1}, {"o", 64, 48, 2}, {"qkv", 48, 128, 3}};
    const int layers = 2;
    std::vector<Tensor> e5m2(4);
    for (int k = 0; k < 4; ++k) {
        const auto& l = lin[static_cast<std::size_t>(k)];
        e5m2[static_cast<std::size_t>(k)] =
            persist(ETensorDType::FP8_E5M2, {M, l.N}, "e5m2_" + l.name, /*stats=*/true);
    }
    struct LayerBufs {
        Tensor w, wq, dw, db, x, xq, dx, dy, bias_buf;
    };
    std::vector<std::vector<LayerBufs>> bufs(static_cast<std::size_t>(layers));
    for (int L = 0; L < layers; ++L) {
        for (const auto& l : lin) {
            const std::string p = "L" + std::to_string(L) + "." + l.name;
            LayerBufs b;
            b.w = persist(cfg.weight == WeightKind::Fp8 ? ETensorDType::FP8_E4M3 : ETensorDType::BF16, {l.N, l.K},
                          p + ".w", cfg.weight == WeightKind::Fp8);
            if (cfg.weight == WeightKind::CachedNK) b.wq = persist(ETensorDType::FP8_E4M3, {l.N, l.K}, p + ".wq", true);
            if (cfg.weight == WeightKind::CachedKN) b.wq = persist(ETensorDType::FP8_E4M3, {l.K, l.N}, p + ".wqT", true);
            b.dw = persist(ETensorDType::BF16, {l.N, l.K}, p + ".dw");
            b.db = persist(ETensorDType::BF16, {l.N}, p + ".db");
            b.x = persist(ETensorDType::BF16, {M, l.K}, p + ".x");
            if (cfg.inp_quant) b.xq = persist(ETensorDType::FP8_E4M3, {M, l.K}, p + ".xq", true);
            b.dx = persist(ETensorDType::BF16, {M, l.K}, p + ".dx");
            b.dy = persist(ETensorDType::BF16, {M, l.N}, p + ".dy");
            b.bias_buf = persist(ETensorDType::FP32, {1024}, p + ".bias_buf");
            bufs[static_cast<std::size_t>(L)].push_back(b);
        }
    }

    for (int micro = 0; micro < 2; ++micro) {
        for (int L = layers - 1; L >= 0; --L) {
            for (std::size_t k = 0; k < lin.size(); ++k) {
                auto& b = bufs[static_cast<std::size_t>(L)][k];
                const auto& l = lin[k];
                world.call += 1;
                // The upstream op before this backward writes its d_out (on the main stream).
                world.issue(&main, "producer", {}, {whole(b.dy)});
                // The dispatcher's own temporaries around the recipe call (fork_temps, matmul_dA_tmp).
                Tensor outer = rs.temp_alloc(ETensorDType::BF16, {M, 8}, "dispatch_tmp");
                world.issue(&main, "dispatch_fill", {}, {whole(outer)});
                modules::MatmulContext ctx;
                ctx.run_state = &rs;
                ctx.stream = &main;
                ctx.B = B;
                ctx.T = T;
                ctx.C_in = l.K;
                ctx.C_out = l.N;
                ctx.dinp = &b.dx;
                ctx.dout = &b.dy;
                ctx.inp = &b.x;
                ctx.weight = &b.w;
                ctx.dweight = cfg.skip_wgrad ? nullptr : &b.dw;
                ctx.skip_weight_grad = cfg.skip_wgrad;
                ctx.accumulate = micro > 0;
                ctx.allow_fp8 = cfg.allow_fp8;
                ctx.dout_quant = &e5m2[static_cast<std::size_t>(l.kind)];
                ctx.inp_quant = cfg.inp_quant ? &b.xq : nullptr;
                ctx.cached_weight = b.wq.Data ? &b.wq : nullptr;
                if (cfg.bias) {
                    ctx.dbias = &b.db;
                    ctx.bias_buffer = &b.bias_buf;
                }
                rs.begin_call();
                if (!cfg.fp8) {
                    (build == Build::Upstream ? up::bf16 : fork::bf16)(ctx);
                } else {
                    (build == Build::Upstream ? up::fp8 : fork::fp8)(ctx);
                }
                mem.push_back(CallMem{rs.peak - rs.call_base, rs.d_peak - rs.call_base, rs.w_peak - rs.w_base});
                // The dispatcher reads its temp, frees it; the next op of the backward reads dX.
                world.issue(&main, "dispatch_use", {whole(outer)}, {});
                rs.temp_free(outer);
                world.issue(&main, "next_op", {whole(b.dx)}, {});
            }
        }
    }
    // Grad norm / optimizer: a main-stream reader of every weight gradient.
    world.call += 1;
    std::vector<Range> all;
    for (auto& layer : bufs)
        for (auto& b : layer) {
            all.push_back(whole(b.dw));
            if (cfg.bias) all.push_back(whole(b.db));
        }
    world.issue(&main, "optimizer", all, {});
    CHECK(rs.live.empty(), "the stack is not empty after the backward");

    Trace tr;
    tr.ops = world.ops;
    tr.mem = mem;
    const auto& ops = tr.ops;
    for (std::size_t i = 0; i < ops.size(); ++i) {
        for (std::size_t j = i + 1; j < ops.size(); ++j) {
            const Op& a = ops[i];
            const Op& b = ops[j];
            if (a.stream == b.stream || hb(a, b) || hb(b, a)) continue;
            auto conflict = [](const std::vector<Range>& w, const std::vector<Range>& rw) -> const Range* {
                for (const auto& x : w)
                    for (const auto& y : rw)
                        if (overlap(x, y)) return &x;
                return nullptr;
            };
            const Range* r = conflict(a.writes, b.reads);
            if (!r) r = conflict(a.writes, b.writes);
            if (!r) r = conflict(b.writes, a.reads);
            if (r) {
                if (tr.races < 6) {
                    std::printf("race %s (stream %d) vs %s (stream %d) on %s\n", a.label.c_str(), a.stream,
                                b.label.c_str(), b.stream, r->name.c_str());
                }
                ++tr.races;
            }
        }
    }
    g_world = nullptr;
    return tr;
}

// Producer of every read, by label: the last-issued overlapping writer that happens before the reader.
using Flow = std::multiset<std::string>;
static Flow dataflow(const Trace& tr) {
    Flow f;
    const auto& ops = tr.ops;
    for (std::size_t j = 0; j < ops.size(); ++j) {
        std::string row = ops[j].label + " <-";
        for (const auto& r : ops[j].reads) {
            std::string prod = "init:" + r.name;
            for (std::size_t i = j; i-- > 0;) {
                bool w = false;
                for (const auto& x : ops[i].writes) w = w || overlap(x, r);
                if (w && hb(ops[i], ops[j])) {
                    prod = ops[i].label;
                    break;
                }
            }
            row += " " + prod;
        }
        f.insert(row);
    }
    return f;
}

static std::string fingerprint(const Trace& tr) {
    std::string s;
    for (const auto& op : tr.ops) {
        s += std::to_string(op.stream) + ":" + op.label;
        for (const auto& r : op.reads) s += " r" + std::to_string(r.lo) + "-" + std::to_string(r.hi);
        for (const auto& r : op.writes) s += " w" + std::to_string(r.lo) + "-" + std::to_string(r.hi);
        s += "\n";
    }
    return s;
}

static int count_concurrent(const Trace& tr, const char* lane_kind) {
    // Calls where a lane op of `lane_kind` is not ordered against the call's main-stream dgrad GEMM.
    std::set<int> calls;
    for (const auto& a : tr.ops) {
        if (a.stream != 1 || a.kind != lane_kind) continue;
        for (const auto& b : tr.ops) {
            if (b.stream == 0 && b.kind == "matmul" && b.call == a.call && !hb(a, b) && !hb(b, a)) calls.insert(a.call);
        }
    }
    return static_cast<int>(calls.size());
}

static void scenario(const char* name, const Config& cfg, bool expect_lane) {
    const int before = g_fail;
    Trace up_tr, off_tr, on_tr;
    try {
        up_tr = run(cfg, Build::Upstream);
        off_tr = run(cfg, Build::ForkNoLane);
        on_tr = run(cfg, Build::ForkLane);
    } catch (const std::exception& e) {
        CHECK(false, "%s: exception %s", name, e.what());
        return;
    }
    CHECK(up_tr.races == 0 && off_tr.races == 0, "%s: races without a lane", name);
    CHECK(on_tr.races == 0, "%s: %d race(s) with the lane", name, on_tr.races);
    CHECK(fingerprint(off_tr) == fingerprint(up_tr), "%s: without a lane the trace differs from upstream's", name);
    CHECK(dataflow(on_tr) == dataflow(up_tr), "%s: with the lane a read sees another producer than upstream's", name);
    int lane_ops = 0;
    for (const auto& op : on_tr.ops) lane_ops += op.stream == 1;
    const int calls = 2 * 2 * 4;
    if (expect_lane) {
        CHECK(count_concurrent(on_tr, "matmul") == calls, "%s: wgrad not beside dgrad in every call (%d of %d)", name,
              count_concurrent(on_tr, "matmul"), calls);
        if (cfg.fp8 && cfg.allow_fp8) {
            CHECK(count_concurrent(on_tr, "quantize_t") == calls, "%s: the wgrad quantize-transpose is not beside dgrad",
                  name);
        }
    } else {
        CHECK(lane_ops == 0, "%s: %d ops on the lane where none may run", name, lane_ops);
        CHECK(fingerprint(on_tr) == fingerprint(up_tr), "%s: an inactive pair changed the trace", name);
    }
    // Stack peak: upstream frees the dgrad temporaries before wgrad allocates its own, so a call peaks at
    // max(D, W); the lane holds the dgrad ones to the join, so it peaks at D + W, min(D, W) more. D is 2 N K
    // (+ stats) quantized per call, N K with an (N, K) FP8 cache or an FP8 weight (still transposed), 0 with a W^T cache.
    CHECK(on_tr.mem.size() == up_tr.mem.size() && off_tr.mem.size() == up_tr.mem.size(), "%s: call count", name);
    std::size_t grown = 0;
    for (std::size_t i = 0; i < up_tr.mem.size() && i < on_tr.mem.size() && i < off_tr.mem.size(); ++i) {
        const CallMem& u = up_tr.mem[i];
        CHECK(u.peak == std::max(u.dgrad, u.wgrad), "%s: call %zu upstream peak is not max(D, W)", name, i);
        CHECK(off_tr.mem[i].peak == u.peak, "%s: call %zu without a lane the stack peak changed", name, i);
        const std::size_t want = expect_lane ? u.dgrad + u.wgrad : u.peak;
        CHECK(on_tr.mem[i].peak == want, "%s: call %zu stack peak %zu, expected %zu (D %zu, W %zu)", name, i,
              on_tr.mem[i].peak, want, u.dgrad, u.wgrad);
        grown += on_tr.mem[i].peak > u.peak;
    }
    const bool holds = cfg.fp8 && cfg.allow_fp8 && !cfg.skip_wgrad &&
                       cfg.weight != WeightKind::CachedKN;
    CHECK(grown == (holds && expect_lane ? up_tr.mem.size() : 0), "%s: the stack peak grew in %zu of %zu calls", name,
          grown, up_tr.mem.size());
    if (g_fail == before) std::printf("ok %s\n", name);
}

static void check_switch() {
    namespace wl = surogate_fork::wgrad_lane;
    const int before = g_fail;
    CHECK(!wl::parse_switch(nullptr) && !wl::parse_switch("") && !wl::parse_switch("0"), "off values");
    CHECK(wl::parse_switch("1"), "on value");
    for (const char* bad : {"2", "true", " 1", "1 ", "on", "-1"}) {
        bool threw = false;
        try {
            (void)wl::parse_switch(bad);
        } catch (const std::invalid_argument& e) {
            threw = std::string(e.what()).find(wl::kVar) != std::string::npos;
        }
        CHECK(threw, "'%s' is not refused with the variable's name", bad);
    }
    if (g_fail == before) std::printf("ok switch\n");
}

int main() {
    check_switch();
    scenario("bf16", Config{}, true);
    {
        Config c;
        c.bias = true;
        scenario("bf16_bias_flag", c, true);
    }
    {
        Config c;
        c.skip_wgrad = true;
        scenario("bf16_lora_frozen", c, false);
    }
    {
        Config c;
        c.lane_on_other_stream = true;
        scenario("bf16_other_stream", c, false);
    }
    const std::pair<WeightKind, const char*> kinds[] = {{WeightKind::Bf16, "quantized_per_call"},
                                                         {WeightKind::CachedNK, "cached_nk"},
                                                         {WeightKind::CachedKN, "cached_wt"},
                                                         {WeightKind::Fp8, "fp8_weight"}};
    for (const auto& [kind, kname] : kinds) {
        for (const bool iq : {false, true}) {
            for (const bool bias : {false, true}) {
                Config c;
                c.fp8 = true;
                c.weight = kind;
                c.inp_quant = iq;
                c.bias = bias;
                const std::string n = std::string("fp8_") + kname + (iq ? "_inpq" : "") + (bias ? "_bias" : "");
                scenario(n.c_str(), c, true);
            }
        }
    }
    {
        Config c;
        c.fp8 = true;
        c.allow_fp8 = false;
        c.bias = true;
        scenario("fp8_bf16_fallback", c, true);
    }
    {
        Config c;
        c.fp8 = true;
        c.skip_wgrad = true;
        scenario("fp8_lora_frozen", c, false);
    }
    std::printf("%s\n", g_fail ? "FAILED" : "PASSED");
    return g_fail ? 1 : 0;
}
