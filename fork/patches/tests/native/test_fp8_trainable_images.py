"""Ledger topic T135 (SUROGATE_FORK_FP8_TRAINABLE_CACHE=1: FP8 images of trainable block weights), no GPU.

The probe compiles, as host C++, the real fork/native/include/surogate_fork/fp8_trainable_images.h (the rebuild
contract, the admission rule and the device-work order of ft::rebuild) and drives it the way GraphExecutor does:
fork_fp8_trainable_forward before every forward request, fork_fp8_trainable_backward_done after every backward
request. The device is a host model with a stream that can be captured: a captured stream records the device work
(image rebuilds, optimizer updates, the GEMM operand reads) and a graph launch replays it later against whatever the
weights hold then, as cudaGraphLaunch does. The dispatch reads an image only when its cache entry is initialized
(matmul.cpp), and the decision is baked into a graph when it is captured.

Every GEMM operand read (forward, recompute replay, dgrad) is compared byte for byte, scale included, with the
operand upstream's per-call path would build at that moment from the weight's current value (abs_max +
quantize_with_abs_max, then transpose + scale copy for the dgrad), in real call orders: eager steps with gradient
accumulation and recompute, evaluation before training and between steps, an LR-0 step, a checkpoint load between
steps, a full-step graph (eager warmup, capture, replays with optimizer updates inside the graph and evaluations
between replays), an executor forward graph captured at micro-step 0 and replayed for later micro-steps and for an
evaluation, and a capture without warmup (no image may be allocated inside it, the run is refused there, and a
later evaluation allocates nothing; an evaluation before such a capture allocates them for it). Two mutations of the header (no
rebuild at micro-step 0; evaluation forwards keep stale images) must make the probe fail, so the oracle sees the
contract; two more (a captured first forward not refused, the line printed by an evaluation) must fail too. Launch counts per step come from the probe's op log. The pins keep the upstream code the model follows
visible. GPU behaviour is unverified here; fork/docs/performance.md (T135) gives the RTX 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
HEADER = REPO / "fork/native/include/surogate_fork/fp8_trainable_images.h"
ARITH = REPO / "fork/native/include/surogate_fork/fp8_frozen_arith.h"
FORK_CPP = REPO / "fork/native/src/fp8_trainable_images.cpp"
RECIPE = REPO / "csrc/src/recipes/fp8_hybrid/fp8_hybrid_recipe.cpp"
MATMUL = REPO / "csrc/src/runtime/ops/matmul.cpp"
SWIGLU = REPO / "csrc/src/runtime/ops/matmul_swiglu.cpp"
CACHE = REPO / "csrc/src/runtime/executor/graph_executor_weight_cache.cpp"
GRAPH_EXEC = REPO / "csrc/src/runtime/executor/graph_executor.cpp"
GRAPH_EXEC_H = REPO / "csrc/src/runtime/executor/graph_executor.h"
UTILS = REPO / "csrc/src/runtime/executor/graph_executor_utils.cpp"
TENSOR = REPO / "csrc/src/utilities/tensor.h"
PROFILE = REPO / "csrc/src/runtime/executor/causal_lm_execution_profile.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"

PROBE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <math.h>
#include <string>
#include <vector>
#include "surogate_fork/fp8_frozen_arith.h"
#include "surogate_fork/fp8_trainable_images.h"

namespace ft = surogate_fork::fp8_trainable;
namespace ar = surogate_fork::fp8_frozen::arith;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Saturating round-to-nearest-even E4M3 encoder (__nv_cvt_float_to_fp8 with __NV_SATFINITE, finite inputs).
static std::uint8_t enc(float x) {
    if (std::isnan(x)) return 0x7F;
    const std::uint8_t sign = std::signbit(x) ? 0x80 : 0;
    float a = std::fabs(x);
    if (a >= 448.0f) return sign | 0x7E;
    int best = 0; float bd = INFINITY;
    for (int c = 0; c < 0x7F; ++c) {
        const float d = std::fabs(ar::e4m3_to_float(static_cast<std::uint8_t>(c)) - a);
        if (d < bd || (d == bd && (c & 1) == 0 && (best & 1) == 1)) { bd = d; best = c; }
    }
    return sign | static_cast<std::uint8_t>(best);
}

struct Operand { std::vector<std::uint8_t> q; float scale = 0; };

struct Img { Operand op; float amax = 0; bool init = false; long r = 0, c = 0; };

struct Dev {
    std::map<std::string, std::vector<float>> W;  // BF16-valued, row-major N x K
    std::map<std::string, std::pair<long, long>> shape;
    std::map<std::string, Img> fwd, tp;
    std::vector<std::function<void()>>* rec = nullptr;  // capturing when set
    long allocs_in_capture = 0;
    std::map<std::string, long> launches;  // per kernel name
    void issue(const char* kernel, std::function<void()> f) {
        ++launches[kernel];
        if (rec) rec->push_back(std::move(f)); else f();
    }
    bool capturing() const { return rec != nullptr; }
};

// Upstream's per-call operands, from the weight's value when the GEMM runs.
static Operand percall(const Dev& d, const std::string& n, bool transposed) {
    const auto& w = d.W.at(n);
    const auto [N, K] = d.shape.at(n);
    float amax = 0;
    for (float v : w) amax = std::fmax(amax, std::fabs(v));
    const float s = ar::scale_from_amax(448.0f, amax, false);
    Operand o; o.scale = 1.0f / s; o.q.resize(w.size());
    for (long i = 0; i < N; ++i)
        for (long k = 0; k < K; ++k) {
            const std::uint8_t b = enc(s * w[i * K + k]);
            if (transposed) o.q[k * N + i] = b; else o.q[i * K + k] = b;
        }
    return o;
}

struct Ops {
    Dev& d;
    std::map<std::string, Img>& m(bool t) { return t ? d.tp : d.fwd; }
    bool has(const std::string& n, bool t) { return m(t).count(n) != 0; }
    bool allocate(const std::string& n, bool t, long r, long c) {
        if (d.capturing()) ++d.allocs_in_capture;
        Img img; img.r = r; img.c = c; img.op.q.assign(static_cast<std::size_t>(r * c), 0);
        m(t)[n] = img; return true;
    }
    void abs_max(const std::string& n) {
        Dev* dv = &d;
        d.issue("abs_max", [dv, n] { float a = 0; for (float v : dv->W.at(n)) a = std::fmax(a, std::fabs(v));
                                     dv->fwd.at(n).amax = a; });
    }
    void quantize(const std::string& n) {
        Dev* dv = &d;
        d.issue("quantize", [dv, n] {
            Img& img = dv->fwd.at(n);
            const float s = ar::scale_from_amax(448.0f, img.amax, false);
            img.op.scale = 1.0f / s;
            const auto& w = dv->W.at(n);
            for (std::size_t i = 0; i < w.size(); ++i) img.op.q[i] = enc(s * w[i]);
        });
    }
    void transpose(const std::string& n) {
        Dev* dv = &d;
        d.issue("transpose", [dv, n] {
            const Img& a = dv->fwd.at(n); Img& b = dv->tp.at(n);
            for (long i = 0; i < a.r; ++i) for (long k = 0; k < a.c; ++k) b.op.q[k * a.r + i] = a.op.q[i * a.c + k];
        });
    }
    void copy_scale(const std::string& n) {
        Dev* dv = &d;
        d.issue("memcpy_scale", [dv, n] { dv->tp.at(n).op.scale = dv->fwd.at(n).op.scale; });
    }
    void set_initialized(const std::string& n, bool t, bool v) { m(t).at(n).init = v; }
};

struct Exec {
    Dev d;
    ft::State st;
    std::vector<std::string> all;  // every block weight the dispatch reads
    bool recompute = true;
    long reads = 0, image_reads = 0;
    long announced = 0, captured_refusals = 0;
    const char* where = "";

    void use(const std::string& n, bool transposed) {
        // matmul.cpp: the image when its entry is initialized, decided now (baked into a graph being captured)
        auto& m = transposed ? d.tp : d.fwd;
        auto it = m.find(n);
        const bool image = it != m.end() && it->second.init;
        Dev* dv = &d; Exec* ex = this; const char* w = where;
        if (!image) {
            d.issue("abs_max", [] {}); d.issue("quantize", [] {});
            if (transposed) { d.issue("transpose", [] {}); d.issue("memcpy_scale", [] {}); }
        }
        d.issue("gemm", [dv, ex, n, transposed, image, w] {
            ++ex->reads;
            const Operand want = percall(*dv, n, transposed);
            if (!image) return;
            ++ex->image_reads;
            const Operand& got = (transposed ? dv->tp : dv->fwd).at(n).op;
            CHECK(got.q == want.q && got.scale == want.scale, "%s: stale %s image of %s", w,
                  transposed ? "W^T" : "forward", n.c_str());
        });
    }
    // fork_fp8_trainable_forward after the run checks (the memory check always passes here)
    void hook_forward(int ms, bool eval) {
        if (st.refused) return;
        ft::ForwardFacts f; f.micro_step = ms; f.reduce_loss_on_completion = eval;
        const ft::Action a = st.contract.on_forward(f);
        if (a == ft::Action::Keep) return;
        std::size_t missing = 0;
        for (const auto& w : st.weights) {
            if (!d.fwd.count(w.name)) missing += ft::image_bytes(w.rows, w.cols);
            if (!d.tp.count(w.name)) missing += ft::image_bytes(w.cols, w.rows);
        }
        const ft::Admission adm = ft::admission(missing, d.capturing());
        if (adm == ft::Admission::RefuseCaptured) {
            for (auto& [n, img] : d.fwd) img.init = false;
            for (auto& [n, img] : d.tp) img.init = false;
            st.refused = true; ++captured_refusals; return;
        }
        Ops ops{d};
        const std::size_t built = ft::rebuild(ops, st.weights, a, adm == ft::Admission::Allocate);
        if (ft::announce(st, a, built)) ++announced;
    }
    void forward(int ms, bool eval = false) {
        hook_forward(ms, eval);
        for (const auto& n : all) use(n, false);
    }
    void backward(int ms, int ga) {
        for (auto it = all.rbegin(); it != all.rend(); ++it) {
            if (recompute) use(*it, false);
            use(*it, true);
        }
        st.contract.on_backward_done(ms, ga);
    }
    void optimizer(float lr, int step) {
        Dev* dv = &d;
        d.issue("adamw", [dv, lr, step] {
            for (auto& [n, w] : dv->W)
                for (std::size_t i = 0; i < w.size(); ++i)
                    w[i] = ar::bf16_round(w[i] + lr * std::sin(0.37f * static_cast<float>(i + 1) * (step + 1)
                                                               + static_cast<float>(n.size())));
        });
    }
    void load_checkpoint(float seed) {
        for (auto& [n, w] : d.W)
            for (std::size_t i = 0; i < w.size(); ++i) w[i] = ar::bf16_round(seed * std::cos(0.11f * (i + 3)));
    }
    void step(int ga, float lr, int s) {
        for (int ms = 0; ms < ga; ++ms) { forward(ms); backward(ms, ga); }
        optimizer(lr, s);
    }
    // A window that ends before its last backward (the requests carry more micro-steps than were run, or a step
    // abandoned after its forward): the optimizer runs while the host still sees the window open.
    void short_step(int ran, int ga, float lr, int s) {
        for (int ms = 0; ms < ran; ++ms) { forward(ms); backward(ms, ga); }
        optimizer(lr, s);
    }
};

static Exec make() {
    Exec e;
    const char* names[] = {"blocks[0].qkv_weight", "blocks[0].out_weight", "blocks[1].mlp_up_weight",
                           "blocks[1].mlp_down_weight"};
    const long shapes[][2] = {{24, 8}, {8, 8}, {16, 8}, {8, 16}};  // one square weight
    std::vector<ft::Candidate> seen;
    for (int i = 0; i < 4; ++i) {
        const auto [N, K] = std::pair<long, long>(shapes[i][0], shapes[i][1]);
        e.d.shape[names[i]] = {N, K};
        e.all.push_back(names[i]);
        auto& w = e.d.W[names[i]];
        w.resize(static_cast<std::size_t>(N * K));
        for (long j = 0; j < N * K; ++j) w[j] = ar::bf16_round(0.02f * std::sin(1.3f * (j + 1) + i));
        ft::Candidate c; c.name = names[i]; c.rows = N; c.cols = K; c.rank = 2; c.bf16 = true; c.trainable = true;
        seen.push_back(c);
        seen.push_back(c);  // enumerated by the forward and the backward graph
    }
    ft::Candidate frozen = seen[0]; frozen.name = "blocks[2].qkv_weight"; frozen.trainable = false;
    ft::Candidate streamed = seen[0]; streamed.name = "blocks[3].qkv_weight"; streamed.transient = true;
    ft::Candidate fp32 = seen[0]; fp32.name = "blocks[4].qkv_weight"; fp32.bf16 = false;
    seen.push_back(frozen); seen.push_back(streamed); seen.push_back(fp32);
    e.st.on = true;
    e.st.weights = ft::select(seen);
    return e;
}

static void eager() {
    Exec e = make();
    CHECK(e.st.weights.size() == 4, "select kept %zu weights", e.st.weights.size());
    e.where = "eager: eval before training"; e.forward(0, true);
    CHECK(e.announced == 0 && !e.d.fwd.empty(), "eager: an evaluation must not announce the images");
    for (int s = 0; s < 3; ++s) { e.where = "eager: step"; e.step(3, 0.01f, s); e.where = "eager: eval"; e.forward(0, true); e.forward(5, true); }
    e.where = "eager: LR-0 step"; e.step(3, 0.0f, 3);
    e.where = "eager: short window"; e.short_step(1, 3, 0.01f, 8); e.step(3, 0.01f, 9);
    e.forward(0); e.optimizer(0.01f, 10);  // a forward without its backward, then a weight write
    e.where = "eager: after an abandoned step"; e.step(2, 0.01f, 11);
    e.load_checkpoint(0.03f);
    e.where = "eager: after a checkpoint load"; e.step(3, 0.01f, 4);
    e.where = "eager: GA=1"; e.step(1, 0.01f, 5); e.step(1, 0.01f, 6);
    e.where = "eager: no recompute"; e.recompute = false; e.step(2, 0.01f, 7);
    // a forward at micro-step 1 right after a window closed (never done by surogate) rebuilds instead of reading
    e.where = "eager: micro-step 1 first"; e.forward(1); e.backward(1, 2);
    CHECK(e.image_reads > 0 && e.image_reads == e.reads, "eager: %ld of %ld reads from images", e.image_reads, e.reads);
    CHECK(e.announced == 1 && !e.st.refused, "eager: announced %ld times", e.announced);
    std::printf("ok eager reads=%ld\n", e.reads);
}

static void full_step_graph() {
    Exec e = make();
    const int ga = 3;
    e.where = "graph: warmup";
    for (int ms = 0; ms < ga; ++ms) { e.forward(ms); e.backward(ms, ga); }  // train_step_graphed's eager warmup
    std::vector<std::function<void()>> graph;
    e.d.rec = &graph;
    e.where = "graph: replay";
    for (int ms = 0; ms < ga; ++ms) { e.forward(ms); e.backward(ms, ga); }
    e.optimizer(0.01f, 0);
    e.d.rec = nullptr;
    CHECK(e.d.allocs_in_capture == 0, "allocated inside the capture");
    for (int r = 0; r < 4; ++r) {
        for (auto& f : graph) f();
        e.where = "graph: eval between replays"; e.forward(0, true);
        e.where = "graph: replay";
    }
    CHECK(e.image_reads > 0 && e.image_reads == e.reads, "graph: %ld of %ld reads from images", e.image_reads, e.reads);
    std::printf("ok full_step_graph reads=%ld\n", e.reads);
}

static void executor_forward_graph() {
    // GraphExecutor's own forward graph: captured at micro-step 0 after the eager rebuild, replayed for the later
    // micro-steps and for an evaluation forward (the rebuild decision runs eagerly before every replay).
    Exec e = make();
    e.recompute = false;
    const int ga = 2;
    std::vector<std::function<void()>> fwd_graph;
    for (int s = 0; s < 3; ++s) {
        for (int ms = 0; ms < ga; ++ms) {
            e.where = "executor graph: train";
            if (fwd_graph.empty()) {
                e.hook_forward(ms, false);
                e.d.rec = &fwd_graph;
                for (const auto& n : e.all) e.use(n, false);
                e.d.rec = nullptr;
                for (auto& f : fwd_graph) f();
            } else {
                e.hook_forward(ms, false);
                for (auto& f : fwd_graph) f();
            }
            e.backward(ms, ga);
        }
        e.optimizer(0.01f, s);
        e.where = "executor graph: eval replay";
        e.hook_forward(0, true);
        for (auto& f : fwd_graph) f();
    }
    CHECK(e.image_reads > 0 && e.image_reads == e.reads, "executor graph: %ld of %ld", e.image_reads, e.reads);
    std::printf("ok executor_forward_graph reads=%ld\n", e.reads);
}

static void capture_without_warmup() {
    Exec e = make();
    const int ga = 2;
    std::vector<std::function<void()>> graph;
    e.d.rec = &graph;
    e.where = "no warmup";
    for (int ms = 0; ms < ga; ++ms) { e.forward(ms); e.backward(ms, ga); }
    e.optimizer(0.01f, 0);
    e.d.rec = nullptr;
    CHECK(e.d.allocs_in_capture == 0 && e.d.fwd.empty(), "allocated inside the capture");
    for (int r = 0; r < 3; ++r) for (auto& f : graph) f();
    CHECK(e.image_reads == 0 && e.reads > 0, "no warmup: %ld image reads", e.image_reads);
    CHECK(e.st.refused && e.captured_refusals == 1, "no warmup: the run must be refused at the captured forward");
    // eager evaluations between the replays (the training step never reads an image again): no late images
    for (int r = 0; r < 2; ++r) {
        e.where = "no warmup: eval"; e.forward(0, true);
        for (auto& f : graph) f();
    }
    CHECK(e.d.fwd.empty() && e.d.tp.empty(), "no warmup: late images allocated for evaluation only");
    CHECK(e.announced == 0, "no warmup: announced images the training step never reads");
    CHECK(e.image_reads == 0, "no warmup: %ld image reads", e.image_reads);
    // an eager evaluation before the capture allocates the images: the captured training step then uses them
    Exec g = make();
    g.where = "eval, then capture without warmup"; g.forward(0, true);
    CHECK(g.announced == 0, "eval first: an evaluation must not announce the images");
    std::vector<std::function<void()>> graph2;
    g.d.rec = &graph2;
    for (int ms = 0; ms < ga; ++ms) { g.forward(ms); g.backward(ms, ga); }
    g.optimizer(0.01f, 0);
    g.d.rec = nullptr;
    CHECK(g.d.allocs_in_capture == 0 && !g.st.refused && g.announced == 1, "eval first: refused=%d announced=%ld",
          g.st.refused ? 1 : 0, g.announced);
    for (int r = 0; r < 3; ++r) { for (auto& f : graph2) f(); g.forward(0, true); }
    CHECK(g.image_reads > 0 && g.image_reads == g.reads, "eval first: %ld of %ld reads from images", g.image_reads,
          g.reads);
    std::printf("ok capture_without_warmup reads=%ld\n", e.reads + g.reads);
}

static void launches() {
    // Launch counts per optimizer step and weight, from the op log: upstream's per-call path (nothing admitted)
    // against the images.
    for (int recompute = 0; recompute < 2; ++recompute)
        for (int ga = 1; ga <= 4; ga *= 2) {
            long counts[2] = {0, 0};
            for (int fork = 0; fork < 2; ++fork) {
                Exec e = make();
                e.recompute = recompute != 0;
                if (!fork) e.st.weights.clear();
                e.step(ga, 0.01f, 0);  // the first step allocates
                e.d.launches.clear();
                e.step(ga, 0.01f, 1);
                long q = 0;
                for (const auto& [k, v] : e.d.launches) if (k != "gemm" && k != "adamw") q += v;
                counts[fork] = q / static_cast<long>(e.all.size());
                CHECK(fork == 0 || e.image_reads == e.reads, "launches: stale image");
            }
            CHECK(counts[0] == ga * (2 * (1 + recompute) + 4), "upstream launches %ld", counts[0]);
            CHECK(counts[1] == 4, "fork launches %ld", counts[1]);
            std::printf("info launches recompute=%d ga=%d upstream=%ld fork=%ld per weight and step\n", recompute, ga,
                        counts[0], counts[1]);
        }
    std::printf("ok launches\n");
}

static void pure() {
    CHECK(!ft::parse_switch(nullptr) && !ft::parse_switch("") && !ft::parse_switch("0") && ft::parse_switch("1"),
          "parse");
    bool threw = false;
    try { (void)ft::parse_switch("yes"); } catch (const std::invalid_argument& ex) {
        threw = std::strstr(ex.what(), "SUROGATE_FORK_FP8_TRAINABLE_CACHE=yes") != nullptr;
    }
    CHECK(threw, "a bad value must throw naming the variable");
    ft::RunFacts r; r.fp8_forward = true; r.fp8_hybrid_backward = true;
    CHECK(ft::run_refusal(r).empty(), "fp8-hybrid on one GPU is accepted");
    r.world_size = 2; CHECK(!ft::run_refusal(r).empty(), "two GPUs are refused");
    r.world_size = 1; r.fp8_hybrid_backward = false; CHECK(!ft::run_refusal(r).empty(), "fp8 forward only is refused");
    const std::size_t g = std::size_t{1} << 30;
    CHECK(ft::margin_bytes(32 * g) == 32 * g / 10 && ft::margin_bytes(8 * g) == 2 * g, "margin");
    CHECK(ft::fits(10 * g, 1 * g, 32 * g) && !ft::fits(4 * g, 1 * g, 32 * g), "fits");
    CHECK(ft::image_bytes(4, 8) == 32 + ft::kStatsFloats * 4, "image bytes");
    CHECK(ft::admission(0, false) == ft::Admission::Ready && ft::admission(0, true) == ft::Admission::Ready &&
          ft::admission(1, false) == ft::Admission::Allocate && ft::admission(1, true) == ft::Admission::RefuseCaptured,
          "admission");
    {
        ft::State s;
        CHECK(!ft::announce(s, ft::Action::RefreshForward, 4) && !ft::announce(s, ft::Action::RefreshBoth, 0) &&
              ft::announce(s, ft::Action::RefreshBoth, 4) && !ft::announce(s, ft::Action::RefreshBoth, 4), "announce");
    }
    ft::Contract c;
    ft::ForwardFacts f;
    CHECK(c.on_forward(f) == ft::Action::RefreshBoth, "ms0");
    f.micro_step = 1; CHECK(c.on_forward(f) == ft::Action::Keep, "ms1 in the window");
    c.on_backward_done(0, 2); CHECK(c.window_open(), "not the last backward");
    c.on_backward_done(1, 2); CHECK(!c.window_open(), "the last backward closes");
    CHECK(c.on_forward(f) == ft::Action::RefreshBoth, "ms1 after a closed window rebuilds");
    f.reduce_loss_on_completion = true; CHECK(c.on_forward(f) == ft::Action::RefreshForward, "eval");
    f.reduce_loss_on_completion = false; f.disable_forward_saves = true;
    CHECK(c.on_forward(f) == ft::Action::RefreshForward, "forward-only");
    f.disable_forward_saves = false; f.decoding = true; CHECK(c.on_forward(f) == ft::Action::RefreshForward, "decode");
    std::printf("ok pure\n");
}

int main() {
    pure();
    eager();
    full_step_graph();
    executor_forward_graph();
    capture_without_warmup();
    launches();
    std::printf("failures %d\n", g_fail);
    return g_fail ? 1 : 0;
}
"""

CHECK_NAMES = ["pure", "eager", "full_step_graph", "executor_forward_graph", "capture_without_warmup", "launches"]


def _compiler():
    for name in (os.environ.get("CXX"), "c++", "g++", "clang++"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def _build(work: Path, header_text: str, tag: str) -> Path:
    compiler = _compiler()
    if compiler is None:
        pytest.skip("the T135 host checks need a C++17 compiler (CXX, c++, g++ or clang++)")
    inc = work / f"inc_{tag}" / "surogate_fork"
    inc.mkdir(parents=True)
    (inc / "fp8_trainable_images.h").write_text(header_text, encoding="utf-8")
    shutil.copy(ARITH, inc / "fp8_frozen_arith.h")
    src = work / f"probe_{tag}.cpp"
    src.write_text(PROBE, encoding="utf-8")
    out = work / f"probe_{tag}"
    flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-variable", "-I", str(inc.parent)]
    result = subprocess.run([compiler, *flags, str(src), "-o", str(out)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-6000:]
    return out


def _run(binary: Path):
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=110)
    return result.returncode, result.stdout


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    work = tmp_path_factory.mktemp("fp8_trainable")
    return _run(_build(work, HEADER.read_text(encoding="utf-8"), "real"))


def test_the_contract_serves_current_images_in_every_call_order(probe):
    code, out = probe
    assert code == 0, out[-4000:]
    ok = [line.split()[1] for line in out.splitlines() if line.startswith("ok ")]
    assert ok == CHECK_NAMES, out
    assert "FAIL" not in out


def test_launch_counts_per_step(probe):
    _, out = probe
    rows = re.findall(r"info launches recompute=(\d) ga=(\d) upstream=(\d+) fork=(\d+)", out)
    assert len(rows) == 6
    for rc, ga, up, fork in rows:
        assert int(up) == int(ga) * (2 * (1 + int(rc)) + 4) and int(fork) == 4


MUTATIONS = {
    # no rebuild at micro-step 0 while the window looks open: the images of the previous step are read
    "no_ms0_rebuild": ("if (f.micro_step == 0 || !mWindowOpen) {", "if (!mWindowOpen) {"),
    # evaluation forwards keep the images: an executor graph replayed for an evaluation reads stale ones
    "eval_keeps": ("            ++mGeneration;\n            return Action::RefreshForward;",
                   "            return Action::Keep;"),
}


# mutation -> the word its failure message must carry
ADMISSION_MUTATIONS = {
    # a capture that needs the first images is not refused: a later eager evaluation allocates them
    "captured_first_not_refused": ("return capturing ? Admission::RefuseCaptured : Admission::Allocate;",
                                   "return capturing ? Admission::Ready : Admission::Allocate;", "late images"),
    # the line is printed by a forward that is not training (an evaluation before the first step)
    "announce_at_eval": ("if (st.logged || action != Action::RefreshBoth || built == 0) return false;",
                         "(void)action; if (st.logged || built == 0) return false;", "must not announce"),
}


@pytest.mark.parametrize("name", sorted(ADMISSION_MUTATIONS))
def test_the_probe_sees_a_broken_admission(tmp_path, name):
    old, new, word = ADMISSION_MUTATIONS[name]
    text = HEADER.read_text(encoding="utf-8")
    assert text.count(old) == 1, name
    code, out = _run(_build(tmp_path, text.replace(old, new), name))
    assert code != 0 and word in out, out[-3000:]


def test_the_executor_follows_the_admission():
    cpp = flat(FORK_CPP)
    assert "const ft::Admission admission = ft::admission(missing, capturing);" in cpp
    assert "if (admission == ft::Admission::RefuseCaptured) { refuse();" in cpp
    assert "if (admission == ft::Admission::Allocate) {" in cpp
    assert "ft::rebuild(ops, st.weights, action, admission == ft::Admission::Allocate);" in cpp
    assert "if (ft::announce(st, action, built)) {" in cpp
    assert "st.logged" not in cpp


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_the_probe_sees_a_broken_contract(tmp_path, name):
    old, new = MUTATIONS[name]
    text = HEADER.read_text(encoding="utf-8")
    assert text.count(old) == 1, name
    code, out = _run(_build(tmp_path, text.replace(old, new), name))
    assert code != 0 and "stale" in out, out[-3000:]


def flat(path: Path) -> str:
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))


def test_the_per_call_path_the_images_reproduce_is_pinned():
    recipe = flat(RECIPE)
    # forward: abs_max + quantize_with_abs_max of the BF16 weight, only for a BF16 weight
    assert "} else if (ctx.weight->DType == ETensorDType::BF16) {" in recipe
    assert ("abs_max(weight_fp8.abs_max(), *ctx.weight, static_cast<long>(N) * K, rs.DeviceProp, ctx.stream); "
            "quantize_with_abs_max(weight_fp8, weight_fp8.scale(), *ctx.weight, weight_fp8.abs_max(), "
            "static_cast<long>(N) * K, rs.DeviceProp, ctx.stream);") in recipe
    # the cached image is consumed by the first branch, with its own scale
    assert ("if (ctx.cached_weight && ctx.cached_weight->Data && ctx.cached_weight->DType == ETensorDType::FP8_E4M3) {"
            in recipe)
    # dgrad: quantize, transpose, scale copy; a (K, N) cache is read as W^T
    assert ("abs_max(weight_e4m3.abs_max(), *ctx.weight, static_cast<long>(N) * K, rs.DeviceProp, ctx.stream); "
            "quantize_with_abs_max(weight_e4m3, weight_e4m3.scale(), *ctx.weight, weight_e4m3.abs_max(), "
            "static_cast<long>(N) * K, rs.DeviceProp, ctx.stream);") in recipe
    assert ("transpose(weight_tp, weight_e4m3, N, K, ctx.stream); // Copy scale (transpose doesn't change it) "
            "cudaMemcpyAsync(weight_tp.scale(), weight_e4m3.scale(), sizeof(float), cudaMemcpyDeviceToDevice, "
            "ctx.stream);") in recipe
    assert ("(cached_is_fp8 && cached_fp8->Rank == 2 && cached_fp8->Sizes[0] == K && cached_fp8->Sizes[1] == N);"
            in recipe)
    # the weight scale is JIT: no delayed quantizer touches a weight (only inputs and gradients)
    assert recipe.count("quantize_with_delayed_scale(") >= 1
    assert "quantize_with_delayed_scale( weight" not in recipe and "*ctx.weight, scaling_state" not in recipe


def test_the_fork_issues_the_same_kernels():
    cpp = flat(FORK_CPP)
    assert "::abs_max(img.abs_max(), w, static_cast<long>(w.nelem()), rs.DeviceProp, stream);" in cpp
    assert ("quantize_with_abs_max(img, img.scale(), w, img.abs_max(), static_cast<long>(w.nelem()), rs.DeviceProp, "
            "stream);") in cpp
    assert ("::transpose(image(name, true), img, static_cast<int>(img.Sizes[0]), static_cast<int>(img.Sizes[1]), "
            "stream);") in cpp
    assert ("cudaMemcpyAsync(image(name, true).scale(), image(name, false).scale(), sizeof(float), "
            "cudaMemcpyDeviceToDevice, stream)") in cpp
    assert "ExecutorOps ops{mFP8WeightCache, mFP8WeightCacheT, mWeights, mRunState, mRunState.MainStream};" in cpp
    assert "for_each_fp8_cacheable_weight(/*backward=*/false, {}, collect);" in cpp
    assert "for_each_fp8_cacheable_weight(/*backward=*/true, {}, collect);" in cpp
    assert "c.trainable = mWeights.is_trainable(name);" in cpp and "c.transient = mWeights.work_is_transient(name);" in cpp
    assert "c.bf16 = w.DType == ETensorDType::BF16;" in cpp
    # Tensor::STATS_FLOATS, as the header assumes
    assert "static constexpr long STATS_FLOATS = 8;" in flat(TENSOR)


def test_the_dispatch_reads_only_initialized_entries():
    pat = "it->second.initialized && it->second.weight.Data"
    assert flat(MATMUL).count(pat) >= 3  # forward, dgrad W^T, T35's forward image
    assert flat(SWIGLU).count(pat) >= 2


def test_upstream_caches_keep_refusing_trainable_weights():
    cache = flat(CACHE)
    # nothing upstream writes or invalidates a trainable entry; the fork owns them
    assert cache.count("if (!mWeights.has(name) || mWeights.is_trainable(name)) { return nullptr; }") >= 2  # FP8 forward and W^T (and FP4)
    assert "!mWeights.is_trainable(name) && !mWeights.work_is_transient(name);" in cache
    # only block weights are enumerated: an LM head never gets a trainable image (N1i-5 is not built)
    assert "auto op_kind = matmul_op_from_weight(weight_name, layer_idx); if (!op_kind.has_value()) { continue; }" in cache
    utils = flat(UTILS)
    assert ("std::optional<modules::MatmulOp> matmul_op_from_weight(std::string_view name, int& layer_idx) { "
            "std::string field; if (!parse_block_param(name, layer_idx, field)) { return std::nullopt; }") in utils


def test_the_hooks_sit_where_the_contract_needs_them():
    ge = flat(GRAPH_EXEC)
    # before the forward runs (after the decode branch returned), outside any executor-graph capture, and inside the
    # try whose catch restores the save list, the request context and the bindings when the hook throws (a bad
    # switch value, a CUDA error, a refused allocation)
    assert ("try { fork_fp8_trainable_forward(request, comm.world_size()); // fork ledger T135: rebuild the trainable "
            "FP8 images execute_forward(request.batch, request.sequence, comm, request.full_forward, "
            "request.forward_hook, request.micro_step); } catch (...) { if (request.disable_forward_saves) "
            "mCompiledExecutor->set_save_list(&mSaveList);") in ge
    assert ("/*skip_zeroing=*/true); mCompiledExecutor->set_execution_request_context(nullptr); "
            "mCompiledExecutor->set_runtime_bindings(nullptr); mActiveExecutionRequest = nullptr; "
            "fork_fp8_trainable_backward_done(request); // fork ledger T135") in ge
    assert ge.count("fork_fp8_trainable_") == 2
    assert "#include \"surogate_fork/fp8_trainable_images.h\" // fork ledger T135" in ge
    h = flat(GRAPH_EXEC_H)
    assert "std::shared_ptr<surogate_fork::fp8_trainable::State> mForkFp8Trainable;" in h
    assert "/src/fp8_trainable_images.cpp\")   # T135" in CMAKE.read_text(encoding="utf-8")
    # the eval request is the one forward that sets reduce_loss_on_completion; training forwards do not
    prof = flat(PROFILE)
    eval_req = prof[prof.index("ExecutionRequest CausalLMExecutionProfile::make_eval_request"):]
    eval_req = eval_req[: eval_req.index("ExecutionRequest CausalLMExecutionProfile::make_backward_request")]
    assert "request.reduce_loss_on_completion = true;" in eval_req
    fwd_req = prof[prof.index("ExecutionRequest CausalLMExecutionProfile::make_forward_request"):]
    fwd_req = fwd_req[: fwd_req.index("ExecutionRequest CausalLMExecutionProfile::make_eval_request")]
    assert "reduce_loss_on_completion" not in fwd_req and "grad_accum_steps" not in fwd_req
