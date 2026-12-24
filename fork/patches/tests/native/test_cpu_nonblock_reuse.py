"""Ledger topic T92 (cpu_training: non-block weights gathered once per content, non-block gradients copied once).

SUROGATE_FORK_CPU_NONBLOCK_REUSE (surogate_fork/nonblock_reuse.h) changes two upstream functions:
DslWeightManager::gather_non_block skips a conversion when the device work buffer still holds the same master at the
same version, and DslGradStore::offload_non_block_grads copies the non-block gradients to the host on the last
micro-step only. The probe compiles the header as host C++ and replays micro-steps, evaluations, optimizer steps,
checkpoint loads and a step that ends early against a model of the staging buffer and of the host gradients (with the
real T13 recorder, host_grad_overwrites.h). The oracle is independent of the version logic: every read checks that
the buffer holds the master it is read as, at the master's current write generation, and the host gradients the
optimizer reads are compared byte for byte with upstream's sequence. The pins check that the hooks in the two upstream
files are the code the probe models. Speed, PCIe bytes and gradients on a GPU are unverified: fork/docs/performance.md
gives the 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
WM = REPO / "csrc/src/runtime/dsl/dsl_weight_manager.cpp"
WM_H = REPO / "csrc/src/runtime/dsl/dsl_weight_manager.h"
GS = REPO / "csrc/src/runtime/dsl/dsl_grad_store.cpp"
GS_H = REPO / "csrc/src/runtime/dsl/dsl_grad_store.h"
PROFILE = REPO / "csrc/src/runtime/executor/causal_lm_execution_profile.cpp"
LOSS = REPO / "csrc/src/runtime/ops/fused_lm_head_loss.cpp"
FORK_INCLUDE = REPO / "fork/native/include"
ENV = "SUROGATE_FORK_CPU_NONBLOCK_REUSE"

PROBE = r"""
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "surogate_fork/nonblock_reuse.h"
#include "surogate_fork/host_grad_overwrites.h"

using namespace surogate_fork::nonblock_reuse;

// ---------------------------------------------------------------- weights
struct Master { int id; int dtype; std::size_t elems; int gen = 0; };   // gen: bumped by every write
struct Buffer { int master = -1; int gen = -1; };                         // what the device bytes are
struct Entry { const char* name; Master* master; Buffer* work; };

struct Manager {
    Mode mode;
    bool resident_nonblock = false;
    int version = 0;
    StagingContents staging;
    long converts = 0, bytes = 0, skips = 0, bad_reads = 0;
    int events[3] = {0, 1, 2};

    // DslWeightManager::gather_non_block under cpu_training without resident_nonblock (upstream never version-skips).
    void gather(Entry& e, void* event, bool capturing = false) {
        const bool track = !resident_nonblock && mode.gather;
        if (track) {
            if (capturing) {
                staging.forget_work(e.work);
            } else if (staging.holding(e.work, e.master, e.master->dtype, e.master->elems, version)) {
                ++skips;
                return;
            }
        }
        e.work->master = e.master->id;
        e.work->gen = e.master->gen;
        ++converts;
        bytes += static_cast<long>(e.master->elems) * 2;
        if (track && !capturing) staging.record(e.work, e.master, e.master->dtype, e.master->elems, version, event);
    }
    void read(const Entry& e) {
        if (e.work->master != e.master->id || e.work->gen != e.master->gen) ++bad_reads;
    }
    // get_master: the caller may write the master.
    Master& get_master(Entry& e) { staging.forget_master(e.master); return *e.master; }
    void invalidate() { ++version; }
    void iterate_tensors() { staging.forget_all(); }
    void reset_gathers() { staging.forget_all(); }
};

struct Model {
    Master emb, head, norm;
    Buffer shared, norm_buf;
    Entry E, H, N;
    Manager m;
    bool tied;
    int chunks;
    Model(Mode mode, bool tied_, int chunks_)
        : emb{1, 0, 1000}, head{2, 0, 1000}, norm{3, 0, 10}, tied(tied_), chunks(chunks_) {
        E = {"embedding", &emb, &shared};
        H = {"lm_head", tied ? &emb : &head, &shared};
        N = {"final_norm", &norm, &norm_buf};
        m.mode = mode;
    }
    void* ev(int i) { return &m.events[i]; }
    // One micro-step: add_forward_weight_groups, the fused loss, add_backward_weight_groups (lm_head with
    // lmhead_chunks <= 1, else the backward fused loss), as causal_lm_execution_profile.cpp and fused_lm_head_loss.cpp.
    void forward(bool) {
        m.gather(E, ev(0)); m.gather(N, ev(1));
        m.read(E);          // embedding lookup
        m.read(N);          // final norm
        m.gather(H, ev(2)); m.read(H);  // fused loss forward
    }
    void backward() {
        m.gather(N, ev(1));
        if (chunks <= 1) m.gather(H, ev(2));
        if (chunks > 1) m.gather(H, ev(2));  // dispatch_fused_lm_head_loss_backward
        m.read(H);          // dX = dlogits @ W
        m.read(N);
    }
    void optimizer_step() {
        // The CPU AdamW writes every master (embedding once when tied) through pointers it may have taken at an
        // earlier step, so only invalidate() tells the manager.
        emb.gen++;
        if (!tied) head.gen++;
        norm.gen++;
        m.invalidate();
    }
};

static void weights(const char* label, Mode mode, bool tied, int chunks, int ga, int steps, bool eval_between,
                    bool load_mid, bool init_mid, bool capture_mid) {
    Model x(mode, tied, chunks);
    long per_step_converts = 0;
    for (int s = 0; s < steps; ++s) {
        long before = x.m.converts;
        for (int k = 0; k < ga; ++k) { x.forward(true); x.backward(); }
        x.optimizer_step();
        per_step_converts = x.m.converts - before;
        if (eval_between) { x.forward(false); x.forward(false); }
        if (load_mid && s == 0) {  // a checkpoint load writes every master through iterate_tensors, no invalidate
            x.m.iterate_tensors();
            x.emb.gen++; x.head.gen++; x.norm.gen++;
        }
        if (init_mid && s == 0) {  // init_weights writes through get_master, no invalidate
            x.m.get_master(x.E).gen++;
            x.m.get_master(x.N).gen++;
            if (!tied) x.m.get_master(x.H).gen++;
        }
        if (capture_mid && s == 0) {  // a capture records the gather without the skip; reset_gathers follows
            x.m.gather(x.H, x.ev(2), /*capturing=*/true);
            x.m.reset_gathers();
            x.shared.master = 99;  // a replay leaves the buffer in whatever state the graph ends in
        }
    }
    std::printf("weights %s converts %ld bytes %ld skips %ld bad %ld per_step %ld\n", label, x.m.converts,
                x.m.bytes, x.m.skips, x.m.bad_reads, per_step_converts);
}

// ---------------------------------------------------------------- gradients
struct Grads {
    // Host gradient buffers: block (written by a full copy at micro-step 0), unreached (no copy: T13 zeroes it),
    // embedding, lm_head (tied: one buffer for both names), final norm.
    std::vector<unsigned char> h_block, h_unreached, h_emb, h_head, h_norm;
    std::vector<unsigned char> d_emb, d_head, d_norm;  // device accumulators
    surogate_fork::HostGradOverwrites rec;
    bool tied;
    Mode mode;
    bool last = false, pending = false;
    int micro = 0;
    long d2h = 0;
    std::size_t zeroed = 0;
    Grads(Mode m, bool tied_, bool upstream_memset)
        : h_block(64, 0xAA), h_unreached(32, 0xBB), h_emb(48, 0xCC), h_head(48, 0xDD), h_norm(8, 0xEE),
          d_emb(48, 0), d_head(48, 0), d_norm(8, 0), rec(upstream_memset), tied(tied_), mode(m) {
        rec.add(h_block.data(), h_block.size());
        rec.add(h_unreached.data(), h_unreached.size());
        rec.add(h_emb.data(), h_emb.size());
        if (!tied) rec.add(h_head.data(), h_head.size()); else rec.add(h_emb.data(), h_emb.size());
        rec.add(h_norm.data(), h_norm.size());
    }
    std::vector<unsigned char>& dev_head() { return tied ? d_emb : d_head; }
    std::vector<unsigned char>& host_head() { return tied ? h_emb : h_head; }
    void copy(std::vector<unsigned char>& dst, const std::vector<unsigned char>& src) {
        zeroed += rec.before_copy(dst.data(), src.size());
        std::memcpy(dst.data(), src.data(), src.size());
        d2h += static_cast<long>(src.size());
    }
    void start(int k, int total) {
        micro = k; last = (k == total - 1);
        if (k == 0) {
            std::fill(d_emb.begin(), d_emb.end(), 0); std::fill(d_head.begin(), d_head.end(), 0);
            std::fill(d_norm.begin(), d_norm.end(), 0);
            rec.begin_step();
        } else {
            zeroed += rec.zero_rest();
        }
    }
    void backward(int step, int k) {
        for (std::size_t i = 0; i < d_emb.size(); ++i) d_emb[i] = static_cast<unsigned char>(d_emb[i] + 3 * k + i + step);
        for (std::size_t i = 0; i < d_head.size(); ++i) d_head[i] = static_cast<unsigned char>(d_head[i] + 5 * k + i + 7 * step);
        for (std::size_t i = 0; i < d_norm.size(); ++i) d_norm[i] = static_cast<unsigned char>(d_norm[i] + k + 1 + step);
        if (k == 0) {  // block gradients: a full D2H at micro-step 0 (offload_layer_grads)
            std::vector<unsigned char> blk(64, static_cast<unsigned char>(step + 1));
            copy(h_block, blk);
        }
    }
    // DslGradStore::offload_non_block_grads with fork_last; names in mParamOrder order (sorted).
    void offload(bool fork_last = false) {
        const bool defer = !fork_last && defer_grad_copies(mode, 1, last);
        pending = defer;
        CopyDedupe seen;
        struct N { std::vector<unsigned char>* host; std::vector<unsigned char>* dev; };
        N names[3] = {{&h_emb, &d_emb}, {&h_norm, &d_norm}, {&host_head(), &dev_head()}};  // embedding, final_norm, lm_head
        for (auto& n : names) {
            if (defer) { zeroed += rec.before_copy(n.host->data(), n.dev->size()); continue; }
            if (mode.grads && !seen.first(n.host->data(), n.dev->data(), n.dev->size())) continue;
            copy(*n.host, *n.dev);
        }
    }
    void wait_all_offloads() {
        if (pending) offload(true);
        zeroed += rec.zero_rest();
    }
    std::string host() const {
        std::string s;
        for (const auto* v : {&h_block, &h_unreached, &h_emb, &h_head, &h_norm})
            for (unsigned char c : *v) { char b[4]; std::snprintf(b, sizeof b, "%02x", c); s += b; }
        return s;
    }
};

static void grads(const char* label, Mode mode, bool tied, bool upstream_memset, int ga, int ran, int steps) {
    Grads g(mode, tied, upstream_memset);
    std::string digest;
    for (int s = 0; s < steps; ++s) {
        for (int k = 0; k < ran; ++k) { g.start(k, ga); g.backward(s, k); g.offload(); }
        g.wait_all_offloads();   // the optimizer reads the host gradients after this
        digest += g.host() + "|";
    }
    std::printf("grads %s d2h %ld zeroed %zu host %s\n", label, g.d2h, g.zeroed, digest.c_str());
}

int main(int argc, char** argv) {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "parse") {
        const char* values[] = {"1", "0", "gather", "grads", "", "true", " 1", "GATHER", "2"};
        for (const char* v : values) {
            try { Mode m = parse_mode(v); std::printf("parse [%s] %d %d\n", v, m.gather, m.grads); }
            catch (const std::invalid_argument&) { std::printf("parse [%s] refused\n", v); }
        }
        Mode m = parse_mode(nullptr);
        std::printf("parse [null] %d %d\n", m.gather, m.grads);
        try { Mode e = mode(); std::printf("env %d %d\n", e.gather, e.grads); }
        catch (const std::invalid_argument& e) { std::printf("env refused %s\n", e.what()); }
        std::printf("defer %d %d %d %d\n", defer_grad_copies(Mode{}, 1, false), defer_grad_copies(Mode{}, 1, true),
                    defer_grad_copies(Mode{}, 2, false), defer_grad_copies(Mode{true, false}, 1, false));
        return 0;
    }
    const Mode up{false, false}, fork{}, only_gather{true, false}, only_grads{false, true};
    for (int tied = 0; tied < 2; ++tied) {
        for (int chunks : {1, 4}) {
            for (int ga : {1, 4}) {
                char label[96];
                for (auto [name, mode] : {std::pair{"up", up}, std::pair{"fork", fork}, std::pair{"gather", only_gather}}) {
                    std::snprintf(label, sizeof label, "%s_t%d_c%d_ga%d", name, tied, chunks, ga);
                    weights(label, mode, tied, chunks, ga, 3, false, false, false, false);
                    std::snprintf(label, sizeof label, "%s_t%d_c%d_ga%d_eval_load", name, tied, chunks, ga);
                    weights(label, mode, tied, chunks, ga, 3, true, true, false, false);
                    std::snprintf(label, sizeof label, "%s_t%d_c%d_ga%d_init", name, tied, chunks, ga);
                    weights(label, mode, tied, chunks, ga, 3, true, false, true, false);
                    std::snprintf(label, sizeof label, "%s_t%d_c%d_ga%d_capture", name, tied, chunks, ga);
                    weights(label, mode, tied, chunks, ga, 3, true, false, false, true);
                }
            }
        }
    }
    for (int tied = 0; tied < 2; ++tied) {
        for (int memset = 0; memset < 2; ++memset) {
            for (auto [ga, ran] : {std::pair{1, 1}, std::pair{2, 2}, std::pair{4, 4}, std::pair{4, 3}}) {
                char label[96];
                for (auto [name, mode] : {std::pair{"up", up}, std::pair{"fork", fork}, std::pair{"grads", only_grads}}) {
                    std::snprintf(label, sizeof label, "%s_t%d_m%d_ga%d_ran%d", name, tied, memset, ga, ran);
                    grads(label, mode, tied, memset, ga, ran, 3);
                }
            }
        }
    }
    return 0;
}
"""


def compiler():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("c++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler to build the T92 probe")
    return cxx


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    work = tmp_path_factory.mktemp("nonblock_reuse")
    (work / "probe.cpp").write_text(PROBE, encoding="utf-8")
    build = subprocess.run([compiler(), "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{FORK_INCLUDE}",
                            str(work / "probe.cpp"), "-o", str(work / "probe")],
                           capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    return work / "probe"


def run(probe, *args, env=None):
    base = {k: v for k, v in os.environ.items() if k != ENV}
    return subprocess.run([str(probe), *args], capture_output=True, text=True, timeout=30, check=True,
                          env={**base, **(env or {})}).stdout


@pytest.fixture(scope="module")
def results(probe):
    weights, grads = {}, {}
    for line in run(probe).splitlines():
        kind, label, *rest = line.split()
        fields = dict(zip(rest[0::2], rest[1::2]))
        (weights if kind == "weights" else grads)[label] = fields
    return weights, grads


def test_switch(probe):
    lines = run(probe, "parse").splitlines()
    got = {line.split("[")[1].split("]")[0]: line.split("] ")[1] for line in lines if line.startswith("parse")}
    assert got == {"1": "1 1", "0": "0 0", "gather": "1 0", "grads": "0 1", "": "1 1", "true": "refused",
                   " 1": "refused", "GATHER": "refused", "2": "refused", "null": "1 1"}
    assert "env 1 1" in lines  # default: both parts on
    assert "defer 1 0 0 0" in lines  # one GPU and not the last micro-step, and only with the gradient part
    assert "env 0 0" in run(probe, "parse", env={ENV: "0"}).splitlines()
    refused = run(probe, "parse", env={ENV: "yes"})
    assert "env refused" in refused and f"{ENV}=yes is not accepted: expected 1, 0, gather or grads" in refused
    assert "env 1 1" in run(probe, "parse", env={ENV: ""}).splitlines()  # empty is unset, as for the siblings


def test_every_read_sees_the_master_it_reads(results):
    weights, _ = results
    assert len(weights) == 2 * 2 * 2 * 3 * 4
    for label, f in weights.items():
        assert f["bad"] == "0", label


def test_conversions_removed_per_micro_step(results):
    weights, _ = results
    for tied in (0, 1):
        for chunks in (1, 4):
            for ga in (1, 4):
                up = weights[f"up_t{tied}_c{chunks}_ga{ga}"]
                fork = weights[f"fork_t{tied}_c{chunks}_ga{ga}"]
                only = weights[f"gather_t{tied}_c{chunks}_ga{ga}"]
                # Upstream converts embedding, final norm, lm_head, final norm, lm_head in every micro-step.
                assert int(up["per_step"]) == 5 * ga and up["skips"] == "0"
                # Untied: the embedding and lm_head take turns in the shared buffer, so each converts once per
                # micro-step; the final norm has a buffer of its own and converts once per optimizer step. Tied: the
                # shared buffer holds the one master all step, so it converts once per optimizer step as well.
                assert int(fork["per_step"]) == (2 if tied else 2 * ga + 1)
                assert only == fork  # the gradient part does not touch the gathers
                # Bytes over 3 steps: the probe's embedding and lm_head have 1000 elements, the norm 10, BF16 copies.
                assert int(up["bytes"]) == 3 * ga * (3 * 2000 + 2 * 20)
                assert int(fork["bytes"]) == 3 * ((2000 + 20) if tied else (ga * 2 * 2000 + 20))


def test_loads_initialisation_and_captures_force_a_conversion(results):
    weights, _ = results
    for label, f in weights.items():
        variant = next((v for v in ("_eval_load", "_init", "_capture") if label.endswith(v)), None)
        if label.startswith("fork") and variant:
            assert f["bad"] == "0", label
            assert int(f["converts"]) > int(weights[label[: -len(variant)]]["converts"]), label


def test_host_gradients_the_optimizer_reads_are_upstreams(results):
    _, grads = results
    assert len(grads) == 2 * 2 * 4 * 3
    for label, f in grads.items():
        if label.startswith("up_"):
            continue
        twin = grads["up_" + label.split("_", 1)[1]]
        assert f["host"] == twin["host"], label
        # T13 never zeroes more than upstream's sequence does (the non-block buffers are covered by the last copy).
        assert int(f["zeroed"]) <= int(twin["zeroed"]), label


def test_device_to_host_bytes(results):
    _, grads = results
    emb, head, norm, block = 48, 48, 8, 64
    for tied in (0, 1):
        for memset in (0, 1):
            for ga, ran in ((1, 1), (2, 2), (4, 4), (4, 3)):
                key = f"t{tied}_m{memset}_ga{ga}_ran{ran}"
                up, fork = grads["up_" + key], grads["fork_" + key]
                nonblock = emb + head + norm  # tied: the same 48 bytes go down twice upstream
                assert int(up["d2h"]) == 3 * (block + ran * nonblock)
                once = emb + norm + (0 if tied else head)
                assert int(fork["d2h"]) == 3 * (block + once)  # a step that ends early copies in wait_all_offloads


def body(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return " ".join(text[match.start(): end + 1].split())
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def test_a_wrong_value_fails_when_the_streaming_buffers_are_allocated():
    """The value is read in fork_init_streaming, before the multi-GPU return, not first in the first forward."""
    init = body(REPO / "fork/native/src/cpu_grad_store_fork.cpp", r"void DslGradStore::fork_init_streaming\(")
    call = "(void)surogate_fork::nonblock_reuse::mode();"
    assert init.index(call) < init.index("if (mConfig.num_shards != 1) return;")


def test_gather_hook_is_the_modelled_code():
    text = WM.read_text(encoding="utf-8")
    assert '#include "surogate_fork/nonblock_reuse.h"' in text
    gather = body(WM, r"void DslWeightManager::gather_non_block\(")
    assert ("const bool fork_track = mConfig.cpu_training && !mConfig.resident_nonblock && !entry->master_sharded && "
            "surogate_fork::nonblock_reuse::mode().gather;") in gather
    assert "mForkStaging->forget_work(entry->work.Data);" in gather
    assert ("CUDA_CHECK(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(held->event), 0)); return;") in gather
    # The skip is decided before upstream's checks and conversion; the record follows the conversion and its event.
    assert gather.index("const bool capturing = stream_capturing(stream);") < gather.index("fork_track") < \
        gather.index("status.version == mVersion")
    tail = gather[gather.rindex("convert_to_work(entry->master, work, stream);"):]
    assert tail.index("cudaEventRecord(status.done_event, stream)") < tail.index("mForkStaging->record(work.Data,")
    assert "mVersion, status.done_event);" in tail
    # The sharded branch returns before the record (fork_track is false there anyway).
    assert gather.index("if (entry->master_sharded) {") < gather.rindex("mForkStaging->record(")
    # Every write path the manager sees forgets.
    assert "if (mForkStaging) mForkStaging->forget_master(it->second.master.Data);" in body(
        WM, r"Tensor& DslWeightManager::get_master\(")
    assert "if (mForkStaging) mForkStaging->forget_master(entry.master.Data);" in body(
        WM, r"void DslWeightManager::synchronize_master\(")
    for sig in (r"void DslWeightManager::reset_gathers\(", r"void DslWeightManager::iterate_tensors\(",
                r"std::size_t DslWeightManager::release_storage_for_persistent_arena\(",
                r"void DslWeightManager::restore_released_storage\(",
                r"DslWeightManager::rebind_to_persistent_arena\("):
        assert "if (mForkStaging) mForkStaging->forget_all();" in body(WM, sig), sig
    assert "++mVersion;" in body(WM, r"void DslWeightManager::invalidate\(")
    header = WM_H.read_text(encoding="utf-8")
    assert "std::shared_ptr<surogate_fork::nonblock_reuse::StagingContents> mForkStaging;" in header


def test_grad_hook_is_the_modelled_code():
    assert '#include "surogate_fork/nonblock_reuse.h"' in GS.read_text(encoding="utf-8")
    offload = body(GS, r"void DslGradStore::offload_non_block_grads\(")
    assert ("const bool fork_defer = !fork_last && surogate_fork::nonblock_reuse::defer_grad_copies(fork_mode, "
            "mConfig.num_shards, mIsLastMicroStep);") in offload
    assert "mForkNonBlockD2HPending = fork_defer;" in offload
    assert ("if (fork_defer) { mHostOverwrites->before_copy(cpu_it->second.Data, grad_it->second.bytes()); "
            "continue; }") in offload
    assert ("if (fork_mode.grads && !fork_seen.first(cpu_it->second.Data, grad_it->second.Data, "
            "grad_it->second.bytes())) { continue; }") in offload
    assert offload.index("if (fork_defer)") < offload.index("if (mMicroStep == 0)")
    wait = body(GS, r"void DslGradStore::wait_all_offloads\(")
    assert "if (mForkNonBlockD2HPending) offload_non_block_grads(stream, /*fork_last=*/true);" in wait
    assert wait.index("offload_non_block_grads(stream") < wait.index("cudaStreamSynchronize(stream)") < \
        wait.index("mHostOverwrites->zero_rest();")
    start = body(GS, r"void DslGradStore::start_micro_step\(")
    assert "mIsLastMicroStep = (micro_step == total_steps - 1);" in start
    assert "void offload_non_block_grads(cudaStream_t stream, bool fork_last = false);" in GS_H.read_text(encoding="utf-8")


def test_premises():
    # The gathers the probe replays.
    profile = PROFILE.read_text(encoding="utf-8")
    for line in ('request.gather_before_forward_weight_groups.push_back("embeddings");',
                 'request.gather_before_forward_weight_groups.push_back("final_norm");',
                 'request.gather_before_backward_weight_groups.push_back("final_norm");',
                 'request.gather_before_backward_weight_groups.push_back("lm_head");'):
        assert line in profile, line
    assert "if (options.LMHeadChunks <= 1) {" in profile
    loss = LOSS.read_text(encoding="utf-8")
    assert loss.count("mWeightManager->gather_lm_head(*mComm, mRunState.MainStream);") == 4
    # cpu_training shares one staging buffer for embedding and lm_head and never version-skips upstream.
    wm = WM.read_text(encoding="utf-8")
    assert '"embedding_lm_head_work_shared"' in wm
    assert "(!mConfig.cpu_training || mConfig.resident_nonblock) && status.version == mVersion" in wm
    assert "head.work = embedding.work;" in wm and "head.master = embedding.master;" in wm
    # cpu_training runs without CUDA graphs, so the capture branch is a guard.
    binding = (REPO / "csrc/src/binding/binding.cpp").read_text(encoding="utf-8")
    assert ".UseCudaGraphs = cpu_training ? false : use_cuda_graphs," in binding
    # The only caller of offload_non_block_grads is the end of the backward; the CPU step waits first.
    backward = (REPO / "csrc/src/runtime/executor/compiled_ops_execute_backward.cpp").read_text(encoding="utf-8")
    assert "mGrads.offload_non_block_grads(mRunState.MainStream);" in backward
    adam = (REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp").read_text(encoding="utf-8")
    step = body(REPO / "csrc/src/runtime/optimizers/adamw_8bit_optimizer.cpp",
                r"void AdamW8BitOptimizer::step_cpu_streaming\(")
    assert step.index("model.mGrads->wait_all_offloads(stream);") < step.index("cpu_gradient_norm_squared(")
    assert "wait_all_offloads" in adam
