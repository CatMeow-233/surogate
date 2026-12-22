"""Ledger topic T67 (the per-lane logit_bias and token_counts tables as a pool of columns), runnable without CUDA.

persistent_layout (csrc/src/serve/family/impl/runtime/layouts_impl.h) lays out `sampling token counts` (I32) and
`sampling logit bias` (FP32) as [token_domain, max_concurrency]. With SUROGATE_FORK_SERVE_SAMPLING_ROW_POOL=K both
have min(K, max_concurrency) columns, handed to a request only when it has a logit_bias or a nonzero penalty
(surogate_fork/sampling_row_pool.h); a request that needs one while all are held is refused by can_admit_lane and
stays queued.

Three probes, all host C++:
- the pool: per-lane mode is column = lane; pooled mode hands out distinct columns, refuses only when all are held,
  gives them back, and a random admission schedule that asks `admits` first never throws;
- bit identity: sampling_suppressed and sampling_adjusted_logit are cut out of ops/kernel/sampling_device.cuh as they
  stand and run on a schedule of requests (with and without bias and penalties, lanes reused, preemptions) once
  through upstream's per-lane tables and once through a pool of fewer columns, with the counts updated as the
  sampler's atomicAdd does; every adjusted logit of every step must be bitwise equal;
- the table bytes at 128 lanes for the two Qwen geometries.
The pins check the hooks in layouts_impl.h, program.h and program_impl.h, and the premises: the sampler and the
speculative round read both tables only through nullable SamplingConfig pointers, and install_sampling's penalty test
is the one sampling_row_pool::needs_row applies. Startup bytes on the card are GPU-unverified; fork/docs/performance.md
gives the 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
RUNTIME = REPO / "csrc/src/serve/family/impl/runtime"
LAYOUTS = RUNTIME / "layouts_impl.h"
PROGRAM_H = RUNTIME / "program.h"
PROGRAM = RUNTIME / "program_impl.h"
SAMPLER = REPO / "csrc/src/serve/ops/kernel/sampling_device.cuh"
KERNELS = REPO / "csrc/src/serve/ops/kernel"


def definition(path: Path, signature: str) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(signature + r"[^;{]*\{", text)
    assert match, f"{path.relative_to(REPO)}: no definition matching {signature!r}"
    depth = 1
    for end in range(match.end(), len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0:
            return text[match.start() : end + 1]
    raise AssertionError(f"{path.relative_to(REPO)}: unbalanced braces after {signature!r}")


def squash(text: str) -> str:
    return " ".join(text.split())


def compiler():
    found = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not found:
        pytest.skip("no C++ compiler to build the probes")
    return found


def build_and_run(tmp_path_factory, name: str, source: str) -> str:
    work = tmp_path_factory.mktemp(name)
    (work / "probe.cpp").write_text(source, encoding="utf-8")
    build = subprocess.run([compiler(), "-std=c++20", "-O1", "-ffp-contract=off", f"-I{FORK_INCLUDE}",
                            str(work / "probe.cpp"), "-o", str(work / "probe")],
                           capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]
    run = subprocess.run([str(work / "probe")], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    return run.stdout


POOL_PROBE = r"""
#include <cstdio>
#include <random>
#include <set>
#include "surogate_fork/sampling_row_pool.h"
using namespace surogate_fork::sampling_row_pool;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %d: %s\n", __LINE__, #c); return 1; } } while (0)
int main() {
    // The switch's values.
    CHECK(parse_rows(nullptr) == 0 && parse_rows("") == 0 && parse_rows("0") == 0 && parse_rows("-3") == 0);
    CHECK(parse_rows("8x") == 0 && parse_rows("abc") == 0 && parse_rows("8") == 8 && parse_rows("1") == 1);
    CHECK(rows_for(128, 0) == 128 && rows_for(128, 8) == 8 && rows_for(4, 8) == 4);
    CHECK(!needs_row(false, 0.0F, 0.0F, 1.0F) && needs_row(true, 0.0F, 0.0F, 1.0F));
    CHECK(needs_row(false, 0.5F, 0.0F, 1.0F) && needs_row(false, 0.0F, -0.1F, 1.0F) && needs_row(false, 0.0F, 0.0F, 1.1F));

    // Per-lane mode: column = lane, always admitted, never released.
    Pool lanes;
    lanes.reset(6, 6, false);
    for (std::uint32_t l = 0; l < 6; ++l) {
        CHECK(lanes.admits(l, true) && lanes.assign(l, false) == static_cast<int>(l));
        lanes.release(l);
        CHECK(lanes.row_of(l) == static_cast<int>(l));
    }
    bool threw = false;
    try { Pool bad; bad.reset(6, 2, false); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // Pooled: two columns for six lanes.
    Pool pool;
    pool.reset(6, 2, true);
    CHECK(pool.free_rows() == 2 && pool.assign(0, false) == -1 && pool.free_rows() == 2);
    const int a = pool.assign(1, true), b = pool.assign(4, true);
    CHECK(a == 0 && b == 1 && pool.free_rows() == 0);
    CHECK(!pool.admits(2, true) && pool.admits(2, false) && pool.admits(1, true));
    CHECK(pool.assign(1, true) == a);   // a lane that holds one keeps it
    threw = false;
    try { (void)pool.assign(2, true); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw && pool.row_of(2) == -1 && pool.free_rows() == 0);
    pool.release(1);
    CHECK(pool.free_rows() == 1 && pool.admits(2, true) && pool.assign(2, true) == a);
    CHECK(pool.assign(4, false) == -1 && pool.free_rows() == 1);  // a new request without needs gives it back
    pool.release(4); pool.release(4);
    CHECK(pool.free_rows() == 1);

    // A refusal is said once per process (a full pool stalls the whole first-come-first-served queue).
    Pool full;
    full.reset(4, 1, true);
    CHECK(full.assign(0, true) == 0);
    CHECK(full.admits_or_warn(1, false) && full.admits_or_warn(0, true));  // no refusal, no warning
    CHECK(!full.admits_or_warn(1, true));                                  // the first refusal warns ...
    CHECK(!warn_pool_full_once(1));                                         // ... and only that one
    CHECK(!full.admits_or_warn(2, true));
    startup_note(false, 4, 4);  // per-lane mode prints nothing
    startup_note(true, 1, 4);

    // A random admission schedule as the executor runs it: admits(), then assign(); completions release.
    std::mt19937 rng(7);
    for (std::uint32_t rows : {1U, 3U, 8U}) {
        Pool p;
        p.reset(16, rows, true);
        std::vector<int> active(16, 0), needs(16, 0);
        std::uint64_t admitted = 0, refused = 0;
        for (int step = 0; step < 200000; ++step) {
            const std::uint32_t lane = rng() % 16;
            if (active[lane]) {
                if (rng() % 3 == 0) { p.release(lane); active[lane] = 0; }
                continue;
            }
            const bool need = rng() % 4 == 0;
            if (!p.admits(lane, need)) { ++refused; continue; }
            const int row = p.assign(lane, need);
            CHECK((row >= 0) == need);
            active[lane] = 1; needs[lane] = need; ++admitted;
            std::set<int> held;
            std::uint32_t holders = 0;
            for (std::uint32_t l = 0; l < 16; ++l) {
                if (p.row_of(l) >= 0) { ++holders; CHECK(active[l] && needs[l]); held.insert(p.row_of(l)); }
            }
            CHECK(held.size() == holders && holders <= rows && holders + p.free_rows() == rows);
        }
        std::printf("rows %u admitted %llu refused %llu\n", rows, (unsigned long long)admitted, (unsigned long long)refused);
        CHECK(refused > 0 || rows >= 8);
    }
    std::printf("OK\n");
}
"""


def test_pool(tmp_path_factory):
    out = build_and_run(tmp_path_factory, "sampling_row_pool", POOL_PROBE)
    print(out)
    assert out.strip().endswith("OK"), out


SAMPLER_PRELUDE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "surogate_fork/sampling_row_pool.h"
#define __device__
#define __forceinline__ inline
#define CUDART_INF_F INFINITY
struct SamplingConfig {  // the fields the two functions read, as api/ops/sampling.h declares them
    float presence_penalty = 0.0f, frequency_penalty = 0.0f, repetition_penalty = 1.0f;
    std::int32_t token_bitmask_stride = 0;
    const std::int32_t* token_bitmask = nullptr;
    const float* logit_bias = nullptr;
    std::int32_t* token_counts = nullptr;
    std::int32_t suppressed[4] = {-1, -1, -1, -1};
    std::int32_t suppressed_count = 0;
};
"""

SAMPLER_MAIN = r"""
// One engine's tables and lanes, laid out as persistent_layout does: column c starts at c * V.
constexpr int V = 4099, LANES = 12, STEPS = 4000;
struct Engine {
    bool pooled;
    surogate_fork::sampling_row_pool::Pool pool;
    std::vector<std::int32_t> counts;
    std::vector<float> bias;
    std::vector<SamplingConfig> config;
    Engine(bool pooled_, std::uint32_t rows) : pooled(pooled_) {
        pool.reset(LANES, rows, pooled);
        counts.assign(static_cast<std::size_t>(V) * rows, 0x5A5A5A5A);  // never zeroed at startup here:
        bias.assign(static_cast<std::size_t>(V) * rows, 77.0F);         // only what a request writes counts
        config.resize(LANES);
    }
    // start_prefill_lane + install_sampling, as hooked.
    void start(int lane, const SamplingConfig& request, const std::vector<float>* request_bias) {
        const bool needs = surogate_fork::sampling_row_pool::needs_row(
            request_bias != nullptr, request.presence_penalty, request.frequency_penalty, request.repetition_penalty);
        (void)pool.assign(lane, needs);
        SamplingConfig c = request;
        const int row = pool.row_of(lane);
        if (request_bias != nullptr) {
            std::memcpy(&bias[static_cast<std::size_t>(row) * V], request_bias->data(), V * sizeof(float));
            c.logit_bias = &bias[static_cast<std::size_t>(row) * V];
        }
        const bool penalties = c.presence_penalty != 0.0F || c.frequency_penalty != 0.0F || c.repetition_penalty != 1.0F;
        const bool zero = !pool.pooled() || (row >= 0 && penalties);
        if (zero) { std::memset(&counts[static_cast<std::size_t>(row) * V], 0, V * sizeof(std::int32_t)); }
        c.token_counts = penalties ? &counts[static_cast<std::size_t>(row) * V] : nullptr;
        config[lane] = c;
    }
    void finish(int lane) { pool.release(lane); }
};

int main() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> logit(-8.0F, 8.0F);
    Engine upstream(false, LANES), pooled(true, 3);
    std::vector<int> active(LANES, 0), generated(LANES, 0);
    std::vector<float> scores_a(V), scores_b(V), raw(V);
    std::uint64_t compared = 0, refused = 0, with_bias = 0, with_penalty = 0, without = 0;
    for (int step = 0; step < STEPS; ++step) {
        // Admissions: a request starts on a free lane when both engines admit it (the pool may refuse).
        const int lane = static_cast<int>(rng() % LANES);
        if (!active[lane]) {
            SamplingConfig r;
            const int kind = static_cast<int>(rng() % 6);
            if (kind == 1 || kind == 4) { r.presence_penalty = 0.25F * static_cast<float>(1 + rng() % 4); }
            if (kind == 2 || kind == 4) { r.frequency_penalty = 0.125F * static_cast<float>(1 + rng() % 4); }
            if (kind == 3) { r.repetition_penalty = 1.0F + 0.05F * static_cast<float>(1 + rng() % 6); }
            std::vector<float> b;
            const bool has_bias = kind == 5 || (kind == 4 && rng() % 2);
            if (has_bias) {
                b.assign(V, 0.0F);
                for (int i = 0; i < 40; ++i) { b[rng() % V] = static_cast<float>(static_cast<int>(rng() % 201) - 100); }
            }
            const bool needs = surogate_fork::sampling_row_pool::needs_row(
                has_bias, r.presence_penalty, r.frequency_penalty, r.repetition_penalty);
            if (!pooled.pool.admits(lane, needs)) { ++refused; continue; }
            upstream.start(lane, r, has_bias ? &b : nullptr);
            pooled.start(lane, r, has_bias ? &b : nullptr);
            active[lane] = 1; generated[lane] = 0;
            if (has_bias) ++with_bias; else if (needs) ++with_penalty; else ++without;
        }
        // One decode step on every active lane: same raw logits into both engines.
        for (int l = 0; l < LANES; ++l) {
            if (!active[l]) continue;
            for (int v = 0; v < V; ++v) raw[v] = logit(rng);
            int best_a = 0, best_b = 0;
            for (int v = 0; v < V; ++v) {
                scores_a[v] = sampling_adjusted_logit(raw[v], v, upstream.config[l]);
                scores_b[v] = sampling_adjusted_logit(raw[v], v, pooled.config[l]);
                if (scores_a[v] > scores_a[best_a]) best_a = v;
                if (scores_b[v] > scores_b[best_b]) best_b = v;
            }
            if (std::memcmp(scores_a.data(), scores_b.data(), V * sizeof(float)) != 0 || best_a != best_b) {
                std::printf("FAIL step %d lane %d\n", step, l);
                return 1;
            }
            ++compared;
            // The sampler's atomicAdd on the drawn token (sampling.cuh), through each engine's pointer.
            if (upstream.config[l].token_counts) ++upstream.config[l].token_counts[best_a];
            if (pooled.config[l].token_counts) ++pooled.config[l].token_counts[best_b];
            // Completion, or a preemption (clear_lane): the request ends on its lane.
            if (++generated[l] > static_cast<int>(rng() % 64)) {
                upstream.finish(l); pooled.finish(l); active[l] = 0;
            }
        }
    }
    std::printf("compared %llu steps, refused %llu, bias %llu, penalties %llu, neither %llu\n",
                (unsigned long long)compared, (unsigned long long)refused, (unsigned long long)with_bias,
                (unsigned long long)with_penalty, (unsigned long long)without);
    if (refused == 0 || with_bias == 0 || with_penalty == 0 || without == 0) { std::printf("FAIL coverage\n"); return 1; }
    std::printf("OK\n");
}
"""


def test_sampler_reads_the_same_values_through_the_pool(tmp_path_factory):
    functions = (definition(SAMPLER, r"__device__ __forceinline__ bool sampling_suppressed\(") + "\n" +
                 definition(SAMPLER, r"__device__ __forceinline__ float sampling_adjusted_logit\("))
    out = build_and_run(tmp_path_factory, "sampling_row_identity", SAMPLER_PRELUDE + functions + SAMPLER_MAIN)
    print(out)
    assert out.strip().endswith("OK"), out


# Bytes of the two tables (I32 + FP32) at 128 lanes, per the geometry's token_domain.
GEOMETRIES = {"qwen3_5 (Qwen3.6-27B)": 248077, "qwen3 (Qwen3-8B)": 151669}


@pytest.mark.parametrize("name,domain", GEOMETRIES.items())
def test_table_bytes(name, domain):
    per_lane = domain * (4 + 4)
    assert per_lane == {248077: 1984616, 151669: 1213352}[domain]
    upstream = per_lane * 128
    pooled8 = per_lane * 8
    saved = upstream - pooled8
    assert {248077: 238153920, 151669: 145602240}[domain] == saved, (name, saved)


def test_layout_hook():
    text = squash(LAYOUTS.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/sampling_row_pool.h"' in text
    assert ("const auto sampling_rows = static_cast<std::int32_t>(surogate_fork::sampling_row_pool::rows_for("
            "plan.max_concurrency));") in text
    assert ('out.token_counts = add_tensor(builder, DType::I32, {plan.geometry.token_domain, sampling_rows}, '
            '"sampling token counts");') in text
    assert ('out.logit_bias = add_tensor(builder, DType::FP32, {plan.geometry.token_domain, sampling_rows}, '
            '"sampling logit bias");') in text
    # The bitmask and the per-lane config keep one column per lane.
    assert '"sampling allowed tokens"' in text and '"sampling config"' in text


def test_program_hooks():
    assert "surogate_fork::sampling_row_pool::Pool sampling_rows;" in squash(PROGRAM_H.read_text(encoding="utf-8"))
    text = PROGRAM.read_text(encoding="utf-8")
    flat = squash(text)
    assert ("sampling_rows.reset(max_concurrency, static_cast<std::uint32_t>(token_counts.ne[1]), // ledger T67 "
            "surogate_fork::sampling_row_pool::configured_rows() != 0); "
            "surogate_fork::sampling_row_pool::startup_note(sampling_rows.pooled(), sampling_rows.rows(), "
            "max_concurrency);") in flat
    for name in ("can_admit_lane", "can_admit_lane_after_retained_eviction"):
        body = squash(definition(PROGRAM, rf"bool ProgramImplCore::{name}\("))
        # admits() plus the once-per-process warning: a full pool stalls the whole FCFS queue, so it must be visible.
        assert "if (!sampling_rows.admits_or_warn(lane, needs_sampling_row(*plan.impl_))) { return false; }" in body, name
    start = squash(definition(PROGRAM, r"runtime::PrefillStepResult ProgramImplCore::start_prefill_lane\("))
    try_at = start.index(" try {")
    assign_at = start.index("(void)sampling_rows.assign(lane, needs_sampling_row(request_plan));")
    assert try_at < assign_at < start.index("request.logit_bias_host.clear();"), "assign must sit inside the try"
    assert "Tensor bias = logit_bias.slice(1, sampling_rows.row_of(sequence.lane), 1);" in start
    install = squash(definition(PROGRAM, r"void ProgramImplCore::install_sampling\("))
    assert "const std::int32_t row = sampling_rows.row_of(sequence.lane);" in install
    assert "if (zero_counts) { CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream)); }" in install
    assert "penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;" in install
    clear = squash(definition(PROGRAM, r"void ProgramImplCore::clear_lane\("))
    assert "sampling_rows.release(sequence.lane);" in clear
    batch = squash(definition(PROGRAM, r"void ProgramImplCore::resolve_pending_batch\("))
    assert "request.lifecycle = Lifecycle::Complete; sampling_rows.release(sequence.lane);" in batch
    single = squash(definition(PROGRAM, r"void ProgramImplCore::resolve_non_speculative_pending\("))
    assert "if (terminal) { sampling_rows.release(sequence.lane); }" in single
    # Every place a request ends on its lane: Complete is set in these two, Empty in clear_lane and in
    # start_prefill_lane (which assigns again right after).
    assert len(re.findall(r"lifecycle\s*=\s*Lifecycle::Complete", text)) == 1
    assert len(re.findall(r"Lifecycle::Complete\s*:", text)) == 1
    assert len(re.findall(r"lifecycle\s*=\s*Lifecycle::Empty", text)) == 2


def test_penalty_test_matches_install_sampling():
    install = squash(definition(PROGRAM, r"void ProgramImplCore::install_sampling\("))
    assert ("const bool penalties = request.sampling_host.presence_penalty != 0.0F || "
            "request.sampling_host.frequency_penalty != 0.0F || "
            "request.sampling_host.repetition_penalty != 1.0F;") in install
    helper = squash(definition(PROGRAM, r"inline bool needs_sampling_row\("))
    assert ("needs_row( !plan.logit_bias.empty(), plan.sampling.presence_penalty, plan.sampling.frequency_penalty, "
            "plan.sampling.repetition_penalty);") in helper


def test_tables_are_read_only_through_nullable_config_pointers():
    # The kernels never index the persistent tables by lane: they take SamplingConfig pointers and test them.
    for path in KERNELS.glob("*.cuh"):
        for line in path.read_text(encoding="utf-8").splitlines():
            code = line.split("//", 1)[0]
            for field in ("token_counts", "logit_bias"):
                for use in re.finditer(rf"\b(\w+)\.{field}\b", code):
                    assert use.group(1) in {"cfg", "c"}, f"{path.name}: {line.strip()}"
    text = PROGRAM.read_text(encoding="utf-8")
    # The program reaches the two tensors only through the pool's column (and their whole-table memsets).
    allowed = ("sampling_rows.row_of", "cudaMemsetAsync(token_counts.data, 0, token_counts.bytes()",
               "token_counts.slice(1, row, 1)")
    for line in text.splitlines():
        if re.search(r"(?<![\w.>])(token_counts|logit_bias)\.(slice|data)\b", line):
            assert any(a in line for a in allowed), line.strip()
