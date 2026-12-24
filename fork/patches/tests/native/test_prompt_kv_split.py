"""Ledger topic T142 (the KV history of a short prompt chunk split across CTAs), runnable without a GPU.

gqa_attention_prefill_bf16_kernel walks every key of the history in one CTA per (64-row query tile, query head). With
SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT the e4m3 Q K^T launch of a dense, unwindowed chunk can run on a z extent of
`splits` pieces, each storing unnormalised rows, maxima and sums in a per-stream workspace, merged by a combine kernel
(fork/native/include/surogate_fork/prompt_kv_split.h and prompt_kv_split_launch.cuh).

What runs here: the host check fork/native/tests/host/prompt_kv_split_check.cpp, compiled from the real header with
the host compiler (the switch parser and mode() with the environment, the wave rule's fixtures on the Qwen3-8B and
Qwen3.5-9B shapes, the pieces' coverage, and the split arithmetic in the kernel's FP32 order against float64 with the
causal diagonal tile and padding rows); the hooks in the kernel and the launcher; the docs, ledger and card entries.
Speed and the kernel's own output are GPU-unverified: fork/native/tests/test-fork-prompt-kv-split.cpp and
fork/card/experiments.toml (T142-*).
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
INCLUDE = REPO / "fork/native/include"
HEADER = INCLUDE / "surogate_fork/prompt_kv_split.h"
LAUNCH = INCLUDE / "surogate_fork/prompt_kv_split_launch.cuh"
CHECK = REPO / "fork/native/tests/host/prompt_kv_split_check.cpp"
KERNEL = REPO / "csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh"
LAUNCHER = REPO / "csrc/src/serve/ops/launcher/gqa_attention_prefill.cu"
ENGINE = REPO / "csrc/src/serve/runtime/engine/engine.cpp"
GPU_TEST = REPO / "fork/native/tests/test-fork-prompt-kv-split.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"
CATALOG = REPO / "fork/card/experiments.toml"
PERFORMANCE = REPO / "fork/docs/performance.md"
LEDGER = REPO / "fork/patches/ledger.toml"
SWITCH = "SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT"


def collapse(text: str) -> str:
    return " ".join(re.sub(r"//[^\n]*", " ", text).split())


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("needs a C++17 compiler")
    binary = tmp_path_factory.mktemp("kv_split") / "probe"
    result = subprocess.run(
        [compiler, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{INCLUDE}", str(CHECK), "-o", str(binary)],
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return binary


def run_probe(binary, value=None):
    args = [str(binary)] if value is None else [str(binary), value]
    run = subprocess.run(args, capture_output=True, text=True, timeout=300, env={"PATH": os.environ["PATH"]})
    assert run.returncode == 0, run.stdout[-4000:] + run.stderr[-2000:]
    assert run.stdout.strip().endswith("failures 0")
    return run


def test_the_host_check_passes(probe):
    out = run_probe(probe).stdout
    numerics = [line for line in out.splitlines() if line.startswith("numerics ")]
    assert len(numerics) == 4, out


@pytest.mark.parametrize("value", ["", "0", "1", "5", "bogus", "9", "10"])
def test_the_switch_is_read_once_and_bad_values_throw(probe, value):
    run = run_probe(probe, value)
    logged = "gqa prompt KV split (ledger T142): on" in run.stderr
    assert logged == (value in ("1", "5")), run.stderr


def test_declines_and_the_first_split_are_logged_once(probe):
    err = run_probe(probe).stderr.splitlines()
    declined = [line for line in err if line.startswith("gqa prompt KV split (ledger T142): an eligible launch runs unsplit: ")]
    assert len(declined) == 2, err
    assert "workspace allocation failed" in declined[0] and "residency" not in declined[0]
    assert "CTAs a SM differ" in declined[1]
    launched = [line for line in err if line.startswith("gqa prompt KV split (ledger T142): first split grid ")]
    # once eagerly and once under a capture, each saying that the device splits only a long enough history
    tail = "; the device splits only a history of at least max(4096, 4 x width) keys)"
    assert launched == [
        "gqa prompt KV split (ledger T142): first split grid enqueued eagerly (5 pieces, 256 tiles on 340 slots" + tail,
        "gqa prompt KV split (ledger T142): first split grid captured into a graph (7 pieces, 192 tiles on 340 slots"
        + tail,
    ]


def test_the_wave_rule_fixtures(probe):
    out = run_probe(probe).stdout
    rule = dict(
        (m.group(1), (int(m.group(2)), int(m.group(3))))
        for m in re.finditer(r"^rule (\S+) (\d+) bytes (\d+)$", out, re.M)
    )
    # 170 SMs x 2 CTAs; 8B 512 x 32 heads x 5 pieces x 130 floats = 42.6 MB, in a 64 MiB workspace
    assert rule["8b-warm-512"] == (5, 5 * 512 * 32 * 130 * 4)
    assert rule["9b-warm-512"] == (5, 5 * 512 * 16 * 258 * 4)
    assert rule["8b-warm-1024"][0] == 3
    for cold in ("8b-cold-2048", "8b-cold-4096", "9b-cold-4096"):
        assert rule[cold][0] == 1, cold


def test_a_history_that_does_not_split_runs_on_piece_0():
    """The rule splits every chunk up to about 1.7K tokens whatever its history, so a cold chunk runs on the split grid;
    the piece that works is piece 0, whose CTAs the hardware hands out first, so the idle pieces only fill slots left
    over (the host check holds piece_of to that; this pins the source)."""
    header = collapse(HEADER.read_text(encoding="utf-8"))
    assert "if (!live(base_pos, width, args.splits, block_keys)) { return {n_block_min, n_block_max, false, split != 0}; }" in header
    assert "split != args.splits - 1}" not in header
    check = collapse(CHECK.read_text(encoding="utf-8"))
    assert 'expect(p.idle == (z != 0), "short history: only piece 0 works");' in check


def test_the_kernel_hooks():
    text = collapse(KERNEL.read_text(encoding="utf-8"))
    assert '#include "surogate_fork/prompt_kv_split.h"' in KERNEL.read_text(encoding="utf-8")
    assert "bool PvFp8 = false, bool KvSplit = false /* fork ledger T142 */>" in text
    assert "surogate_fork::prompt_kv_split::Args kv_split = {} /* fork ledger T142 */) {" in text
    assert "const int d_out0 = KvSplit ? 0 : static_cast<int>(blockIdx.z) * DOut;" in text
    assert (
        "const auto fork_piece = surogate_fork::prompt_kv_split::piece_of<KvSplit>( kv_split, "
        "static_cast<int>(blockIdx.z), base_pos, width, Bc, n_block_min_all, n_block_max_all); "
        "if (KvSplit && fork_piece.idle) { return; } const int n_block_min = KvSplit ? fork_piece.lo : n_block_min_all; "
        "const int n_block_max = KvSplit ? fork_piece.hi : n_block_max_all;"
        in text
    )
    # the piece is cut after the window's and the tile's own bounds, before any key is staged
    body = text[text.index("void gqa_attention_prefill_bf16_kernel(") :]
    assert body.index("n_block_max_all =") < body.index("n_block_min_all =") < body.index("fork_piece")
    assert body.index("fork_piece") < body.index("int physical_page = page_of(n_block_min);")
    # the partial store sits after the row sums are final (warp sums, e4m3 P V's scale) and replaces the output
    tail = body[body.index("l0 = warp_sum<4>(l0, FullMask);") :]
    assert tail.index("l1 *= kGqaPrefillPv8Scale;") < tail.index("if constexpr (KvSplit) {")
    assert tail.index("store_partial<PVNt>(") < tail.index("return; } }") < tail.index("pack_bf16x2(")


def test_pad_rows_are_zeroed_once_by_piece_0(probe):
    """A graph bucket rounds the width up to 128, so a chunk often has pad rows. Every piece of the split grid has
    d_out0 0, so before the review fix every piece of a pad tile (and every partial piece of the tile holding the last
    valid row) wrote the same zero rows: a 300-token chunk in the 384 bucket on 7 pieces zeroed its pad tile 7 times.
    The host check walks the kernel's paths in its order; the counts are those of upstream's grid."""
    out = run_probe(probe).stdout
    pad = dict((m.group(1), int(m.group(2))) for m in re.finditer(r"^pad (\S+) (\d+)$", out, re.M))
    assert pad == {"cold-300-in-384": 2, "warm-300-in-384": 2, "warm-500-in-512": 1, "upstream-300-in-384": 2}, out
    header = collapse(HEADER.read_text(encoding="utf-8"))
    assert (
        "template <bool Split> SUROGATE_FORK_KV_SPLIT_HD constexpr bool zeroes_pad_rows(int split) { "
        "if constexpr (!Split) { return true; } else { return split == 0; } }"
    ) in header
    text = collapse(KERNEL.read_text(encoding="utf-8"))
    guard = "if (surogate_fork::prompt_kv_split::zeroes_pad_rows<KvSplit>(static_cast<int>(blockIdx.z))) { "
    # the pad tile's early return, before the piece is read
    assert (
        "if (q0 >= tokens) { " + guard + "gqa_prefill_zero_output_rows<Geometry, DOut>(out, q_head, q0, "
        "min(q0 + Br, width), tid, Threads, q_heads, d_out0); } return; }"
    ) in text
    # the partial store's zero tail
    assert (
        "tokens, lid, acc, m0, m1, l0, l1); " + guard + "gqa_prefill_zero_output_rows<Geometry, DOut>(out, q_head, "
        "tokens, min(q0 + Br, width), tid, Threads, q_heads, d_out0); } return; } }"
    ) in text
    assert text.count("zeroes_pad_rows<KvSplit>") == 2
    # the check models the same two guards and upstream's unguarded tail
    check = collapse(CHECK.read_text(encoding="utf-8"))
    assert check.count("if (ks::zeroes_pad_rows<Split>(z)) {") == 2


def test_the_launcher_hands_only_dense_e4m3_qk_launches_to_the_split():
    raw = LAUNCHER.read_text(encoding="utf-8")
    text = collapse(raw)
    assert '#include "surogate_fork/prompt_kv_split_launch.cuh"' in raw
    assert text.count("surogate_fork::prompt_kv_split::try_launch<") == 1
    hook = text[text.index("if constexpr (!Sparse && QkFp8 && kGqaPrefillOutSplit<Geometry::HeadDim> == 1) {") :]
    hook = hook[: hook.index("kernel<<<attention_grid")]
    assert "gqa_attention_prefill_bf16_kernel<Geometry, Metadata, std::uint8_t, false, 4, true, false, PvFp8, true>" in hook
    assert "metadata.window <= 0 && selection.image_end == 0" in hook
    assert "return; }" in hook
    # upstream's own launch passes an empty workspace (no split) and stays the fallback
    assert "surogate_fork::prompt_order::tile_order(), surogate_fork::prompt_kv_split::Args{}); };" in text
    # the int8 kernel and the bf16-cache launches are not split
    assert "KvSplit" not in text
    assert text.count("prompt_kv_split::Args{}") == 1


def test_the_combine_and_launch_follow_the_device_rule():
    text = collapse(LAUNCH.read_text(encoding="utf-8"))
    assert "if (!live(positions[0], width, args.splits, block_keys) || token >= metadata.valid_tokens(width)) { return; }" in text
    assert "if (requested == kOff || !eligible || grid.z != 1 || width <= 0) { return false; }" in text
    assert "split_per_sm <= 0 || split_per_sm != unsplit_per_sm) { note_decline(kDeclineResidency); return false; }" in text
    # every fallback other than the switch, the eligibility and the rule is counted and logged by reason
    assert "if (base == nullptr) { note_decline(why); return false; }" in text
    assert "(void)cudaGetLastError(); note_decline(kDeclineAttribute); return false; }" in text
    for why in ("kDeclineCapture", "kDeclineStreams", "kDeclineAlloc"):
        assert f"why = {why};" in text, why
    # the launched line follows the census, only after both kernels are enqueued, and says whether under a capture
    assert text.index("combine_kernel<HeadDim, Metadata> <<<") < text.index("split_launches.fetch_add(1") < text.index(
        "note_launched(detail::capturing(stream), splits, tiles, slots); return true;"
    )
    # the workspace is asked before the shape rule, so an eager chunk allocates it for later captures
    assert text.index("detail::stream_workspace(stream, why)") < text.index("choose_splits(")
    assert "if (capturing(stream)) { why = kDeclineCapture; return nullptr; }" in text
    assert "if (static_cast<int>(state.by_stream.size()) >= kMaxStreams) { why = kDeclineStreams; return nullptr; }" in text
    header = collapse(HEADER.read_text(encoding="utf-8"))
    assert 'kSwitch = "SUROGATE_FORK_SERVE_GQA_PROMPT_KV_SPLIT"' in header


def test_the_gpu_test_is_built_and_checks_the_census():
    cmake = CMAKE.read_text(encoding="utf-8")
    assert '"${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-prompt-kv-split.cpp"' in cmake
    assert "add_test(NAME sinfer_prompt_kv_split_test COMMAND sinfer_prompt_kv_split_test)" in cmake
    gpu = collapse(GPU_TEST.read_text(encoding="utf-8"))
    assert "ks::split_launches.load()" in gpu
    assert "failures += replay != split;" in gpu
    # the census is held to what the wave rule takes for the shape on this card, eager and captured, with no decline
    assert (
        "const long long tiles = static_cast<long long>((c.width + kQueryTile - 1) / kQueryTile) * c.heads; "
        "const long long slots = static_cast<long long>(sms) * kCtasPerSm; "
        "const int pieces = ks::choose_splits(ks::kAuto, tiles, slots, c.width, c.heads, c.dim); "
        "const std::uint64_t expected = pieces > 1 ? 1 : 0;"
    ) in gpu
    assert "failures += eager_launches != expected; failures += captured_launches != expected;" in gpu
    assert "failures += declines_here != 0;" in gpu
    assert "failures += sms == 170 && c.history == 32768 && c.width == 512 && expected != 1;" in gpu
    assert "CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));" in gpu
    # upstream's bits only where the device or the host rule does not split, never because the split declined
    assert "if (!splits_here || expected == 0) { ok_bits = split == upstream; }" in gpu
    # where the device should split, upstream's bits fail the case: the census shows only the host's choice
    assert "ok_live = split != upstream; } failures += !ok_bits + !ok_bound + !ok_live;" in gpu
    assert "eager_launches == 0" not in gpu
    # one stream for all cases (the workspace serves at most kMaxStreams streams)
    assert gpu.count("cudaStreamCreate(") == 1
    assert "run_case(c, sms, stream, bench)" in gpu
    assert "constexpr int kQueryTile = 64;" in gpu


def test_the_engine_refuses_a_bad_value_at_construction():
    engine = ENGINE.read_text(encoding="utf-8")
    assert '#include "surogate_fork/prompt_kv_split.h" // fork ledger T142' in engine
    ctor = engine[engine.index("explicit Impl(EngineOptions engine_options)") :]
    ctor = ctor[: ctor.index("options.ops_context = &ops_context;")]
    assert ctor.index("(void)surogate_fork::prompt_kv_split::mode(); // fork ledger T142") < ctor.index(
        "borrowed weights currently require a single device"
    )
    # the Q-tile height the GPU test assumes is upstream's
    common = (REPO / "csrc/src/serve/ops/kernel/gqa_attention_prefill_common.cuh").read_text(encoding="utf-8")
    assert re.search(r"inline constexpr int kGqaPrefillBr\s*=\s*64;", common)


def test_docs_ledger_and_card():
    import tomllib

    ledger = tomllib.loads(LEDGER.read_text(encoding="utf-8"))
    topic = next(t for t in ledger["topic"] if t["id"] == "T142")
    assert SWITCH in topic["switch"]
    assert set(topic["files"]) == {
        "csrc/src/serve/ops/kernel/gqa_attention_prefill_bf16.cuh",
        "csrc/src/serve/ops/launcher/gqa_attention_prefill.cu",
        "csrc/src/serve/runtime/engine/engine.cpp",
    }
    for path in topic["fork_files"] + topic["tests"]:
        assert (REPO / path).exists(), path
    doc = PERFORMANCE.read_text(encoding="utf-8")
    assert "（ledger T142）" in doc and SWITCH in doc
    catalog = tomllib.loads(CATALOG.read_text(encoding="utf-8"))
    experiments = [e for e in catalog["experiment"] if e["id"].startswith("T142-")]
    assert experiments
    for experiment in experiments:
        if experiment.get("mode") == "record":
            # the bench turns the split off and on in one process: no A/B to judge. Its ctest check counts the split
            # launches, and the row reads both times of each shape.
            assert any("sinfer_prompt_kv_split_test" in arg for check in experiment["checks"] for arg in check["cmd"])
            assert {"off_8b_us", "on_8b_us", "off_9b_us", "on_9b_us"} <= set(experiment["reads"])
            assert "refute" not in experiment
            continue
        assert experiment.get("b_expect") and experiment.get("refute"), experiment["id"]
        # the card counts a run only when a split grid was enqueued, not when the switch merely parsed on
        assert any("first split grid" in pattern for pattern in experiment["b_expect"]), experiment["id"]
        assert not any("first split grid launched" in pattern for pattern in experiment["b_expect"]), experiment["id"]
    # the serve rows read cold TTFT too: the split grid also runs on cold chunks up to about 1.7K tokens
    ids = {e["id"] for e in experiments}
    assert any(i.startswith("T142-cold") for i in ids), ids
    # no claim that cold prompts keep one piece
    section = doc[doc.index("（ledger T142）") :]
    section = section[: section.index("\n## ")] if "\n## " in section else section
    assert "冷 prompt 不变" not in section
    assert "nothing on cold prompts" not in topic.get("note", "") + topic["switch"]
