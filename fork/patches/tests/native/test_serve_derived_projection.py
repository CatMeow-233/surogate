"""Ledger topic T66 (the derived-plane projection leaves out a gather-only W8 token embedding), runnable without CUDA.

targets::projected_derived_residency_bytes (csrc/src/serve/targets/registry.cpp) reserves 1.5x the bytes of every
W8G32_F16S device object for the FP8/FP4 and Marlin planes derived from W8 weights after the KV cache is sized. With
SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION=1 and a separate `text/output_head` object it leaves out
`text/token_embedding` (and `mtp/token_embedding`), which only the gather reads. The probe compiles the function as it
stands in registry.cpp, with the fork header and stub artifact types, as host C++, and checks the sum on synthetic
plans: the switch off is upstream's sum, the switch on drops exactly 1.5x the embedding bytes when the head is
separate and nothing when it is tied. The pins check the premises in the serve sources: every use of a token
embedding is a gather, a binding, a LoRA registration or the tied-head fallback taken only without
`text/output_head`. The KV capacity gain is GPU-unverified; fork/docs/performance.md gives the 5090 check.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
REGISTRY = REPO / "csrc/src/serve/targets/registry.cpp"
SERVE = REPO / "csrc/src/serve"
FORK_INCLUDE = REPO / "fork/native/include"
SWITCH = "SUROGATE_FORK_SERVE_SKIP_EMBED_PROJECTION"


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


PRELUDE = r"""
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include "surogate_fork/serve_derived_projection.h"

namespace sinfer {
namespace artifact {
enum class NumericFormat { BF16, W8G32_F16S, FP8_E4M3FN_ROW_BF16S, NVFP4 };
struct TensorDescriptor { std::string name; NumericFormat format; };
struct ResourceDescriptor { std::string name; };
using ObjectDescriptor = std::variant<TensorDescriptor, ResourceDescriptor>;
struct ObjectHandle { std::size_t index = 0; };
struct DeviceMaterialization { ObjectHandle object; std::uint64_t offset = 0, bytes = 0, alignment = 0; };
struct MaterializationPlan { std::vector<DeviceMaterialization> device_objects; };
struct Binder {  // Binder::has walks every object of the artifact, as here
    std::vector<ObjectDescriptor> objects;
    const ObjectDescriptor& descriptor(ObjectHandle h) const { return objects.at(h.index); }
    bool has(std::string_view name) const noexcept {
        for (const auto& o : objects) {
            if (std::visit([](const auto& d) { return std::string_view(d.name); }, o) == name) return true;
        }
        return false;
    }
};
}  // namespace artifact
namespace ops {
enum class LinearPolicy { A16Only, AllowA8, AllowA4 };
namespace detail {
inline bool w8fp8_plane_enabled() noexcept { return true; }
inline bool marlin_plane_enabled() noexcept { return true; }
}  // namespace detail
}  // namespace ops
namespace targets {
"""

MAIN = r"""
}  // namespace targets
}  // namespace sinfer

using namespace sinfer;
using artifact::NumericFormat;

// argv: tied|untied|mtp, policy (a4|a16). Object sizes are even, so 1.5x is exact.
int main(int argc, char** argv) {
    const std::string shape = argv[1];
    const bool a16 = std::string(argv[2]) == "a16";
    artifact::Binder binder;
    artifact::MaterializationPlan plan;
    const auto add = [&](const char* name, NumericFormat format, std::uint64_t bytes) {
        binder.objects.push_back(artifact::TensorDescriptor{name, format});
        plan.device_objects.push_back({artifact::ObjectHandle{binder.objects.size() - 1}, 0, bytes, 256});
    };
    add("text/token_embedding", NumericFormat::W8G32_F16S, 1000000);
    add("text/layers/0/mlp/down", NumericFormat::W8G32_F16S, 2000000);
    add("text/final_norm", NumericFormat::BF16, 4096);
    if (shape != "tied") add("text/output_head", NumericFormat::W8G32_F16S, 3000000);
    if (shape == "mtp") add("mtp/token_embedding", NumericFormat::W8G32_F16S, 400000);
    std::printf("%zu\n", targets::projected_derived_residency_bytes(
                             binder, plan, a16 ? ops::LinearPolicy::A16Only : ops::LinearPolicy::AllowA4));
}
"""


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not compiler:
        pytest.skip("no C++ compiler to build the projection probe")
    function = definition(REGISTRY, r"std::size_t projected_derived_residency_bytes\(")
    work = tmp_path_factory.mktemp("serve_derived_projection")
    (work / "probe.cpp").write_text(PRELUDE + function + MAIN, encoding="utf-8")
    build = subprocess.run([compiler, "-std=c++20", "-O1", f"-I{FORK_INCLUDE}", str(work / "probe.cpp"),
                            "-o", str(work / "probe")], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr[-3000:]

    def run(shape: str, switch, policy: str = "a4") -> int:
        env = {k: v for k, v in os.environ.items() if k != SWITCH}
        if switch is not None:
            env[SWITCH] = switch
        out = subprocess.run([str(work / "probe"), shape, policy], env=env, capture_output=True, text=True,
                             timeout=10, check=True)
        return int(out.stdout)

    return run


def upstream(*w8_bytes: int) -> int:
    total = sum(w8_bytes)
    return total + total // 2


@pytest.mark.parametrize("switch", [None, "0", "", "true", "yes"])
def test_switch_off_is_upstreams_sum(probe, switch):
    assert probe("untied", switch) == upstream(1000000, 2000000, 3000000)
    assert probe("tied", switch) == upstream(1000000, 2000000)
    assert probe("mtp", switch) == upstream(1000000, 2000000, 3000000, 400000)


def test_switch_on_drops_exactly_one_and_a_half_embeddings_with_a_separate_head(probe):
    assert probe("untied", None) - probe("untied", "1") == 1500000
    assert probe("untied", "1") == upstream(2000000, 3000000)
    assert probe("mtp", None) - probe("mtp", "1") == 1500000 + 600000


def test_switch_on_keeps_a_tied_embedding(probe):
    assert probe("tied", "1") == probe("tied", None) == upstream(1000000, 2000000)


def test_a16_targets_project_nothing_either_way(probe):
    for shape in ("tied", "untied", "mtp"):
        assert probe(shape, None, "a16") == probe(shape, "1", "a16") == 0


def test_registry_hook():
    text = " ".join(definition(REGISTRY, r"std::size_t projected_derived_residency_bytes\(").split())
    assert "surogate_fork::serve_derived_projection::skip_embedding_enabled()" in text
    assert 'skip_embedding && binder.has("text/output_head")' in text
    assert "!surogate_fork::serve_derived_projection::excluded(tensor->name, skip_embedding, separate_head)" in text
    assert '#include "surogate_fork/serve_derived_projection.h"' in REGISTRY.read_text(encoding="utf-8")


# A use of a token embedding the premise allows: a gather, a binding or its load, a declaration,
# the LoRA registration of the embedding port, the host encoder's own copy, the tied-head fallback.
ALLOWED = [
    r"\bops::embedding\(",
    r"\bcpu::embed\(",
    r"\b(WeightPlan|LinearBinding|Weight|artifact::ObjectHandle)\s+token_embedding;",
    r'"text/token_embedding"',
    r"materialized_(weight|linear)\(backing, plan\.token_embedding",
    r"^\s*(runtime\.|out\.|impl\.)?token_embedding\s*=\s*$",
    r"auto& token_embedding\s*= runtime\.token_embedding;",
    r"^\s*: out\.token_embedding;",
    r"embed_\s*= &weights_\.token_embedding;",
    r"COLLECT\(token_embedding\)",
    r"const auto& embedding = runtime\.token_embedding;",
]
HOST_ENCODER = "encoder/cpu/cpu_text_embedding.cpp"


def test_every_token_embedding_use_is_a_gather_a_binding_or_the_tied_fallback():
    unexpected = []
    for path in sorted(SERVE.rglob("*")):
        if path.suffix not in {".cpp", ".h", ".cu", ".cuh"} or path.as_posix().endswith(HOST_ENCODER):
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for number, line in enumerate(lines, 1):
            code = line.split("//", 1)[0]
            if "token_embedding" not in code:
                continue
            if not any(re.search(pattern, code) for pattern in ALLOWED):
                unexpected.append(f"{path.relative_to(REPO)}:{number}: {line.strip()}")
            if re.search(r"^\s*: out\.token_embedding;", code):
                window = "\n".join(lines[max(0, number - 7) : number])
                assert 'binder.has("text/output_head")' in window, (
                    f"{path.relative_to(REPO)}:{number}: the head falls back to the embedding without the "
                    "text/output_head test that T66 shares")
    assert not unexpected, (
        "a token embedding is used in a way T66 does not account for (a GEMM on it would derive planes the "
        "projection no longer reserves with the switch on):\n" + "\n".join(unexpected))


def test_the_tied_test_is_binders_own():
    binder = (SERVE / "artifact/binder.cpp").read_text(encoding="utf-8")
    assert re.search(r'name == "text/token_embedding" &&\s*\(offload_embeddings_ \|\| \(offload_output_head_ && '
                     r'!has\("text/output_head"\)\)\)', binder)
