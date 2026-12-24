"""Ledger topic T153: --offload-embeddings refused on an artifact whose output head is its token embedding.

surogate_fork/offload_guard.h decides; Binder::set_offload (csrc/src/serve/artifact/binder.cpp) is its one call site.
The tests check the decision over every combination against an oracle (a stand-in binder that only answers has()),
then build the real Binder, Reader and storage layouts as host C++ against artifacts written by upstream's own test
fixture (csrc/src/testing/serve/artifact_fixture.h): a tied artifact (text/token_embedding, no text/output_head) with
--offload-embeddings alone throws the guard's message; with --offload-output-head as well, without
--offload-embeddings, or on an artifact that has its own text/output_head, set_offload does not throw and the
placement is upstream's. The pins hold the call site and the build hook. The real-binder test needs nlohmann/json.hpp
(FORK_FC_DEPS/json-src/include, csrc/build*/_deps/json-src/include or /usr/include) and skips without it. No GPU.
"""

import itertools
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
FORK_INCLUDE = REPO / "fork/native/include"
HEADER = FORK_INCLUDE / "surogate_fork/offload_guard.h"
BINDER = REPO / "csrc/src/serve/artifact/binder.cpp"
CMAKE = REPO / "fork/native/cmake/fork_native.cmake"


def compiler() -> str:
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        pytest.skip("no C++ compiler")
    return cxx


def oracle(embeddings: bool, output_head: bool, has_embedding: bool, has_head: bool) -> bool:
    """Refuse only an embedding offload that would carry a tied head to the host unasked."""
    return embeddings and not output_head and has_embedding and not has_head


DECISION_PROBE = r"""
#include "surogate_fork/offload_guard.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// A stand-in for artifact::Binder: only the object names, as Binder::has sees them.
struct FakeBinder {
    std::vector<std::string> names;
    bool has(std::string_view name) const {
        for (const auto& n : names) { if (n == name) { return true; } }
        return false;
    }
};

int main() {
    for (int bits = 0; bits < 16; ++bits) {
        const bool embeddings = bits & 1, output_head = bits & 2, has_embedding = bits & 4, has_head = bits & 8;
        FakeBinder binder;
        if (has_embedding) { binder.names.push_back("text/token_embedding"); }
        if (has_head) { binder.names.push_back("text/output_head"); }
        binder.names.push_back("text/final_norm");
        bool threw = false;
        std::string what;
        try {
            surogate_fork::offload_guard::check_tied_head(embeddings, output_head, binder.has("text/token_embedding"),
                                                          binder.has("text/output_head"));
        } catch (const std::invalid_argument& e) {
            threw = true;
            what = e.what();
        }
        const bool decided = surogate_fork::offload_guard::refuses(embeddings, output_head, has_embedding, has_head);
        std::printf("%d %d %d %d threw=%d refuses=%d msg=%d\n", embeddings, output_head, has_embedding, has_head,
                    threw, decided, what.rfind("[fork T153] --offload-embeddings refused", 0) == 0);
    }
    static_assert(surogate_fork::offload_guard::refuses(true, false, true, false));
    static_assert(!surogate_fork::offload_guard::refuses(false, false, true, false));
}
"""


def test_the_decision_matches_the_oracle_on_every_combination(tmp_path):
    src = tmp_path / "decision.cpp"
    src.write_text(DECISION_PROBE, encoding="utf-8")
    exe = tmp_path / "decision"
    subprocess.run([compiler(), "-std=c++20", "-O1", "-Wall", "-Werror", f"-I{FORK_INCLUDE}", str(src), "-o", str(exe)],
                   check=True)
    lines = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.splitlines()
    assert len(lines) == 16
    seen = set()
    for line in lines:
        e, h, he, hh, rest = line.split(" ", 4)
        flags = tuple(bool(int(x)) for x in (e, h, he, hh))
        seen.add(flags)
        want = oracle(*flags)
        assert f"threw={int(want)} refuses={int(want)}" in rest, line
        assert ("msg=1" in rest) == want, line
    assert seen == set(itertools.product((False, True), repeat=4))


def json_include() -> Path | None:
    roots = [Path(os.environ["FORK_FC_DEPS"])] if os.environ.get("FORK_FC_DEPS") else []
    roots += sorted(REPO.glob("csrc/build*/_deps"))
    for root in roots:
        if (root / "json-src/include/nlohmann/json.hpp").exists():
            return root / "json-src/include"
    return Path("/usr/include") if Path("/usr/include/nlohmann/json.hpp").exists() else None


BINDER_PROBE = r"""
#include "artifact_fixture.h"
#include "artifact/binder.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace sinfer;
using test::artifact_fixture::Json;

static test::artifact_fixture::TemporaryArtifact write_names(const std::vector<std::string>& names, const char* tag) {
    Json objects = Json::array();
    for (std::size_t i = 0; i < names.size(); ++i) {
        objects.push_back({{"name", names[i]}, {"kind", "tensor"}, {"shape", {1}}, {"format", "BF16"},
                           {"layout", "contiguous-le-v1"}, {"offset", i * 256}, {"bytes", 2}});
    }
    return test::artifact_fixture::write_fixture(
        {{"identity", {{"model_id", "offload-guard"}, {"weights_id", "test"}}}, {"objects", objects}}, tag);
}

static void run(const char* label, const std::vector<std::string>& names, bool embeddings, bool output_head) {
    auto fixture = write_names(names, label);
    artifact::Reader reader(fixture.path);
    artifact::Binder binder(reader);
    try {
        binder.set_offload(std::nullopt, 0, 0, false, embeddings, output_head);
    } catch (const std::invalid_argument& e) {
        std::printf("%s threw %s\n", label, e.what());
        return;
    }
    std::printf("%s ok embedding_offloaded=%d head_offloaded=%d\n", label,
                binder.offloads("text/token_embedding"), binder.offloads("text/output_head"));
}

int main() {
    const std::vector<std::string> tied{"text/token_embedding", "text/final_norm"};
    const std::vector<std::string> untied{"text/token_embedding", "text/final_norm", "text/output_head"};
    run("tied-embeddings", tied, true, false);
    run("tied-both", tied, true, true);
    run("tied-head-only", tied, false, true);
    run("tied-none", tied, false, false);
    run("untied-embeddings", untied, true, false);
    run("no-embedding", {"vision/patch_embedding"}, true, false);
}
"""


def test_the_real_binder_refuses_only_the_unasked_tied_head(tmp_path):
    inc = json_include()
    if inc is None:
        pytest.skip("nlohmann/json.hpp not found (FORK_FC_DEPS/json-src/include, csrc/build*/_deps or /usr/include)")
    src = tmp_path / "binder_probe.cpp"
    src.write_text(BINDER_PROBE, encoding="utf-8")
    exe = tmp_path / "binder_probe"
    art = REPO / "csrc/src/serve/artifact"
    subprocess.run(
        [compiler(), "-std=c++20", "-O0", "-isystem", str(inc), f"-I{REPO / 'csrc/src/serve'}",
         f"-I{REPO / 'csrc/src/testing/serve'}", f"-I{FORK_INCLUDE}", str(src), str(art / "binder.cpp"),
         str(art / "reader.cpp"), str(art / "storage_layouts.cpp"), "-o", str(exe)],
        check=True,
    )
    out = dict(
        line.split(" ", 1) for line in subprocess.run(
            [str(exe)], check=True, capture_output=True, text=True, cwd=tmp_path).stdout.splitlines()
    )
    assert out["tied-embeddings"].startswith("threw [fork T153] --offload-embeddings refused"), out
    # Upstream's placement wherever the guard does not refuse: a tied head offloads the shared table when asked.
    assert out["tied-both"] == "ok embedding_offloaded=1 head_offloaded=1", out
    assert out["tied-head-only"] == "ok embedding_offloaded=1 head_offloaded=1", out
    assert out["tied-none"] == "ok embedding_offloaded=0 head_offloaded=0", out
    assert out["untied-embeddings"] == "ok embedding_offloaded=1 head_offloaded=0", out
    assert out["no-embedding"] == "ok embedding_offloaded=1 head_offloaded=0", out


def test_the_one_call_site_is_in_set_offload_after_the_flags():
    text = BINDER.read_text(encoding="utf-8")
    assert text.count('#include "surogate_fork/offload_guard.h" // fork ledger T153') == 1
    assert text.count("surogate_fork::") == 1, "the guard is the binder's only fork call"
    start = text.index("void Binder::set_offload(")
    body = text[start : text.index("\n}\n", start)]
    call = re.search(
        r"offload_output_head_ = output_head;\s*surogate_fork::offload_guard::check_tied_head\(embeddings, output_head, "
        r'has\("text/token_embedding"\),\s*has\("text/output_head"\)\); // fork ledger T153\s*host_moe_layers_\.clear\(\);',
        body,
    )
    assert call, "the T153 call moved or changed: review the guard against Binder::set_offload"
    # The guard's notion of a tied head is the one offloads() already uses for --offload-output-head.
    assert 'offload_output_head_ && !has("text/output_head")' in text


def test_the_binder_library_gets_the_fork_include_root():
    text = CMAKE.read_text(encoding="utf-8")
    assert 'target_include_directories(sinfer_artifact PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")' in text
    assert "sinfer_artifact" in (REPO / "csrc/CMakeLists.txt").read_text(encoding="utf-8")
    assert "${SERVE_ROOT}/artifact/binder.cpp" in (REPO / "csrc/CMakeLists.txt").read_text(encoding="utf-8")
