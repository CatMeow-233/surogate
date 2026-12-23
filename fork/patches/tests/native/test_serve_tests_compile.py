"""Ledger topic T99: the interposer of csrc/src/testing/serve/test_dflash_admission.cpp compiles when cuda_runtime.h
overloads cudaMemcpyAsync (CUDA 13.5 adds a template beside the C function).

The interposer is cut out of the test source and compiled against a small stand-in for the toolkit's declarations, with
and without the overload, so the check needs no CUDA toolkit. Upstream's spelling, decltype(&cudaMemcpyAsync), is
compiled the same way and must fail with the overload: otherwise the stand-in would prove nothing.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
SOURCE = REPO / "csrc/src/testing/serve/test_dflash_admission.cpp"
UPSTREAM = 'reinterpret_cast<decltype(&cudaMemcpyAsync)>(dlsym(RTLD_NEXT, "cudaMemcpyAsync"))'
HEADER = """
#include <cstddef>
#include <dlfcn.h>
#define CUDARTAPI
enum cudaError_t { cudaSuccess };
enum cudaMemcpyKind { cudaMemcpyHostToDevice };
typedef struct CUstream_st* cudaStream_t;
struct cudaMemcpyAttributes;
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
namespace sinfer::family { struct DFlashDecodeIngress { int x; }; }
static const void* ingress_source = nullptr;
"""
OVERLOAD = """
template <typename T, typename U>
static inline cudaError_t cudaMemcpyAsync(T, U, const std::size_t, cudaMemcpyAttributes*, cudaStream_t) {
    return cudaSuccess;
}
"""


def interposer() -> str:
    text = SOURCE.read_text(encoding="utf-8")
    start = text.index('extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(')
    return text[start : text.index("\n}\n", start) + 3]


def compiles(tmp_path, body: str, overload: bool) -> bool:
    compiler = next((c for c in ("c++", "g++", "clang++") if shutil.which(c)), None)
    if compiler is None:
        pytest.skip("no C++ compiler")
    source = tmp_path / "interposer.cpp"
    source.write_text(HEADER + (OVERLOAD if overload else "") + body, encoding="utf-8")
    return subprocess.run([compiler, "-std=c++20", "-fsyntax-only", str(source)], capture_output=True).returncode == 0


@pytest.mark.parametrize("overload", [False, True])
def test_the_interposer_compiles_with_and_without_the_overload(tmp_path, overload):
    assert compiles(tmp_path, interposer(), overload)


def test_upstreams_spelling_fails_with_the_overload(tmp_path):
    body = interposer()
    start = body.index("reinterpret_cast<")
    upstream = body[:start] + UPSTREAM + body[body.index(";", start) :]
    assert compiles(tmp_path, upstream, overload=False)
    assert not compiles(tmp_path, upstream, overload=True)
