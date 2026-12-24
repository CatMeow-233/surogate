"""The block emulator the host checks of device code run on (fork/native/tests/host/probe_fibers.h).

It must give what one CUDA block guarantees and expose what a block does not guarantee: writes before a
__syncthreads are visible after it, a missing __syncthreads shows as a stale value, and a barrier that some thread
never reaches ends the program with a message instead of hanging it. Needs a C++20 compiler, no GPU.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

HOST = Path(__file__).resolve().parents[4] / "fork/native/tests/host"

PROGRAM = r"""
#include <cstdio>
#include <cstring>
#include "probe_fibers.h"
using surogate_fork::probe::FiberBarrier;
using surogate_fork::probe::Fibers;
static unsigned tid = 0;
static FiberBarrier block{256};
static FiberBarrier warps[8] = {FiberBarrier{32}, FiberBarrier{32}, FiberBarrier{32}, FiberBarrier{32},
                                FiberBarrier{32}, FiberBarrier{32}, FiberBarrier{32}, FiberBarrier{32}};
static int shared_a[256], shared_b[256], seen[256];

int main(int argc, char** argv) {
    const char* what = argc > 1 ? argv[1] : "";
    Fibers fibers{tid};
    if (!std::strcmp(what, "synced")) {
        int bad = 0;
        for (int round = 1; round <= 4; ++round) {
            for (int& s : seen) s = 0;
            fibers.run([&] {
                const unsigned me = tid;  // a local lives on the fiber's own stack
                shared_a[me] = static_cast<int>(me) * round;
                block.arrive_and_wait();
                const int right = shared_a[(me + 1) % 256];
                block.arrive_and_wait();
                shared_b[me] = right;
                warps[me / 32].arrive_and_wait();
                int sum = 0;
                for (unsigned i = me & ~31u; i < (me & ~31u) + 32; ++i) sum += shared_b[i];
                warps[me / 32].arrive_and_wait();
                block.arrive_and_wait();
                bad += tid != me || right != static_cast<int>((me + 1) % 256) * round;
                int expect = 0;
                for (unsigned i = me & ~31u; i < (me & ~31u) + 32; ++i) expect += static_cast<int>((i + 1) % 256) * round;
                bad += sum != expect;
                ++seen[me];
            });
            for (int s : seen) bad += s != 1;
        }
        std::printf("bad %d\n", bad);
        return bad != 0;
    }
    if (!std::strcmp(what, "unsynced")) {  // thread t reads what t + 1 (or t - 1) writes, with no barrier in between
        int stale[2][2] = {};
        const int phases = 3;
        for (int up = 0; up < 2; ++up) {
            for (int run = 0; run < 2; ++run) {
                std::memset(shared_a, 0, sizeof(shared_a));
                int count = 0;
                fibers.run([&] {
                    const unsigned me = tid;
                    for (int p = 1; p <= phases; ++p) {
                        shared_a[me] = p;
                        const unsigned other = up ? (me + 1) % 256 : (me + 255) % 256;
                        count += shared_a[other] != p;
                        block.arrive_and_wait();
                    }
                });
                stale[up][run] = count;
            }
        }
        std::printf("stale %d %d %d %d\n", stale[0][0], stale[0][1], stale[1][0], stale[1][1]);
        return 0;
    }
    if (!std::strcmp(what, "left")) {  // thread 7 returns early
        fibers.run([&] {
            if (tid == 7) return;
            block.arrive_and_wait();
        });
    }
    if (!std::strcmp(what, "two")) {  // two emulated blocks in one program, used in turn
        Fibers second{tid};
        int n = 0;
        for (int i = 0; i < 6; ++i) (i % 2 ? second : fibers).run([&] { block.arrive_and_wait(); ++n; });
        std::printf("ran %d\n", n);
        return n != 6 * 256;
    }
    return 9;
}
"""


@pytest.fixture(scope="module")
def program(tmp_path_factory) -> Path:
    compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("needs a C++20 compiler (CXX, g++, clang++ or c++)")
    build = tmp_path_factory.mktemp("probe-fibers")
    (build / "p.cpp").write_text(PROGRAM, encoding="utf-8")
    cmd = [compiler, "-std=c++20", "-O2", "-Wall", "-Werror", f"-I{HOST}", str(build / "p.cpp"), "-o", str(build / "p")]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-4000:]
    return build / "p"


def run(program: Path, what: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(program), what], capture_output=True, text=True, timeout=60)


def test_every_thread_runs_once_and_sees_what_was_written_before_a_barrier(program):
    result = run(program, "synced")
    assert result.returncode == 0 and result.stdout == "bad 0\n", result.stdout + result.stderr


def test_a_missing_barrier_shows_as_stale_values_in_both_directions(program):
    result = run(program, "unsynced")
    stale = [int(n) for n in result.stdout.split()[1:]]
    # In every block some phase runs against the direction of the read, so each of the four runs sees old values.
    assert len(stale) == 4 and min(stale) >= 255, result.stdout


def test_a_thread_that_leaves_the_block_ends_the_program_with_a_message(program):
    result = run(program, "left")
    assert result.returncode == 3
    assert "FAIL block_barrier 255 threads wait at a barrier that the other 1 can no longer reach" in result.stdout


def test_one_program_can_hold_several_blocks(program):
    result = run(program, "two")
    assert result.returncode == 0 and result.stdout == "ran 1536\n", result.stdout + result.stderr
