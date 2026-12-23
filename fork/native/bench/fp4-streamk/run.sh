#!/usr/bin/env bash
# Stream-K for the training SM120 NVFP4 GEMM (ledger T97, roadmap train-native #15). Two parts:
#
#   run.sh probe BUILD_DIR [TOKENS ...]
#       No GPU. Builds probe.cu against the build's CUTLASS (BUILD_DIR/_deps/cutlass-src) and prints, for every
#       NVFP4 GEMM of Qwen3 0.6B/1.7B/4B/8B at TOKENS tokens per micro-batch (default 4096), the data-parallel
#       waves, CUTLASS's stream-K decomposition and workspace on SM_COUNT SMs (default 170) and the estimated
#       ratio of the two kernels' times. Exit 1 when surogate_fork/nvfp4_fp4_sched.h disagrees with CUTLASS.
#
#   run.sh bench BUILD_DIR [M N K ...]
#       One RTX 5090 (or any SM 12.x card). Builds bench.cu against BUILD_DIR/libsurogate-common.so (a training
#       build of this checkout: `make build` or `cmake --build csrc/build`), then runs it once per setting of
#       SUROGATE_FORK_FP4_SCHED (dp, dp128, auto, sk) on the shapes given (default below) and prints:
#         BENCH ... lines of each process;
#         VERDICT M N K: dp / sk / auto times, sk's speed-up, whether dp128 gives dp's bits (bit identity of the
#         128x128 tile), whether stream-K is deterministic and within 1e-2 of dp.
#       The default shapes: the roadmap's microbenchmark (M=4096, K=24576, N=4096: 512 tiles, against N=3840: 480
#       tiles, which data-parallel scheduling predicts at 1.33x the time for 1.067x the work; the first is also 8B's
#       gate_up input gradient), the 8B o (4096^3), qkv dgrad and down forward, the 0.6B o and gate_up weight
#       gradients and qkv dgrad, all of which auto sends to stream-K, and 8B gate_up forward and 4B gate_up wgrad,
#       which it leaves alone (fork/docs/performance.md, T97).
#
# environment: OUT=<dir> (default: a new directory under ${TMPDIR:-/tmp}), REPEATS=5, MIN_MS=200, SM_COUNT=170.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
PART=${1:?usage: run.sh probe|bench BUILD_DIR [...]}
BUILD=$(cd "${2:?usage: run.sh probe|bench BUILD_DIR [...]}" && pwd)
shift 2
OUT=${OUT:-$(mktemp -d "${TMPDIR:-/tmp}/fp4-streamk.XXXXXX")}
mkdir -p "$OUT"
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
CUTLASS=${CUTLASS_DIR:-$BUILD/_deps/cutlass-src}
FLAGS=(-std=c++20 -O2 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a
       -I"$ROOT/fork/native/include")

case $PART in
probe)
    [[ -d $CUTLASS/include/cutlass ]] || { echo "run.sh: no CUTLASS at $CUTLASS (set CUTLASS_DIR)" >&2; exit 1; }
    "$NVCC" "${FLAGS[@]}" -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" "$HERE/probe.cu" -o "$OUT/probe"
    status=0
    for tokens in "${@:-4096}"; do "$OUT/probe" "$tokens" || status=$?; done
    exit $status
    ;;
bench)
    LIB=$(find "$BUILD" -maxdepth 2 -name 'libsurogate-common.so' -print -quit)
    [[ -n $LIB ]] || { echo "run.sh: no libsurogate-common.so under $BUILD" >&2; exit 1; }
    "$NVCC" "${FLAGS[@]}" "$HERE/bench.cu" -L"$(dirname "$LIB")" -lsurogate-common \
        -Xlinker -rpath="$(dirname "$LIB")" -o "$OUT/bench"
    if [[ $# -eq 0 ]]; then
        set -- 4096 4096 24576  4096 3840 24576 \
               4096 4096 4096  4096 4096 6144  4096 4096 12288 \
               1024 2048 4096  6144 1024 4096  4096 1024 4096 \
               4096 24576 4096  19456 2560 4096
    fi
    for sched in dp dp128 auto sk; do
        echo "+ SUROGATE_FORK_FP4_SCHED=$sched" >&2
        SUROGATE_FORK_FP4_SCHED=$sched "$OUT/bench" "$@" 2> "$OUT/$sched.stderr" | tee "$OUT/$sched.txt"
        grep '^\[fork T97\]' "$OUT/$sched.stderr" || true
    done
    python3 -I - "$OUT" <<'PY'
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = {}
for sched in ("dp", "dp128", "auto", "sk"):
    for line in (out / f"{sched}.txt").read_text().splitlines():
        m = re.match(r"BENCH sched=(\S+) M=(\d+) N=(\d+) K=(\d+) us=([\d.]+) tflops=\S+ hash=(\w+)(.*)", line)
        if m:
            rows.setdefault(m.group(2, 3, 4), {})[m.group(1)] = (float(m.group(5)), m.group(6), m.group(7))
bad = 0
for (M, N, K), r in rows.items():
    dp, sk = r.get("dp"), r.get("sk-direct")
    if dp is None:
        continue
    same128 = r.get("dp128", (0, None))[1] == dp[1]
    extra = sk[2] if sk else ""
    ok = sk is not None and "WRONG" not in extra
    bad += 0 if ok else 1
    print(f"VERDICT M={M} N={N} K={K} dp_us={dp[0]:.2f} sk_us={sk[0] if sk else float('nan'):.2f} "
          f"auto_us={r.get('auto', (float('nan'),))[0]:.2f} sk_speedup={dp[0] / sk[0] if sk else float('nan'):.3f} "
          f"dp128_us={r.get('dp128', (float('nan'),))[0]:.2f} dp128_bit_identical={int(same128)} "
          f"stream_k_ok={int(ok)}{extra}")
sys.exit(1 if bad else 0)
PY
    ;;
*)
    echo "usage: run.sh probe|bench BUILD_DIR [...]" >&2
    exit 2
    ;;
esac
