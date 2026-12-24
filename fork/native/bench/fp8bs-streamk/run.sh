#!/bin/sh
# Stream-K for the serve engine's sm_12x block-scaled FP8 GEMM (ledger T141). No GPU:
#
#   run.sh BUILD_DIR [TOKENS ...]
#       Builds probe.cu against the build's CUTLASS (BUILD_DIR/_deps/cutlass-src, or CUTLASS_DIR) and prints, for the
#       Qwen3-8B and 4B prompt GEMMs at TOKENS tokens (default 512 1024 2048 4096 8192) and both switch values (1 and
#       force), the data-parallel waves, CUTLASS's stream-K decomposition and workspace on SM_COUNT SMs (default 170)
#       and the estimated ratio of the two kernels' times. Exit 1 when surogate_fork/fp8bs_streamk.h disagrees with
#       CUTLASS or a workspace exceeds the cap.
#
# The RTX 5090 measurements are fork/card/experiments.toml's T141-* entries (upstream's sinfer_fp8_block_gemm_bench
# and the serve board).
#
# environment: OUT=<dir> (default: a new directory under ${TMPDIR:-/tmp}), SM_COUNT=170, NVCC.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
BUILD=$(cd "${1:?usage: run.sh BUILD_DIR [TOKENS ...]}" && pwd)
shift
OUT=${OUT:-$(mktemp -d "${TMPDIR:-/tmp}/fp8bs-streamk.XXXXXX")}
mkdir -p "$OUT"
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
CUTLASS=${CUTLASS_DIR:-$BUILD/_deps/cutlass-src}
[ -d "$CUTLASS/include/cutlass" ] || { echo "run.sh: no CUTLASS at $CUTLASS (set CUTLASS_DIR)" >&2; exit 1; }
"$NVCC" -std=c++20 -O2 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a \
    -I"$ROOT/csrc/src/serve" -I"$ROOT/csrc/src/third_party" -I"$ROOT/fork/native/include" \
    -I"$CUTLASS/include" -I"$CUTLASS/tools/util/include" "$HERE/probe.cu" -lcudart -o "$OUT/probe"
"$OUT/probe" "$@"
