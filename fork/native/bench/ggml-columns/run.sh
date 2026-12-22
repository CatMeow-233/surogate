#!/bin/sh
# K-quant decode column scaling on one RTX 5090 (ledger T58).
#
#   fork/native/bench/ggml-columns/run.sh [build-dir] [bench options...]
#
# Builds sinfer_ggml_columns_bench in the serve build directory (default csrc/build-serve, the one
# `make serve-test-build` configures; SUROGATE_SERVE_BENCH is switched on there), records the card's
# conditions, then runs the bench with SUROGATE_SERVE_GGML_DECODE_COLUMNS unset so that the
# "upstream" rows are upstream's routes. Output goes to $OUT (default a new directory under
# ${TMPDIR:-/tmp}, outside the checkout):
#   gpu.csv      nvidia-smi: name, bus, driver, power limit, SM and memory clocks, PCIe width
#   columns.csv  one row per (shape, T, variant, cache); see ggml_columns_bench.cu for the columns
#   ncu.csv      with NCU=1: gpu__time_duration.sum and dram__bytes_read.sum per kernel launch
#
# Lock the clocks first if the host allows it (root), and record the power limit either way:
#   sudo nvidia-smi -i 0 -lgc 2400,2400 ; sudo nvidia-smi -i 0 -pl 575   (or 400, as BENCHMARKS.md)
# CUDA_VISIBLE_DEVICES selects the card; run every A/B pair on the same card.
set -eu

ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
BUILD=${1:-$ROOT/csrc/build-serve}
[ $# -gt 0 ] && shift
OUT=${OUT:-${TMPDIR:-/tmp}/ggml-columns-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT"

cmake -S "$ROOT/csrc" -B "$BUILD" -DSUROGATE_SERVE_BENCH=ON >/dev/null
cmake --build "$BUILD" --target sinfer_ggml_columns_bench
BIN=$(find "$BUILD" -type f -name sinfer_ggml_columns_bench | head -n 1)
[ -n "$BIN" ] || { echo "sinfer_ggml_columns_bench not found under $BUILD" >&2; exit 1; }

nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version,power.limit,clocks.sm,clocks.max.sm,clocks.mem,pcie.link.width.current \
    --format=csv > "$OUT/gpu.csv" || true
cat "$OUT/gpu.csv" >&2 || true

env -u SUROGATE_SERVE_GGML_DECODE_COLUMNS -u SUROGATE_FORK_GGML_DECODE_ROWS "$BIN" "$@" > "$OUT/columns.csv"
echo "wrote $OUT/columns.csv" >&2

if [ "${NCU:-0}" = "1" ]; then
    # One cold launch per kernel; the DRAM bytes against the weight bytes show whether each extra
    # column re-reads the weight (upstream K-quants) or not (lean*, plain*, and the other formats'
    # upstream routes); achieved occupancy and waves per SM show T82's residency at T = 1.
    env -u SUROGATE_SERVE_GGML_DECODE_COLUMNS -u SUROGATE_FORK_GGML_DECODE_ROWS ncu --csv --cache-control all --clock-control base \
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__waves_per_multiprocessor,launch__registers_per_thread,launch__occupancy_limit_blocks,launch__occupancy_limit_registers \
        --kernel-name 'regex:dense_decode_kernel|dense_decode_rows_kernel|dense_i8_kernel|columns_kernel|swiglu_|mul_mat_vec_q|dense_affine_|dense_block32_' \
        "$BIN" --repeat 1 --cache cold "$@" > "$OUT/ncu.csv"
    echo "wrote $OUT/ncu.csv" >&2
fi
