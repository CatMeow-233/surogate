#!/bin/sh
# Builds stream.c and prints its STREAM line twice: with every hardware thread, then with one thread (one core's
# rate). For the card's ARM-host-stream row (fork/card/experiments.toml); no GPU.
# usage: fork/native/bench/host-stream/run.sh [OUT_DIR]
#   OUT_DIR   where the binary goes (default: a new directory under ${TMPDIR:-/tmp})
# environment: CC (default cc), STREAM_MIB (MiB per array, default 1024), STREAM_REPS (default 10)
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$(mktemp -d "${TMPDIR:-/tmp}/host-stream.XXXXXX")}
mkdir -p "$OUT"
"${CC:-cc}" -O3 -fopenmp -o "$OUT/stream" "$HERE/stream.c"
THREADS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
"$OUT/stream" "$THREADS"
"$OUT/stream" 1
