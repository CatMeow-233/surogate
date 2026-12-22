#!/usr/bin/env bash
# Times the CPU AdamW pass with FP32 moments (upstream's loops, and T15's with SUROGATE_FORK_CPU_ADAMW_SIMD=1) against
# the 8-bit state of fork ledger T38, and the gradient norm with and without SUROGATE_FORK_CPU_NORM_ILP=1 (T39), with
# adam8bench.cpp linked against the trainer's own objects: cpu_adamw.cpp, cpu_step_kernels.cpp and cpu_adamw8bit.cpp
# compiled with their commands from compile_commands.json (per-source flags included). Then runs the noisy-quadratic
# comparison of the two moment formats. Prints one line per run; fork/docs/performance.md ("cpu_training 的 8-bit
# CPU AdamW 状态") records the results and the host. No GPU is needed, only the CUDA headers the build uses.
#
# usage: fork/native/bench/cpu-optimizer/adam8.sh BUILD_DIR [OUT_DIR]
#   BUILD_DIR  a csrc build directory configured with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON (see run.sh)
#   OUT_DIR    objects and binaries (default: a new directory under ${TMPDIR:-/tmp})
# environment:
#   ROUNDS=<n>    repetitions of the timing matrix (default 3); report the range across rounds
#   REPS=<n>      timed steps inside each run (default 3, after one warm-up step); the median is printed
#   SHAPE=<shape> the model of the AdamW and norm rows (default llama:8:896:4864:32000, as step.sh's small model)
#   PINS="1 2 4"  CPUs in the calling thread's mask for each row
#   QUALITY=0     skip the noisy-quadratic comparison
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
BUILD=$(cd "${1:?usage: adam8.sh BUILD_DIR [OUT_DIR]}" && pwd)
[[ -f $BUILD/compile_commands.json ]] || {
    echo "adam8.sh: $BUILD has no compile_commands.json;" \
        "run: cmake -S csrc -B $BUILD -DCMAKE_EXPORT_COMPILE_COMMANDS=ON" >&2
    exit 1
}
OUT=${2:-$(mktemp -d "${TMPDIR:-/tmp}/cpu-adam8-bench.XXXXXX")}
mkdir -p "$OUT"

# The compile command of one source, without its -o/-c operands, one argument per line.
args_of() {
    python3 - "$BUILD/compile_commands.json" "$1" <<'PY'
import json, shlex, sys
for entry in json.load(open(sys.argv[1])):
    if entry["file"].endswith(sys.argv[2]):
        args = entry.get("arguments") or shlex.split(entry["command"])
        break
else:
    sys.exit(sys.argv[2] + " is not in compile_commands.json (configure the build after the T38 change)")
out, skip = [], False
for a in args:
    if skip:
        skip = False
    elif a in ("-o", "-c"):
        skip = True
    else:
        out.append(a)
print("\n".join(out))
PY
}
mapfile -t ADAMW_CC < <(args_of runtime/optimizers/cpu_adamw.cpp)
mapfile -t KERNEL_CC < <(args_of fork/native/src/cpu_step_kernels.cpp)
mapfile -t ADAM8_CC < <(args_of fork/native/src/cpu_adamw8bit.cpp)

echo "+ compiling cpu_adamw.cpp, cpu_step_kernels.cpp, cpu_adamw8bit.cpp and adam8bench.cpp" >&2
"${ADAMW_CC[@]}" -c "$ROOT/csrc/src/runtime/optimizers/cpu_adamw.cpp" -o "$OUT/cpu_adamw.o"
"${KERNEL_CC[@]}" -c "$ROOT/fork/native/src/cpu_step_kernels.cpp" -o "$OUT/kernels.o"
"${ADAM8_CC[@]}" -c "$ROOT/fork/native/src/cpu_adamw8bit.cpp" -o "$OUT/adam8.o"
"${ADAMW_CC[@]}" -c "$HERE/adam8bench.cpp" -o "$OUT/adam8bench.o"
"${ADAMW_CC[0]}" "$OUT/adam8bench.o" "$OUT/cpu_adamw.o" "$OUT/kernels.o" "$OUT/adam8.o" -o "$OUT/adam8bench" \
    -fopenmp -pthread

SHAPE=${SHAPE:-llama:8:896:4864:32000}
REPS=${REPS:-3}
B=$OUT/adam8bench
for round in $(seq "${ROUNDS:-3}"); do
    for pin in ${PINS:-1 2 4}; do
        echo "round=$round $(env -u SUROGATE_FORK_CPU_ADAMW_SIMD "$B" fp32-bf16 "$SHAPE" "$pin" "$REPS")"
        echo "round=$round $(SUROGATE_FORK_CPU_ADAMW_SIMD=1 "$B" fp32-bf16 "$SHAPE" "$pin" "$REPS")"
        echo "round=$round $("$B" 8bit-bf16 "$SHAPE" "$pin" "$REPS")"
        echo "round=$round $(SUROGATE_FORK_CPU_ADAMW_SIMD=1 "$B" fp32-f32 "$SHAPE" "$pin" "$REPS")"
        echo "round=$round $("$B" 8bit-f32 "$SHAPE" "$pin" "$REPS")"
        echo "round=$round $(env -u SUROGATE_FORK_CPU_NORM_ILP "$B" norm "$SHAPE" "$pin" "$REPS")"
        echo "round=$round $(SUROGATE_FORK_CPU_NORM_ILP=1 "$B" norm "$SHAPE" "$pin" "$REPS")"
    done
done

[[ ${QUALITY:-1} == 0 ]] && exit 0
# Curvatures over 1, 2 and 4 decades per element, and over 4 decades with one curvature per 32-element group.
for spec in "1" "2" "4" "4 group"; do
    # shellcheck disable=SC2086
    "$B" quality 32768 1000 $spec | sed "s/^/quality /"
done
