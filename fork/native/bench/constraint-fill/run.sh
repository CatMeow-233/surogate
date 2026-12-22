#!/usr/bin/env bash
# Host time of one decode round's grammar-mask work (ledger T43): upstream's serial accept + fill per row against the
# fork's fill pool (SUROGATE_SERVE_CONSTRAINT_THREADS), on the engine's own grammar code
# (csrc/src/serve/runtime/contract/constraint.cpp: llguidance for JSON schemas, xgrammar for tool-call tags) over a
# real tokenizer vocabulary. bench.cpp explains the workload; fork/docs/performance.md records the results and the
# host. No GPU is used and none is needed; the copies are not part of this measurement.
#
# usage: fork/native/bench/constraint-fill/run.sh BUILD_DIR TOKENIZER_JSON [OUT_DIR]
#   BUILD_DIR       a serve build directory whose grammar libraries are built: after `make serve-build`, or
#                   `cmake --build BUILD_DIR --target surogate_xgrammar surogate_llguidance_build`
#   TOKENIZER_JSON  a byte-level BPE tokenizer.json, e.g. the one of Qwen/Qwen3-8B
#   OUT_DIR         objects, the vocabulary file and the binary (default: a new directory under ${TMPDIR:-/tmp})
# environment:
#   DOMAIN=<n>        the model's token domain, the bitmask width (default 151936, Qwen3-8B)
#   STOPS="<id> ..."  stop token ids (default "151645 151643", Qwen3's <|im_end|> and <|endoftext|>)
#   ROWS=16,32,64     constrained rows per round;  THREADS=1,2,4  pool sizes;  REPEATS=3  runs of the whole matrix
#   PASSES=5          passes over the trajectories per run (the arms are interleaved round by round in each pass)
#   ENCODE=greedy     the JSON compiler's encode callback: greedy (counted, as production passes one) or none
#   CPUS=<list>       run the bench under taskset -c <list> (default: no pinning; the allowed CPUs are printed)
#   TSAN=1            also build the bench with -fsanitize=thread and run it once on 16 rows with 4 threads
#                     (llguidance and xgrammar are not instrumented: races inside them are not seen)
#   XGRAMMAR_SRC, XGRAMMAR_LIB, LLGUIDANCE_SRC, LLGUIDANCE_LIB, JSON_INCLUDE  override what is found in BUILD_DIR
# Other processes on the host distort the pool arms most: a pool thread that waits for a CPU delays the whole round.
# Read the verdict line of each (grammar, rows): only VALID lines, whose null control (a second serial arm) is within
# 10% of the serial arm, say anything about the pool.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
BUILD=$(cd "${1:?usage: run.sh BUILD_DIR TOKENIZER_JSON [OUT_DIR]}" && pwd)
TOKENIZER=${2:?usage: run.sh BUILD_DIR TOKENIZER_JSON [OUT_DIR]}
OUT=${3:-$(mktemp -d "${TMPDIR:-/tmp}/constraint-fill-bench.XXXXXX")}
mkdir -p "$OUT"

XGRAMMAR_SRC=${XGRAMMAR_SRC:-$BUILD/_deps/surogate_xgrammar-src}
LLGUIDANCE_SRC=${LLGUIDANCE_SRC:-$BUILD/_deps/surogate_llguidance-src}
JSON_INCLUDE=${JSON_INCLUDE:-$BUILD/_deps/json-src/single_include}
LLGUIDANCE_LIB=${LLGUIDANCE_LIB:-$BUILD/llguidance/release/libllguidance.a}
XGRAMMAR_LIB=${XGRAMMAR_LIB:-$(find "$BUILD" -name libsurogate_xgrammar.a -print -quit)}
for path in "$XGRAMMAR_SRC/include" "$LLGUIDANCE_SRC/parser/llguidance.h" "$JSON_INCLUDE/nlohmann/json.hpp" \
    "$LLGUIDANCE_LIB" "$XGRAMMAR_LIB"; do
    [[ -e $path ]] || {
        echo "run.sh: $path is missing; build the grammar libraries first:" \
            "cmake --build $BUILD --target surogate_xgrammar surogate_llguidance_build" >&2
        exit 1
    }
done

CXX=${CXX:-g++}
echo "+ compiling constraint.cpp, host_worker_pool.cpp and bench.cpp with $CXX -O3" >&2
build() { # build OUTPUT EXTRA_FLAGS...
    local output=$1
    shift
    "$CXX" -std=c++20 -DNDEBUG -pthread "$@" \
        -I"$ROOT/csrc/src/serve" -I"$ROOT/fork/native/include" -I"$JSON_INCLUDE" \
        -isystem "$XGRAMMAR_SRC/include" -isystem "$XGRAMMAR_SRC/3rdparty/dlpack/include" -I"$LLGUIDANCE_SRC/parser" \
        "$ROOT/csrc/src/serve/runtime/contract/constraint.cpp" "$ROOT/csrc/src/serve/core/host_worker_pool.cpp" \
        "$HERE/bench.cpp" "$XGRAMMAR_LIB" "$LLGUIDANCE_LIB" -ldl -lm -o "$output"
}
build "$OUT/bench" -O3

# shellcheck disable=SC2086  # STOPS is a list of ids
python3 -I "$HERE/vocab_dump.py" "$TOKENIZER" "$OUT/vocab.svoc" "${DOMAIN:-151936}" ${STOPS:-151645 151643}
PIN=()
if [[ -n ${CPUS:-} ]]; then PIN=(taskset -c "$CPUS"); fi
echo "host: $(nproc) CPUs online to this shell, allowed $(grep Cpus_allowed_list /proc/self/status | cut -f2)," \
    "pinning ${CPUS:-none}, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
for repeat in $(seq "${REPEATS:-3}"); do
    echo "repeat=$repeat load_before=$(cut -d' ' -f1-3 /proc/loadavg)"
    "${PIN[@]}" "$OUT/bench" "$OUT/vocab.svoc" "${ROWS:-16,32,64}" "${THREADS:-1,2,4}" 1000000 0 "${PASSES:-5}" \
        "${ENCODE:-greedy}"
    echo "repeat=$repeat load_after=$(cut -d' ' -f1-3 /proc/loadavg)"
done
if [[ ${TSAN:-0} == 1 ]]; then
    echo "+ building and running the bench with -fsanitize=thread" >&2
    build "$OUT/bench-tsan" -O1 -g -fsanitize=thread
    TSAN_OPTIONS=${TSAN_OPTIONS:-halt_on_error=0} "$OUT/bench-tsan" "$OUT/vocab.svoc" 16 4 1000000 0 1 "${ENCODE:-greedy}"
fi
