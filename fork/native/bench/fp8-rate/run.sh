#!/usr/bin/env bash
# FP8 matrix-rate probe (fork ledger T111; roadmap train-native items 13 and 14, zero-code experiment Z7).
#
# Builds fp8_rate_probe.cu with the CUDA flags of a configured csrc build (the compile command of
# fork/native/src/fp8_bs_gemm.cu in compile_commands.json, so the same CUTLASS and nvcc), links it with cuBLASLt,
# runs it, then (when nsys is installed) runs it once more under nsys to name the cuBLASLt kernels, and (when
# cuobjdump is installed) disassembles each named kernel from the libcublasLt the probe loaded and counts its
# matrix instructions: QMMA.16832.F32.* is the plain FP8 form, QMMA.SF.16832.F32.*.E8 the block-scaled one.
# Prints one line per measurement (fp8_rate_probe.cu describes the lines); fork/docs/performance.md
# ("FP8 矩阵指令的速率") says how to read them. The probe needs compute capability 12.x (exit 77 otherwise).
#
# usage: fork/native/bench/fp8-rate/run.sh BUILD_DIR [OUT_DIR]
#   BUILD_DIR  a csrc build directory configured with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON after the T110 change
#   OUT_DIR    objects, binary and logs (default: a new directory under ${TMPDIR:-/tmp})
# environment:
#   PROBE_ARGS="--quick"   arguments of the probe (default: all Qwen3 shapes, the MoE section, 7 repetitions)
#   NSYS=0                 skip the nsys pass;  SASS=0  skip the disassembly
#   CUBLASLT_DIR=<dir>     directory of the libcublasLt.so.* to load (default: the dynamic loader's choice; set it to
#                          the one the trainer loads, e.g. .venv/lib/python3.*/site-packages/nvidia/cu13/lib)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../../.." && pwd)
BUILD=$(cd "${1:?usage: run.sh BUILD_DIR [OUT_DIR]}" && pwd)
[[ -f $BUILD/compile_commands.json ]] || {
    echo "run.sh: $BUILD has no compile_commands.json; run: cmake -S csrc -B $BUILD -DCMAKE_EXPORT_COMPILE_COMMANDS=ON" >&2
    exit 1
}
OUT=${2:-$(mktemp -d "${TMPDIR:-/tmp}/fp8-rate.XXXXXX")}
mkdir -p "$OUT"

# The compile command of fork/native/src/fp8_bs_gemm.cu without its -o/-c operands and source, one per line.
mapfile -t CU < <(python3 - "$BUILD/compile_commands.json" <<'PY'
import json, shlex, sys
for entry in json.load(open(sys.argv[1])):
    if entry["file"].endswith("fork/native/src/fp8_bs_gemm.cu"):
        args = entry.get("arguments") or shlex.split(entry["command"])
        break
else:
    sys.exit("fork/native/src/fp8_bs_gemm.cu is not in compile_commands.json (configure the build after the T110 change)")
out, skip = [], False
for a in args:
    if skip:
        skip = False
    elif a in ("-o", "-c"):
        skip = True
    elif a.endswith("fp8_bs_gemm.cu") or a in ("-x", "cu"):
        continue
    else:
        out.append(a)
print("\n".join(out))
PY
)
# The probe's kernels need an sm_120a cubin whatever the build targets.
if ! printf '%s\n' "${CU[@]}" | grep -q 'sm_120a\|120a'; then
    CU+=(-gencode arch=compute_120a,code=sm_120a)
fi
EXTRA=()
LINK_COMMON=()
if [[ -f $BUILD/libsurogate-common.so ]]; then
    # the in-tree BF16 grouped GEMM (moe_grouped_gemm) as the MoE baseline
    EXTRA+=(-DFP8_RATE_PROBE_WITH_SUROGATE_COMMON)
    LINK_COMMON=(-L"$BUILD" -lsurogate-common -lcublas -Xlinker -rpath -Xlinker "$BUILD")
fi

echo "+ compiling fp8_bs_gemm.cu and fp8_rate_probe.cu (CUTLASS instances: several minutes)" >&2
"${CU[@]}" -x cu -c "$ROOT/fork/native/src/fp8_bs_gemm.cu" -o "$OUT/fp8_bs_gemm.o"
"${CU[@]}" "${EXTRA[@]}" -x cu -c "$HERE/fp8_rate_probe.cu" -o "$OUT/fp8_rate_probe.o"
"${CU[0]}" "$OUT/fp8_rate_probe.o" "$OUT/fp8_bs_gemm.o" -o "$OUT/fp8_rate_probe" "${LINK_COMMON[@]}" -lcublasLt

if [[ -n ${CUBLASLT_DIR:-} ]]; then
    export LD_LIBRARY_PATH="$CUBLASLT_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
LIB=$(ldd "$OUT/fp8_rate_probe" | awk '/libcublasLt\.so/ {print $3; exit}')
echo "library cublaslt=$LIB"

read -r -a ARGS <<< "${PROBE_ARGS:-}"
set +e
"$OUT/fp8_rate_probe" "${ARGS[@]}" | tee "$OUT/probe.txt"
code=${PIPESTATUS[0]}
set -e
[[ $code -eq 0 ]] || exit "$code"

if [[ ${NSYS:-1} != 0 ]] && command -v nsys >/dev/null; then
    echo "+ naming the cuBLASLt kernels with nsys (Qwen3-8B shapes, cuBLASLt rows only)" >&2
    nsys profile --force-overwrite true -o "$OUT/cublaslt" --export sqlite -t cuda \
        "$OUT/fp8_rate_probe" --quick --cublaslt-only --reps 3 > "$OUT/nsys_probe.txt" 2>&1 || true
    if [[ -f $OUT/cublaslt.sqlite ]]; then
        python3 - "$OUT/cublaslt.sqlite" > "$OUT/kernels.txt" <<'PY'
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute(
    "SELECT s.value, COUNT(*), SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
    "JOIN StringIds s ON k.mangledName = s.id GROUP BY s.value ORDER BY 3 DESC").fetchall()
for name, calls, ns in rows:
    print(f"kernel calls={calls} total_us={ns / 1000:.1f} name={name}")
PY
        cat "$OUT/kernels.txt"
        if [[ ${SASS:-1} != 0 ]] && command -v cuobjdump >/dev/null && [[ -n $LIB ]]; then
            while read -r line; do
                name=${line##*name=}
                case $name in *gemm*|*xmma*|*cutlass*|*Gemm*) ;; *) continue ;; esac
                forms=$(cuobjdump -sass -fun "$name" "$LIB" 2>/dev/null | grep -o 'QMMA[.A-Z0-9]*\|HMMA[.A-Z0-9]*' |
                    sort | uniq -c | awk '{printf "%s%s:%s", (NR > 1 ? "," : ""), $2, $1}')
                echo "sass kernel=$name mma=${forms:-not_in_visible_cubins}"
            done < "$OUT/kernels.txt"
        fi
    fi
fi
echo "out=$OUT"
