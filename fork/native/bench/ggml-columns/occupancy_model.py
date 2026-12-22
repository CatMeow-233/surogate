#!/usr/bin/env python3
"""Occupancy model of one-column GGUF K-quant decode on one RTX 5090 (ledger T82).

For every weight tensor of a GGUF file (or one of the built-in presets) this prints the route a
one-token decode step takes, and for the projections that run dense_decode_kernel (Q4_K, Q5_K and
Q6_K through run_dense: plain linears, linear_add, the attention projections, the LM head, and
gate/up where the SwiGLU pair is too large to fuse) the waves, warps in flight and bytes in flight
per SM of upstream's one-warp blocks and of T82's multi-row blocks, with a modelled time.

THE TIMES ARE A MODEL, NOT A MEASUREMENT. The model: a launch runs in waves of at most
SMs x resident-warps rows (one warp a row); a wave of w rows streams w x row bytes at
min(bandwidth, SMs x (w / SMs) x in-flight bytes a warp / latency), where a warp keeps two
superblocks of its row in flight (dense_k_dot unrolls its superblock loop by 2 and the sm_120a
SASS issues both superblocks' loads before the first dot product). Launch, ramp and the
activation reads are left out, and real block scheduling overlaps a wave's tail with the next.
The bandwidth default is the 1674.5 GB/s read probe measured on a 5090 (surogate/serve
BENCHMARKS); the latency default (700 ns under load) is an assumption: rerun with --latency-ns
to see how the verdicts move. The card measurement in fork/docs/performance.md ("GGUF 单列解码的
多行 block") decides; this only says where a gain can and cannot come from.

  python3 -I fork/native/bench/ggml-columns/occupancy_model.py --preset 27b
  python3 -I fork/native/bench/ggml-columns/occupancy_model.py --gguf <file.gguf>

Residency (resident warps an SM) is what cudaOccupancyMaxActiveBlocksPerMultiprocessor reports for
the kernel's registers (cuda_occupancy.h, cudaOccMaxBlocksPerSMRegsLimit): a warp takes its registers x
32 rounded up to 256 from one of the SM's four 16 K-register sub-partitions, and an SM holds at most 48
warps and 24 blocks. Upstream dense_decode_kernel is block-bound at 24 one-warp blocks an SM on sm_120
(its 45/56/74 registers would allow more). For T82 the launch bounds
(surogate_fork/ggml_decode_rows_policy.h's resident_warps, which the pytest compares with
t82_resident_warps) are only a floor: ptxas may use fewer registers than they allow, and then more
warps fit (Q4_K at 32 warps: 48 registers, 40 warps). The model therefore runs each geometry at the
residency of the registers ptxas gave it (T82_REGISTERS; the nvcc pytest checks that they still give
that residency).
"""

import argparse
import math
import struct
import sys
from pathlib import Path

SMS = 170
MAX_WARPS = 48
MAX_BLOCKS = 24
REGISTERS = 65536
SUB_PARTITIONS = 4
REGISTER_GRANULARITY = 256

# values and bytes per block
BLOCK = {
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "Q8_0": (32, 34), "IQ4_NL": (32, 18),
    "IQ4_XS": (256, 136), "Q3_K": (256, 110), "IQ3_S": (256, 110), "Q2_K": (256, 84), "IQ3_XXS": (256, 98),
    "IQ2_S": (256, 82), "Q4_0": (32, 18), "Q5_0": (32, 22), "Q5_1": (32, 24), "Q4_1": (32, 20),
    "F16": (1, 2), "BF16": (1, 2), "F32": (1, 4),
}
GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K",
              11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
              19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16"}
K_QUANTS = ("Q4_K", "Q5_K", "Q6_K")
# dense_decode_kernel<Codec> registers, sm_120a, nvcc 13.5 (ptxas --resource-usage)
UPSTREAM_REGISTERS = {"Q4_K": 45, "Q5_K": 56, "Q6_K": 74}
# swiglu_decode_kernel<G, U, 2> registers, same compiler: 40 for Q4_K/Q5_K pairs, 48 with a Q6_K side
SWIGLU_REGISTERS = {False: 40, True: 48}
# dense_decode_rows_kernel<Codec, Rows, Warps> registers, same compiler: (format, rows, warps) -> registers
T82_REGISTERS = {
    ("Q4_K", 2, 32): 48, ("Q4_K", 4, 32): 48, ("Q4_K", 8, 32): 48,
    ("Q5_K", 2, 32): 55, ("Q5_K", 4, 32): 56, ("Q5_K", 8, 32): 56,
    ("Q6_K", 2, 32): 64, ("Q6_K", 4, 32): 61, ("Q6_K", 8, 32): 61,
    ("Q4_K", 2, 48): 40, ("Q4_K", 4, 48): 40, ("Q4_K", 8, 48): 40,
    ("Q5_K", 2, 48): 40, ("Q5_K", 4, 48): 40, ("Q5_K", 8, 48): 40,
    ("Q6_K", 2, 48): 40, ("Q6_K", 4, 48): 46, ("Q6_K", 8, 48): 46,
}
FUSED_SWIGLU_LIMIT = 64 * 1024 * 1024  # swiglu_decode_admits at T = 1 for a pair with a K-quant
ROWS = (2, 4, 8)
WARPS = (32, 48)


# Tensor lists read from the GGUF headers of the files named in "source" (Hugging Face repository
# and file); 2-D tensors only, norms and F32 vectors left out.
PRESETS = {
    "27b": {
        "source": "unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-UD-Q4_K_M.gguf",
        # (role, rows, k, type, tensors)
        "tensors": [
            ("attn_gate", 6144, 5120, "IQ4_XS", 15),
            ("attn_gate", 6144, 5120, "Q4_K", 18),
            ("attn_gate", 6144, 5120, "Q5_K", 15),
            ("attn_k", 1024, 5120, "Q4_K", 1),
            ("attn_k", 1024, 5120, "Q5_K", 6),
            ("attn_k", 1024, 5120, "Q6_K", 8),
            ("attn_k", 1024, 5120, "Q8_0", 2),
            ("attn_output", 5120, 6144, "IQ4_XS", 1),
            ("attn_output", 5120, 6144, "Q5_K", 11),
            ("attn_output", 5120, 6144, "Q6_K", 5),
            ("attn_q", 12288, 5120, "IQ4_XS", 10),
            ("attn_q", 12288, 5120, "Q4_K", 4),
            ("attn_q", 12288, 5120, "Q5_K", 2),
            ("attn_q", 12288, 5120, "Q6_K", 1),
            ("attn_qkv", 10240, 5120, "IQ4_NL", 1),
            ("attn_qkv", 10240, 5120, "IQ4_XS", 11),
            ("attn_qkv", 10240, 5120, "Q4_K", 20),
            ("attn_qkv", 10240, 5120, "Q5_K", 16),
            ("attn_v", 1024, 5120, "Q5_K", 6),
            ("attn_v", 1024, 5120, "Q6_K", 2),
            ("attn_v", 1024, 5120, "Q8_0", 9),
            ("ffn_down", 5120, 17408, "IQ3_S", 1),
            ("ffn_down", 5120, 17408, "IQ4_NL", 4),
            ("ffn_down", 5120, 17408, "IQ4_XS", 27),
            ("ffn_down", 5120, 17408, "Q4_K", 9),
            ("ffn_down", 5120, 17408, "Q5_K", 22),
            ("ffn_down", 5120, 17408, "Q6_K", 2),
            ("ffn_gate", 17408, 5120, "IQ4_NL", 3),
            ("ffn_gate", 17408, 5120, "IQ4_XS", 37),
            ("ffn_gate", 17408, 5120, "Q3_K", 1),
            ("ffn_gate", 17408, 5120, "Q4_K", 10),
            ("ffn_gate", 17408, 5120, "Q5_K", 13),
            ("ffn_gate", 17408, 5120, "Q6_K", 1),
            ("ffn_up", 17408, 5120, "IQ3_S", 1),
            ("ffn_up", 17408, 5120, "IQ4_NL", 1),
            ("ffn_up", 17408, 5120, "IQ4_XS", 35),
            ("ffn_up", 17408, 5120, "Q3_K", 1),
            ("ffn_up", 17408, 5120, "Q4_K", 7),
            ("ffn_up", 17408, 5120, "Q5_K", 18),
            ("ffn_up", 17408, 5120, "Q6_K", 2),
            ("nextn.eh_proj", 5120, 10240, "Q6_K", 1),
            ("output", 248320, 5120, "Q6_K", 1),
            ("ssm_alpha", 48, 5120, "Q8_0", 48),
            ("ssm_beta", 48, 5120, "Q8_0", 48),
            ("ssm_out", 5120, 6144, "IQ4_XS", 6),
            ("ssm_out", 5120, 6144, "Q4_K", 4),
            ("ssm_out", 5120, 6144, "Q5_K", 33),
            ("ssm_out", 5120, 6144, "Q6_K", 5),
            ("token_embd", 248320, 5120, "Q4_K", 1),
        ],
        # (gate type, up type, rows, k, layers)
        "pairs": [
            ("IQ4_NL", "IQ4_NL", 17408, 5120, 1),
            ("IQ4_NL", "IQ4_XS", 17408, 5120, 1),
            ("IQ4_NL", "Q5_K", 17408, 5120, 1),
            ("IQ4_XS", "IQ3_S", 17408, 5120, 1),
            ("IQ4_XS", "IQ4_XS", 17408, 5120, 28),
            ("IQ4_XS", "Q3_K", 17408, 5120, 1),
            ("IQ4_XS", "Q4_K", 17408, 5120, 3),
            ("IQ4_XS", "Q5_K", 17408, 5120, 4),
            ("Q3_K", "IQ4_XS", 17408, 5120, 1),
            ("Q4_K", "IQ4_XS", 17408, 5120, 5),
            ("Q4_K", "Q4_K", 17408, 5120, 2),
            ("Q4_K", "Q5_K", 17408, 5120, 3),
            ("Q5_K", "Q4_K", 17408, 5120, 2),
            ("Q5_K", "Q5_K", 17408, 5120, 10),
            ("Q5_K", "Q6_K", 17408, 5120, 1),
            ("Q6_K", "Q6_K", 17408, 5120, 1),
        ],
    },
    "9b": {
        "source": "bartowski/Qwen_Qwen3.5-9B-GGUF Qwen_Qwen3.5-9B-Q5_K_M.gguf",
        # (role, rows, k, type, tensors)
        "tensors": [
            ("attn_gate", 4096, 4096, "Q5_K", 24),
            ("attn_k", 1024, 4096, "Q6_K", 8),
            ("attn_k", 1024, 4096, "Q8_0", 1),
            ("attn_output", 4096, 4096, "Q6_K", 8),
            ("attn_output", 4096, 4096, "Q8_0", 1),
            ("attn_q", 8192, 4096, "Q5_K", 4),
            ("attn_q", 8192, 4096, "Q6_K", 4),
            ("attn_q", 8192, 4096, "Q8_0", 1),
            ("attn_qkv", 8192, 4096, "Q8_0", 24),
            ("attn_v", 1024, 4096, "Q5_K", 4),
            ("attn_v", 1024, 4096, "Q6_K", 4),
            ("attn_v", 1024, 4096, "Q8_0", 1),
            ("ffn_down", 4096, 12288, "Q5_K", 16),
            ("ffn_down", 4096, 12288, "Q6_K", 16),
            ("ffn_down", 4096, 12288, "Q8_0", 1),
            ("ffn_gate", 12288, 4096, "Q5_K", 32),
            ("ffn_gate", 12288, 4096, "Q8_0", 1),
            ("ffn_up", 12288, 4096, "Q5_K", 32),
            ("ffn_up", 12288, 4096, "Q8_0", 1),
            ("nextn.eh_proj", 4096, 8192, "Q8_0", 1),
            ("output", 248320, 4096, "Q6_K", 1),
            ("ssm_out", 4096, 4096, "Q5_K", 12),
            ("ssm_out", 4096, 4096, "Q8_0", 12),
            ("token_embd", 248320, 4096, "Q5_K", 1),
        ],
        # (gate type, up type, rows, k, layers)
        "pairs": [
            ("Q5_K", "Q5_K", 12288, 4096, 32),
            ("Q8_0", "Q8_0", 12288, 4096, 1),
        ],
    },
    "8b": {
        "source": "bartowski/Meta-Llama-3-8B-Instruct-GGUF Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
        # (role, rows, k, type, tensors)
        "tensors": [
            ("attn_k", 1024, 4096, "Q4_K", 32),
            ("attn_output", 4096, 4096, "Q4_K", 32),
            ("attn_q", 4096, 4096, "Q4_K", 32),
            ("attn_v", 1024, 4096, "Q4_K", 16),
            ("attn_v", 1024, 4096, "Q6_K", 16),
            ("ffn_down", 4096, 14336, "Q4_K", 16),
            ("ffn_down", 4096, 14336, "Q6_K", 16),
            ("ffn_gate", 14336, 4096, "Q4_K", 32),
            ("ffn_up", 14336, 4096, "Q4_K", 32),
            ("output", 128256, 4096, "Q6_K", 1),
            ("token_embd", 128256, 4096, "Q4_K", 1),
        ],
        # (gate type, up type, rows, k, layers)
        "pairs": [
            ("Q4_K", "Q4_K", 14336, 4096, 32),
        ],
    },
    "0.8b": {
        "source": "unsloth/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf",
        # (role, rows, k, type, tensors)
        "tensors": [
            ("attn_gate", 2048, 1024, "Q4_K", 18),
            ("attn_k", 512, 1024, "Q4_K", 6),
            ("attn_output", 1024, 2048, "Q4_K", 6),
            ("attn_q", 4096, 1024, "Q4_K", 6),
            ("attn_qkv", 6144, 1024, "Q5_K", 18),
            ("attn_v", 512, 1024, "Q4_K", 2),
            ("attn_v", 512, 1024, "Q6_K", 4),
            ("ffn_down", 1024, 3584, "Q4_K", 12),
            ("ffn_down", 1024, 3584, "Q6_K", 12),
            ("ffn_gate", 3584, 1024, "Q4_K", 24),
            ("ffn_up", 3584, 1024, "Q4_K", 24),
            ("ssm_alpha", 16, 1024, "Q8_0", 18),
            ("ssm_beta", 16, 1024, "Q8_0", 18),
            ("ssm_out", 1024, 2048, "Q5_K", 18),
            ("token_embd", 248320, 1024, "Q6_K", 1),
        ],
        # (gate type, up type, rows, k, layers)
        "pairs": [
            ("Q4_K", "Q4_K", 3584, 1024, 24),
        ],
    },
}


def t82_resident_warps(rows_per_block, warps, has_q6k):
    """surogate_fork::ggml_decode_rows::resident_warps (ggml_decode_rows_policy.h): the floor the
    launch bounds ask for, not the residency on the card (t82_occupancy_warps)."""
    return 40 if warps == 48 and has_q6k and rows_per_block >= 4 else warps


def register_warps(registers, warps_per_block):
    """Resident warps an SM of a kernel with `registers` a thread and `warps_per_block` warps a block,
    as cudaOccupancyMaxActiveBlocksPerMultiprocessor computes it (cuda_occupancy.h,
    cudaOccMaxBlocksPerSMRegsLimit, no shared memory): registers x 32 a warp rounded up to 256, warps
    placed in each of the SM's sub-partitions, then the block and warp limits."""
    per_warp = math.ceil(registers * 32 / REGISTER_GRANULARITY) * REGISTER_GRANULARITY
    warps = SUB_PARTITIONS * (REGISTERS // SUB_PARTITIONS // per_warp)
    blocks = min(MAX_BLOCKS, min(warps, MAX_WARPS) // warps_per_block)
    return blocks * warps_per_block


def t82_occupancy_warps(kind, rows_per_block, warps):
    """Resident warps an SM of dense_decode_rows_kernel<kind, rows_per_block, warps> on sm_120a."""
    return register_warps(T82_REGISTERS[(kind, rows_per_block, warps)], rows_per_block)


def upstream_resident_warps(kind):
    return min(MAX_WARPS, register_warps(UPSTREAM_REGISTERS[kind], 1))


def row_bytes(kind, k):
    values, size = BLOCK[kind]
    return k // values * size


def in_flight_bytes(kind, k):
    """Weight bytes one warp keeps in flight: two superblocks of its row (or the whole row)."""
    values, size = BLOCK[kind]
    return min(row_bytes(kind, k), 2 * size * (256 // values))


def kernel_time_us(rows, kind, k, resident, args, waves=True):
    """Modelled time of one one-column launch of `rows` rows at `resident` warps an SM.

    waves=True: the rows run in strict waves of SMs x resident rows (every warp of a wave
    progresses alike, so a partial last wave runs alone: the upper bound of the tail).
    waves=False: a fluid model with no tail (the lower bound): only the warps an SM keeps in
    flight in steady state limit the rate."""
    capacity = args.sms * resident
    bandwidth = args.bandwidth * 1e9  # bytes/s
    per_warp = in_flight_bytes(kind, k)
    if not waves:
        warps = min(rows, capacity)
        limit = warps * per_warp / (args.latency_ns * 1e-9)
        return rows * row_bytes(kind, k) / min(bandwidth, limit) * 1e6
    remaining, seconds = rows, 0.0
    while remaining > 0:
        wave = min(remaining, capacity)
        limit = wave * per_warp / (args.latency_ns * 1e-9)  # all SMs together
        seconds += wave * row_bytes(kind, k) / min(bandwidth, limit)
        remaining -= wave
    return seconds * 1e6


def shape_report(rows, kind, k, args):
    """Waves, warps an SM in the first and last wave, KB in flight an SM, and the modelled times
    (wave model, fluid model) of upstream and of every T82 geometry."""
    up = upstream_resident_warps(kind)
    waves = rows / (args.sms * up)
    first = min(rows, args.sms * up) / args.sms
    last_rows = rows - math.floor(waves) * args.sms * up if waves > 1 else rows
    last = (last_rows if last_rows > 0 else args.sms * up) / args.sms
    out = {
        "waves": waves, "first_warps": first, "last_warps": last,
        "kb_in_flight": first * in_flight_bytes(kind, k) / 1024,
        "need_kb": args.bandwidth * 1e9 / args.sms * args.latency_ns * 1e-9 / 1024,
        "upstream_us": (kernel_time_us(rows, kind, k, up, args),
                        kernel_time_us(rows, kind, k, up, args, waves=False)),
        "t82": {},
    }
    for r in ROWS:
        for w in WARPS:
            resident = t82_occupancy_warps(kind, r, w)
            out["t82"][(r, w)] = (kernel_time_us(rows, kind, k, resident, args),
                                  kernel_time_us(rows, kind, k, resident, args, waves=False),
                                  rows / (args.sms * resident))
    return out


def read_gguf(path):
    """[(name, rows, k, type)] of the 2-D tensors in a GGUF file's header."""
    with open(path, "rb") as f:
        data = f.read(64 << 20)
    pos = 0

    def take(fmt):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return value[0]

    def string():
        nonlocal pos
        n = take("Q")
        value = data[pos:pos + n].decode("utf-8", "replace")
        pos += n
        return value

    scalars = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}

    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            inner, n = take("I"), take("Q")
            return [value(inner) for _ in range(n)]
        return take(scalars[kind])

    if data[:4] != b"GGUF":
        raise SystemExit(f"{path}: not a GGUF file")
    pos = 4
    take("I")
    tensors, kvs = take("Q"), take("Q")
    for _ in range(kvs):
        string()
        value(take("I"))
    out = []
    for _ in range(tensors):
        name = string()
        dims = [take("Q") for _ in range(take("I"))]
        kind = GGUF_TYPES.get(take("I"), "?")
        take("Q")
        if len(dims) == 2:
            out.append((name, dims[1], dims[0], kind))
    return out


def from_gguf(path):
    import collections
    import re
    tensors, layers = collections.Counter(), collections.defaultdict(dict)
    for name, rows, k, kind in read_gguf(path):
        role = re.sub(r"^blk\.\d+\.", "", name).removesuffix(".weight")
        tensors[(role, rows, k, kind)] += 1
        m = re.match(r"blk\.(\d+)\.(ffn_gate|ffn_up)\.weight$", name)
        if m:
            layers[m.group(1)][m.group(2)] = (kind, rows, k)
    pairs = collections.Counter()
    for layer in layers.values():
        if "ffn_gate" in layer and "ffn_up" in layer:
            pairs[(layer["ffn_gate"][0], layer["ffn_up"][0], layer["ffn_gate"][1], layer["ffn_gate"][2])] += 1
    return {"source": str(path),
            "tensors": [(r, n, k, t, c) for (r, n, k, t), c in sorted(tensors.items())],
            "pairs": [(g, u, n, k, c) for (g, u, n, k), c in sorted(pairs.items())]}


def swiglu_fuses(gate, up, rows, k):
    """swiglu_decode_admits(gate, up, rows, k, tokens = 1), ggml_swiglu.cu."""
    supported = ("Q8_0", "IQ4_NL") + K_QUANTS
    if gate not in supported or up not in supported:
        return False
    if gate in K_QUANTS or up in K_QUANTS:
        return rows * (row_bytes(gate, k) + row_bytes(up, k)) <= FUSED_SWIGLU_LIMIT
    return True


def generic_route(kind, rows):
    """The one-column route and warps of a non-K-quant projection (ggml_linear.cu run_dense)."""
    if kind in ("Q8_0", "IQ4_NL"):
        return "dense_block32_decode_kernel, 4 warps a block, 1 row a warp", rows
    if kind in ("F16", "BF16", "F32"):
        return "dense_f16_decode_kernel", rows
    per_warp = 2 if rows < 4096 else 4
    return f"dense_affine_decode_kernel, 1 warp a block, {per_warp} rows a warp", math.ceil(rows / per_warp)


def classify(model):
    """[(label, rows, k, kind, calls per token, route)] of one decode step."""
    roles = {r for r, *_ in model["tensors"]}
    tied = "output" not in roles
    calls = []
    for role, rows, k, kind, count in model["tensors"]:
        if role in ("ffn_gate", "ffn_up"):
            continue  # from the pairs below
        if role == "token_embd" and not tied:
            continue  # a gather
        if role.startswith("nextn.") or role.startswith("mtp"):
            continue  # the MTP head runs only with --spec mtp
        if role in ("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta"):
            calls.append((role, rows, k, kind, count, "gdn"))  # ggml_gdn_input: mul_mat_vec_q
            continue
        label = "head (tied)" if role == "token_embd" else ("head" if role == "output" else role)
        calls.append((label, rows, k, kind, count, "row" if kind in K_QUANTS else "generic"))
    for gate, up, rows, k, count in model["pairs"]:
        if swiglu_fuses(gate, up, rows, k):
            calls.append((f"gate+up {gate}/{up}", rows, k, gate, count, "swiglu:" + up))
            continue
        for side, kind in (("ffn_gate", gate), ("ffn_up", up)):
            calls.append((side, rows, k, kind, count, "row" if kind in K_QUANTS else "generic"))
    return calls


def report(name, model, args, out=None):
    def p(*a):
        print(*a, file=out or sys.stdout)

    p(f"== {name}: {model['source']}")
    p(f"   model: {args.sms} SMs, {args.bandwidth:g} GB/s, {args.latency_ns:g} ns in flight;"
      f" an SM needs {args.bandwidth / args.sms * args.latency_ns / 1024:.1f} KB in flight to fill its share")
    p("   ESTIMATES FROM A MODEL, NOT MEASUREMENTS")
    total_bytes = 0.0
    row_bytes_token = 0.0
    up_total = [0.0, 0.0]  # wave model, fluid model
    best = {(r, w): [0.0, 0.0] for r in ROWS for w in WARPS}
    lines = []
    for label, rows, k, kind, count, route in classify(model):
        if route.startswith("swiglu:"):
            other = route.split(":")[1]
            size = rows * (row_bytes(kind, k) + row_bytes(other, k))
            total_bytes += size * count
            q6 = "Q6_K" in (kind, other)
            if kind in K_QUANTS or other in K_QUANTS:
                warps = register_warps(SWIGLU_REGISTERS[q6], 2)
                lines.append(f"   {label:24s} {rows:>6d}x{k:<6d} x{count:<3d} fused swiglu_decode_kernel<2 warps>: "
                             f"{warps} resident warps an SM already; T82 not applied (no residency to gain)")
            else:
                lines.append(f"   {label:24s} {rows:>6d}x{k:<6d} x{count:<3d} fused swiglu_decode_kernel<4 warps> ({kind}/{other}); not T82")
            continue
        size = rows * row_bytes(kind, k)
        total_bytes += size * count
        if route == "gdn":
            lines.append(f"   {label:24s} {rows:>6d}x{k:<6d} x{count:<3d} {kind:6s} GDN input projection (mul_mat_vec_q); not T82")
            continue
        if route == "generic":
            text, warps = generic_route(kind, rows)
            lines.append(f"   {label:24s} {rows:>6d}x{k:<6d} x{count:<3d} {kind:6s} {text}: {warps / args.sms:.1f} warps an SM; not T82")
            continue
        r = shape_report(rows, kind, k, args)
        row_bytes_token += size * count
        for bound in (0, 1):
            up_total[bound] += r["upstream_us"][bound] * count
            for key in best:
                best[key][bound] += r["t82"][key][bound] * count
        fastest = min(r["t82"], key=lambda key: (r["t82"][key][0], r["t82"][key][1]))
        t_wave, t_fluid, waves_best = r["t82"][fastest]
        gain_wave = r["upstream_us"][0] / t_wave - 1
        gain_fluid = r["upstream_us"][1] / t_fluid - 1
        if gain_wave < 0.01 and gain_fluid < 0.01:
            verdict = "bus full at 24 warps, no gain expected" if r["kb_in_flight"] >= r["need_kb"] else "no gain expected (< 1 %)"
        else:
            verdict = f"model +{gain_fluid * 100:.0f} % to +{gain_wave * 100:.0f} %"
        lines.append(
            f"   {label:24s} {rows:>6d}x{k:<6d} x{count:<3d} {kind:6s} {size / 2**20:7.1f} MiB  waves {r['waves']:5.2f}"
            f"  warps/SM {r['first_warps']:4.1f} -> last {r['last_warps']:4.1f}  in flight {r['kb_in_flight']:4.1f} KB/SM"
            f"  {r['upstream_us'][0]:7.1f} us -> {t_wave:7.1f} us (rows {fastest[0]}, {fastest[1]} warps, waves {waves_best:4.2f})"
            f"  {verdict}")
    for line in lines:
        p(line)
    base = total_bytes / (args.bandwidth * 1e9) * 1e6
    p(f"   weights read a token: {total_bytes / 2**30:.2f} GiB, {base:.0f} us at the model bandwidth;"
      f" dense_decode (T82-eligible) share {row_bytes_token / max(total_bytes, 1) * 100:.0f} %")
    for key, (t_wave, t_fluid) in best.items():
        lo, hi = up_total[1] - t_fluid, up_total[0] - t_wave
        p(f"   T82 rows {key[0]} warps {key[1]}: dense_decode time {up_total[0]:7.1f} us a token (wave model),"
          f" saves {lo:.0f} to {hi:.0f} us = {lo / base * 100:.1f} % to {hi / base * 100:.1f} % of the token's"
          f" weight time [model: fluid to wave]")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--preset", action="append", choices=sorted(PRESETS), help="built-in tensor list (repeatable)")
    parser.add_argument("--gguf", action="append", type=Path, help="read a GGUF file's tensor list (repeatable)")
    parser.add_argument("--sms", type=int, default=SMS)
    parser.add_argument("--bandwidth", type=float, default=1674.5, help="GB/s (default: the 5090 read probe)")
    parser.add_argument("--latency-ns", type=float, default=700.0, help="load latency under load (assumed)")
    args = parser.parse_args(argv)
    models = [(name, PRESETS[name]) for name in (args.preset or [])]
    models += [(path.name, from_gguf(path)) for path in (args.gguf or [])]
    if not models:
        models = list(PRESETS.items())
    for name, model in models:
        report(name, model, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
