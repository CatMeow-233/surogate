"""Counter-based stochastic BF16 rounding: the random stream of ``optimizer_kernels: triton``.

The fused kernels (``triton_optim``) cannot use ``torch.Generator``: they draw
their rounding noise from Philox4x32-10 (Salmon et al., SC 2011, the generator
of Random123, cuRAND and Triton), keyed by the parameter's seed and counted by
the parameter's update step and the element's flat index. This module is the
same stream written with PyTorch integer operations. It is the oracle the
kernels are tested against bit for bit, and it runs anywhere PyTorch runs.

Stream layout, for parameter seed ``s`` (63 bits), update step ``t`` (64 bits)
and flat element index ``i`` (64 bits):

- key ``(s mod 2**32, s >> 32)``;
- counter ``(q mod 2**32, q >> 32, t mod 2**32, t >> 32)`` with ``q = i >> 2``;
- element ``i`` takes the low 16 bits of output word ``i & 3``.

One Philox call therefore serves four consecutive elements. Draws depend only
on ``(s, t, i)``: not on chunking, block sizes or launch geometry. Philox is a
bijection of the counter for a fixed key, so within one parameter no two
(step, element) pairs share a draw; parameters have distinct seeds
(``RankScaledAdamW`` gives parameter ``j`` the seed ``seed + j * stride`` with
an odd stride modulo 2**63) and hence distinct keys.

Rounding: add the 16 noise bits to the FP32 bit pattern and truncate to BF16.
This rounds away from zero with probability equal to the discarded fraction of
a BF16 unit in the last place, for either sign, exactly like the reference
generator path (``optim._stochastic_round_bfloat16``); only the source of the
16 noise bits differs. Exact BF16 values stay exact, finite values beyond the
BF16 range saturate, and NaN/infinity keep their class.

Integer arithmetic: values are held in int64 tensors and every product is
formed from 16-bit halves, so no intermediate exceeds 2**34 and no signed
overflow occurs.
"""

from __future__ import annotations

import torch
from torch import Tensor

PHILOX_ROUND_A = 0xD2511F53
PHILOX_ROUND_B = 0xCD9E8D57
PHILOX_KEY_A = 0x9E3779B9
PHILOX_KEY_B = 0xBB67AE85
PHILOX_ROUNDS = 10
_MASK32 = 0xFFFFFFFF
_BF16_MAX_BITS = 0x7F7F0000


def split64(value: int) -> tuple[int, int]:
    """Low and high 32-bit words of a nonnegative integer below 2**64."""
    if not 0 <= value < 1 << 64:
        raise ValueError("a Philox key or counter word pair holds an integer in [0, 2**64)")
    return value & _MASK32, value >> 32


def _mulhilo(constant: int, value: Tensor) -> tuple[Tensor, Tensor]:
    """High and low 32-bit words of ``constant * value`` for 32-bit operands in int64 tensors."""
    c_lo, c_hi = constant & 0xFFFF, constant >> 16
    v_lo, v_hi = value & 0xFFFF, value >> 16
    low = v_lo * c_lo
    middle = v_hi * c_lo + v_lo * c_hi
    low = low + ((middle & 0xFFFF) << 16)
    high = v_hi * c_hi + (middle >> 16) + (low >> 32)
    return high & _MASK32, low & _MASK32


def philox4x32(counter: tuple[Tensor, Tensor, Tensor, Tensor], key: tuple[int, int]) -> tuple[Tensor, ...]:
    """Philox4x32-10 on int64 tensors holding 32-bit words (Random123's ``philox4x32``)."""
    c0, c1, c2, c3 = (word & _MASK32 for word in counter)
    k0, k1 = key
    for _ in range(PHILOX_ROUNDS):
        hi0, lo0 = _mulhilo(PHILOX_ROUND_A, c0)
        hi1, lo1 = _mulhilo(PHILOX_ROUND_B, c2)
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0 = (k0 + PHILOX_KEY_A) & _MASK32
        k1 = (k1 + PHILOX_KEY_B) & _MASK32
    return c0, c1, c2, c3


def rounding_noise(seed: int, step: int, start: int, count: int, device: torch.device | str = "cpu") -> Tensor:
    """The 16-bit noise (int64 values in [0, 65536)) of elements ``start .. start + count - 1``."""
    if count < 0 or start < 0:
        raise ValueError("element ranges are nonnegative")
    key = split64(seed)
    step_lo, step_hi = split64(step)
    index = torch.arange(start, start + count, dtype=torch.int64, device=device)
    block = index >> 2
    zeros = torch.zeros_like(block)
    words = philox4x32((block & _MASK32, block >> 32, zeros + step_lo, zeros + step_hi), key)
    lane = index & 3
    selected = torch.where(
        lane == 0, words[0], torch.where(lane == 1, words[1], torch.where(lane == 2, words[2], words[3]))
    )
    return selected & 0xFFFF


def stochastic_round_bfloat16(values: Tensor, seed: int, step: int, start: int = 0) -> Tensor:
    """Round FP32 ``values`` (flat elements ``start ..``) to BF16 with the counter stream."""
    if values.dtype != torch.float32:
        raise TypeError("stochastic BF16 rounding requires FP32 input")
    flat = values.reshape(-1)
    bits = flat.view(torch.int32).to(torch.int64) & _MASK32
    magnitude = bits & 0x7FFFFFFF
    sign = bits & 0x80000000
    finite = magnitude < 0x7F800000
    # Saturate finite values beyond the BF16 range at the largest BF16 magnitude.
    magnitude = torch.where(
        finite & (magnitude > _BF16_MAX_BITS), torch.full_like(magnitude, _BF16_MAX_BITS), magnitude
    )
    noise = rounding_noise(seed, step, start, flat.numel(), flat.device)
    rounded = ((sign | magnitude) + noise) >> 16
    as_int16 = torch.where(rounded >= 0x8000, rounded - 0x10000, rounded).to(torch.int16)
    result = as_int16.view(torch.bfloat16)
    return torch.where(finite, result, flat.to(torch.bfloat16)).view(values.shape)
