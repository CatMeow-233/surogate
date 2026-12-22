"""The counter-based stochastic-rounding stream of ``optimizer_kernels: triton`` (PyTorch oracle).

The statistics proved here hold for the Triton kernels because
``test_fused_optimizer.py`` checks that they reproduce this oracle bit for bit.
Binomial checks use five standard deviations, so a correct stream fails one of
them with probability below 1e-6.
"""

from __future__ import annotations

import math

import pytest
import torch
from surogate.experimental.train import counter_rounding as cr
from surogate.experimental.train.optim import _stochastic_round_bfloat16

BF16_MAX = torch.finfo(torch.bfloat16).max


def _philox(counter, key):
    words = cr.philox4x32(tuple(torch.tensor([word], dtype=torch.int64) for word in counter), key)
    return tuple(int(word) for word in words)


def test_philox_matches_the_random123_known_answers():
    # Random123 kat_vectors, philox4x32 with 10 rounds.
    assert _philox((0, 0, 0, 0), (0, 0)) == (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)
    ones = 0xFFFFFFFF
    assert _philox((ones,) * 4, (ones, ones)) == (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD)
    assert _philox((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0)) == (
        0xD16CFE09,
        0x94FDCCEB,
        0x5001E420,
        0x24126EA1,
    )


def test_noise_layout_four_elements_per_philox_call_and_64_bit_words():
    seed, step = (7 << 40) + 3, (5 << 33) + 9
    key = cr.split64(seed)
    start = (3 << 34) + 8  # block index above 2**32
    noise = cr.rounding_noise(seed, step, start, 8).tolist()
    for offset, value in enumerate(noise):
        index = start + offset
        block = index >> 2
        words = _philox((block & 0xFFFFFFFF, block >> 32, step & 0xFFFFFFFF, step >> 32), key)
        assert value == words[index & 3] & 0xFFFF


def test_draws_do_not_depend_on_how_the_elements_are_split():
    whole = cr.rounding_noise(11, 4, 0, 4099)
    pieces = torch.cat(
        [cr.rounding_noise(11, 4, start, end - start) for start, end in ((0, 5), (5, 1031), (1031, 4099))]
    )
    assert torch.equal(whole, pieces)
    values = torch.randn(4099, generator=torch.Generator().manual_seed(0))
    rounded = cr.stochastic_round_bfloat16(values, 11, 4)
    chunked = torch.cat([cr.stochastic_round_bfloat16(values[a:b], 11, 4, a) for a, b in ((0, 1000), (1000, 4099))])
    assert torch.equal(rounded.view(torch.int16), chunked.view(torch.int16))


def test_noise_is_uniform_over_16_bits():
    noise = cr.rounding_noise(123, 1, 0, 1 << 18)
    for bins in (noise >> 8, noise & 0xFF):
        counts = torch.bincount(bins, minlength=256).double()
        expected = noise.numel() / 256
        chi2 = ((counts - expected) ** 2 / expected).sum().item()
        # 255 degrees of freedom: mean 255, sd 22.6; 5 sd.
        assert chi2 < 255 + 5 * math.sqrt(2 * 255)


def test_exact_values_signed_zeros_nonfinite_and_saturation():
    exact = torch.tensor([0.0, -0.0, 1.0, -2.5, 3.140625, BF16_MAX, -BF16_MAX, 2.0**-133], dtype=torch.float32)
    for step in range(1, 5):
        rounded = cr.stochastic_round_bfloat16(exact, 5, step)
        assert torch.equal(rounded.view(torch.int16), exact.to(torch.bfloat16).view(torch.int16))
    special = torch.tensor([math.inf, -math.inf, math.nan, 3.0e38, -3.39e38, 3.4e38], dtype=torch.float32)
    rounded = cr.stochastic_round_bfloat16(special.repeat(256), 9, 1).view(256, -1)
    assert torch.isposinf(rounded[:, 0]).all() and torch.isneginf(rounded[:, 1]).all() and rounded[:, 2].isnan().all()
    # Finite FP32 values beyond the BF16 range saturate at the BF16 maximum, never at infinity.
    assert (rounded[:, 3:].float().abs() <= BF16_MAX).all()
    assert (rounded[:, 4].float() == -BF16_MAX).all() and (rounded[:, 5].float() == BF16_MAX).all()


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("fraction", [1 / 65536, 0.1, 0.25, 0.5, 0.9])
def test_probability_of_rounding_away_equals_the_discarded_fraction(sign, fraction):
    n = 1 << 17
    low = torch.tensor(1.6875, dtype=torch.bfloat16).float()
    ulp = 2.0**-7  # BF16 spacing in [1, 2)
    discarded = round(fraction * 65536)
    target = (low.view(torch.int32) + discarded).view(torch.float32).item()
    values = torch.full((n,), sign * target, dtype=torch.float32)
    rounded = cr.stochastic_round_bfloat16(values, 77, 3).float()
    away = (rounded.abs() > low).double()
    assert set(rounded.abs().unique().tolist()) <= {low.item(), low.item() + ulp}
    p = discarded / 65536
    sd = math.sqrt(p * (1 - p) / n)
    assert abs(away.mean().item() - p) < 5 * sd + 1 / n
    # Unbiased: the mean of the rounded values is the FP32 value.
    mean_error = (rounded.double().mean().item() - sign * target) / ulp
    assert abs(mean_error) < 5 * sd + 1 / n


def test_rounding_is_independent_across_elements_steps_and_parameters():
    n = 1 << 17
    values = torch.full((n,), 1.5 + 2.0**-8, dtype=torch.float32)  # exactly half a BF16 ulp above 1.5
    seed_a, seed_b = 42, (42 + 0x9E3779B97F4A7C15) % (1 << 63)  # RankScaledAdamW's seeds of parameters 0 and 1

    def away(seed, step):
        return (cr.stochastic_round_bfloat16(values, seed, step).float() > 1.5).double() * 2 - 1

    base = away(seed_a, 7)
    pairs = {
        "next step": away(seed_a, 8),
        "next parameter": away(seed_b, 7),
        "step 2**32 later": away(seed_a, 7 + (1 << 32)),
    }
    bound = 5 / math.sqrt(n)
    assert abs(base.mean().item()) < bound
    for name, other in pairs.items():
        assert abs((base * other).mean().item()) < bound, name
    for lag in (1, 2, 3, 4, 5):  # lanes of one Philox call, and the next call
        assert abs((base[:-lag] * base[lag:]).mean().item()) < bound * 1.01, lag


def test_rounding_matches_the_reference_rounding_rule(monkeypatch):
    """Same rule as the generator path: only the 16 noise bits come from a different source."""
    values = torch.randn(4096, generator=torch.Generator().manual_seed(3)) * 3
    noise = cr.rounding_noise(5, 2, 0, values.numel())

    def replay(low, high, size, **kwargs):
        assert (low, high) == (0, 1 << 16)
        return noise.to(torch.int32).view(size)

    monkeypatch.setattr(torch, "randint", replay)
    reference = _stochastic_round_bfloat16(values, torch.Generator())
    counter = cr.stochastic_round_bfloat16(values, 5, 2)
    assert torch.equal(reference.view(torch.int16), counter.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_triton_is_installed_where_cuda_is():
    """On a GPU host the fused-kernel tests must run, not skip: CUDA torch without triton fails here."""
    from surogate.experimental.train import triton_optim

    assert triton_optim.available(), "CUDA is available but triton is not installed (FORK_TORCH_INDEX=pypi)"


def test_reference_update_skips_the_zero_decay_multiply_bitwise():
    """The reference BF16 update without ``mul_(1 - lr * 0)``: the same bits as with it, one operation fewer."""
    from surogate.experimental.train.optim import _apply_bfloat16_chunk
    from torch.utils._python_dispatch import TorchDispatchMode

    special = torch.tensor([0.0, -0.0, math.inf, -math.inf, math.nan, 3.0e38, -3.39e38, 2.0**-140])
    start = torch.cat([torch.randn(4093, generator=torch.Generator().manual_seed(2)), special]).to(torch.bfloat16)
    direction = torch.randn(start.numel(), generator=torch.Generator().manual_seed(3))
    direction[-3:] = torch.tensor([math.nan, 0.0, -0.0])
    group = {"lr": 1e-2, "weight_decay": 0.0}

    class _Muls(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            _Muls.count += str(func.overloadpacket) == "aten.mul_"
            return func(*args, **(kwargs or {}))

    skipped = start.clone()
    with _Muls():
        _apply_bfloat16_chunk(skipped, direction, group, torch.Generator().manual_seed(7))
    assert _Muls.count == 0
    previous = start.to(torch.float32).mul_(1 - group["lr"] * group["weight_decay"])
    previous.add_(direction, alpha=-group["lr"])
    expected = _stochastic_round_bfloat16(previous, torch.Generator().manual_seed(7))
    assert torch.equal(skipped.view(torch.int16), expected.view(torch.int16))
