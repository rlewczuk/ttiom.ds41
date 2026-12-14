# SPDX-License-Identifier: Apache-2.0
"""Tests for portable GGUF encoders (dense BF16/F32, FP8 folding, stacked block_mxfp4, Engram rows)."""

import numpy as np
import pytest

from ttiom.convert import pack, quant


def _independent_decode_mxfp4(raw: bytes, n: int, k: int) -> np.ndarray:
    """Independent reference decoder for ggml block_mxfp4 (17 B per 32 elements along K)."""
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
    nb = k // 32
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n, nb, 17)
    scales = quant.e8m0_to_f32(blocks[..., 0])
    packed = blocks[..., 1:]  # (n, nb, 16)
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    elems = np.concatenate([lo, hi], axis=-1)  # (n, nb, 32): elem[j] in low, elem[16+j] in high
    vals = e2m1[elems] * scales[..., None]
    return vals.reshape(n, k)


def test_pack_mxfp4_slice_matches_dequant_fp4_and_canonicalizes_neg_zero():
    rng = np.random.default_rng(42)
    n, k = 16, 64
    w = rng.integers(0, 256, size=(n, k // 2), dtype=np.uint8)
    # Inject explicit -0 nibbles (0x8) in both low and high positions
    w[0, 0] = 0x88
    w[0, 1] = 0x18
    w[0, 2] = 0x82
    scales = rng.integers(120, 132, size=(n, k // 32), dtype=np.uint8)

    raw = pack.pack_mxfp4_slice(w, scales, name="blk.0.ffn_gate_exps.weight")
    assert len(raw) == n * (k // 32) * 17

    # No -0 (0x8) nibble may remain in any packed byte
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n, k // 32, 17)
    packed = blocks[..., 1:]
    assert not ((packed & 0x0F) == 0x8).any()
    assert not (((packed >> 4) & 0x0F) == 0x8).any()

    # Independent block_mxfp4 decode must be bit-exact with quant.dequant_fp4
    got = _independent_decode_mxfp4(raw, n, k)
    want = quant.dequant_fp4(w, scales)
    assert np.array_equal(got, want)


def test_pack_mxfp4_slice_rejects_e8m0_nan():
    w = np.zeros((4, 16), dtype=np.uint8)
    scales = np.full((4, 1), 127, dtype=np.uint8)
    scales[2, 0] = 0xFF
    with pytest.raises(ValueError, match="0xFF"):
        pack.pack_mxfp4_slice(w, scales, name="blk.0.ffn_up_exps.weight")


def test_fold_fp8_to_bf16_exact_and_canonicalizes_neg_zero():
    # Exact FP8 values with E8M0 scale 2^0 = 1.0 (byte 127)
    w = np.array([[0x00, 0x80, 0x38, 0xB8]], dtype=np.uint8)  # +0, -0, +1.0, -1.0
    s = np.array([[127]], dtype=np.uint8)
    out = pack.fold_fp8_to_bf16(w, s, name="test.weight")
    u16 = np.frombuffer(out, dtype="<u2")
    # +0 -> 0x0000, -0 -> 0x0000 (canonicalized), +1.0 -> 0x3F80, -1.0 -> 0xBF80
    assert list(u16) == [0x0000, 0x0000, 0x3F80, 0xBF80]


def test_fold_fp8_to_bf16_rejects_non_finite():
    w = np.array([[0x7F]], dtype=np.uint8)  # FP8 NaN
    s = np.array([[127]], dtype=np.uint8)
    with pytest.raises(ValueError, match="non-finite"):
        pack.fold_fp8_to_bf16(w, s, name="bad.weight")


def test_fold_fp8_to_bf16_rejects_inexact_bf16():
    # Subnormal E4M3 0x01 = 2^-9 with scale e=0 (2^-127) -> 2^-136 (fp32 subnormal with lower 16 bits non-zero)
    w = np.array([[0x01]], dtype=np.uint8)
    s = np.array([[0]], dtype=np.uint8)
    with pytest.raises(ValueError, match="exact BF16"):
        pack.fold_fp8_to_bf16(w, s, name="subnormal.weight")


def test_dense_bf16_widen_to_f32_and_canonicalize():
    # +0, -0, +1.0 (0x3F80), -2.0 (0xC000)
    raw_bf16 = np.array([0x0000, 0x8000, 0x3F80, 0xC000], dtype="<u2").tobytes()
    out_bf16 = pack.canonicalize_bf16(raw_bf16, name="w")
    assert list(np.frombuffer(out_bf16, dtype="<u2")) == [0x0000, 0x0000, 0x3F80, 0xC000]

    out_f32 = pack.bf16_to_f32(raw_bf16, name="norm")
    assert list(np.frombuffer(out_f32, dtype="<f4")) == [0.0, 0.0, 1.0, -2.0]
    assert np.frombuffer(out_f32, dtype="<u4")[1] == 0x00000000

    # Non-finite BF16 (Inf = 0x7F80) must raise
    with pytest.raises(ValueError, match="non-finite"):
        pack.canonicalize_bf16(np.array([0x7F80], dtype="<u2").tobytes(), name="inf_w")


def test_canonicalize_f32_rejects_nan_and_fixes_neg_zero():
    raw = np.array([0.0, -0.0, 1.5], dtype="<f4").tobytes()
    out = pack.canonicalize_f32(raw, name="bias")
    bits = np.frombuffer(out, dtype="<u4")
    assert bits[1] == 0x00000000
    assert np.frombuffer(out, dtype="<f4")[2] == 1.5

    with pytest.raises(ValueError, match="non-finite"):
        pack.canonicalize_f32(np.array([np.nan], dtype="<f4").tobytes(), name="nan_bias")
