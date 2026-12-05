# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack packer (coded.py) at its pure seams: the pages of one matrix, the plan, and one tensor written to a
file. Expected bytes come from docs/formats.md § Coded Pack (its example 2, the nibble table, the region formulas)
and from the tests' own decoder (coded_decode.py), never from the packer."""

import numpy as np
import pytest

from ttiom.convert import coded, quant

from . import coded_decode

D = 16_777_216
PAGE = 1088
CONV = "ttiom-convert 0.0.0+g0000000"


def _matrix(n: int, k: int, seed: int = 0, lo: int = 110, hi: int = 135) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (n, k // 2), dtype=np.uint8), rng.integers(lo, hi + 1, (n, k // 32), dtype=np.uint8)


def test_example_2_element_40_50_lands_at_its_bytes():
    # § Page layout, Example: element (40, 50) of a gate matrix (Ct = 160) is the low nibble of matrix byte 87,809,
    # the mapped low nibble of .weight[40, 25]; its exponent is byte 87,592, .scale[40, 1] + 1.
    codes, scales = _matrix(64, 5120)
    flat = coded.pages(codes, scales).reshape(-1)
    nib = {5: 6, 6: 5, 13: 14, 14: 13, 8: 0}
    low = int(codes[40, 25]) & 15
    assert int(flat[87_809]) & 15 == nib.get(low, low)
    assert int(flat[87_592]) == int(scales[40, 1]) + 1


def test_every_nibble_maps_as_the_table_says():
    # § Page layout, Codes: 5 <-> 6, 13 <-> 14, 8 -> 0, every other nibble unchanged; both nibbles of a byte.
    table = {5: 6, 6: 5, 13: 14, 14: 13, 8: 0}
    for c in range(16):
        codes = np.full((32, 32), c | (c << 4), np.uint8)
        out = coded.pages(codes, np.full((32, 2), 120, np.uint8))
        want = table.get(c, c)
        assert set(np.unique(out[:, :512])) | set(np.unique(out[:, 576:])) == {want | (want << 4)}, c


@pytest.mark.parametrize(("byte", "ok"), [(2, False), (3, True), (252, True), (253, False)])
def test_scale_bytes_outside_3_252_fail_naming_the_tensor_and_range(byte, ok):
    codes, scales = _matrix(32, 128)
    scales[5, 1] = byte
    if ok:
        assert coded.pages(codes, scales, "layers.0.ffn.experts.0.w1.weight").shape == (2, PAGE)
        return
    lo, hi = min(byte, int(scales.min())), max(byte, int(scales.max()))
    with pytest.raises(ValueError, match=rf"layers\.0\.ffn\.experts\.0\.w1\.weight: scale bytes {lo}\.\.{hi}"):
        coded.pages(codes, scales, "layers.0.ffn.experts.0.w1.weight")


def test_a_bfp4_b_tile_unpacks_to_hand_computed_values():
    # 64 face-row exponents, then 512 bytes of nibbles, low nibble first, in face order (§ Page layout's bfp4_b
    # facts): sign bit 3, magnitude q in bits 0-2, value (-1)^s · q · 2^(e - 129).
    t = np.zeros((1, 576), np.uint8)
    t[0, :64] = 127
    t[0, 0] = 130  # face 0 row 0
    t[0, 16] = 120  # face 1 row 0
    t[0, 64 + 0] = 0x9 | 0x3 << 4  # elements (0, 0) = -1 · 2^1, (0, 1) = 3 · 2^1
    t[0, 64 + 1] = 0x8  # element (0, 2): sign and q = 0, -0
    t[0, 64 + 8] = 0x4  # element m = 16, face 0 row 1, at (1, 0) = 4 · 2^-2
    t[0, 64 + 128] = 0x7  # element m = 256, face 1 row 0, at (0, 16) = 7 · 2^-9
    want = np.zeros((1, 32, 32), np.float32)
    want[0, 0, :3] = [-2.0, 6.0, -0.0]
    want[0, 1, 0] = 1.0
    want[0, 0, 16] = 7 / 512
    assert np.array_equal(coded_decode.unpack_bfp4_b(t).view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize(("n", "k"), [(64, 128), (96, 256), (32, 64)])
def test_the_pages_decode_to_the_checkpoint_bytes_and_values(n, k):
    codes, scales = _matrix(n, k, seed=n + k, lo=3, hi=252)
    out = coded.pages(codes, scales)
    assert out.shape == (n * k // 2048, PAGE)
    weight, scale = coded_decode.to_checkpoint(out, n, k)
    minus_zero = {8: 0}
    plus0 = np.vectorize(lambda b: minus_zero.get(b & 15, b & 15) | (minus_zero.get(b >> 4, b >> 4) << 4))
    assert np.array_equal(weight, plus0(codes).astype(np.uint8))
    assert np.array_equal(scale, scales)
    ref = coded_decode.plus_zero(quant.dequant_fp4(codes, scales))
    assert np.array_equal(coded_decode.to_values(out, n, k).view(np.uint32), ref.view(np.uint32))
    assert np.array_equal(coded_decode.device_path(out, n, k).view(np.uint32), ref.view(np.uint32))


# The plan, from header-only checkpoints: an object with Checkpoint's fields and no files.
