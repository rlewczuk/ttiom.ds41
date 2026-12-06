# SPDX-License-Identifier: Apache-2.0
# Tile layout of docs/formats.md § Layout and § Tile byte layout.
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom.convert import rtn, tiles

from . import rtn_fixtures


def test_formats_example_element_40_50_is_tile_161_face_index_386():
    m = np.zeros((2304, 5120), dtype=np.float32)
    m[40, 50] = 1.0
    faces = tiles.to_faces(tiles.to_tiles(m))
    assert faces.shape == (72 * 160, 1024)
    assert list(zip(*np.nonzero(faces), strict=True)) == [(161, 386)]


def test_a_1_by_64_matrix_pads_to_32_by_64():
    m = np.arange(1, 65, dtype=np.float32).reshape(1, 64)
    t = tiles.to_tiles(m)
    assert t.shape == (2, 32, 32)
    padded = np.concatenate([t[0], t[1]], axis=1)
    assert padded.shape == (32, 64)
    assert np.array_equal(padded[0], m[0])
    assert not padded[1:].any()


def test_a_1_by_3_matrix_is_one_tile():
    t = tiles.to_tiles(np.array([[1, 2, 3]], dtype=np.uint16))
    assert t.shape == (1, 32, 32)
    assert t.dtype == np.uint16
    assert list(t[0, 0, :4]) == [1, 2, 3, 0]
    assert t.sum() == 6


def test_tiles_are_in_logical_order_over_b_tile_rows_tile_columns():
    b, r, c = 8, 40, 50
    rt, ct = 2, 2
    values = np.arange(1, b * r * c + 1, dtype=np.uint32).reshape(b, r, c)
    t = tiles.to_tiles(values)
    assert t.shape == (b * rt * ct, 32, 32)
    assert t.flags.c_contiguous
    for bi, ri, ci in [(0, 0, 0), (3, 39, 49), (7, 33, 1), (5, 2, 45), (1, 31, 31), (6, 32, 32)]:
        index = bi * rt * ct + (ri // 32) * ct + ci // 32
        assert t[index, ri % 32, ci % 32] == values[bi, ri, ci]
    assert t.astype(np.int64).sum() == values.astype(np.int64).sum()


def test_to_faces_puts_element_i_j_at_256f_plus_16fr_plus_fc():
    i, j = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    tile = (i * 32 + j).astype(np.int32)[None]
    faces = tiles.to_faces(tile)
    assert faces.shape == (1, 1024)
    m = 256 * (2 * (i // 16) + j // 16) + 16 * (i % 16) + j % 16
    assert np.array_equal(faces[0, m], tile[0])


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("shape", [(1, 3), (64, 96), (3, 40, 50), (2, 32, 32)])
def test_tiles_and_faces_round_trip(dtype, shape):
    rng = np.random.default_rng(1)
    m = rng.integers(1, 1000, size=shape).astype(dtype)
    t = tiles.to_tiles(m)
    back = tiles.from_tiles(t, shape)
    expected = m if m.ndim == 3 else m[None]
    assert back.dtype == dtype
    assert back.shape == expected.shape
    assert np.array_equal(back, expected)
    assert np.array_equal(tiles.from_faces(tiles.to_faces(t)), t)


@pytest.mark.parametrize("shape", [(256, 32, 32), (4, 64, 32), (64, 32), (2, 64, 64)])
def test_to_tiles_and_from_tiles_return_a_new_array(shape):
    m = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    m.flags.writeable = False  # like a read-only mapped source tensor
    t = tiles.to_tiles(m)
    assert not np.shares_memory(t, m)
    assert t.flags.c_contiguous and t.flags.writeable
    t.flags.writeable = False
    back = tiles.from_tiles(t, shape)
    assert not np.shares_memory(back, t)
    assert back.flags.c_contiguous and back.flags.writeable


# BFP8_b tiles (docs/formats.md § Device Pack, format code 2; OP-BFP8-SLOT-MATMUL § Layout)

RTN_DATA = Path(__file__).resolve().parents[3] / "test" / "data" / "rtn"


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
def test_bfp8_tiles_are_tt_metals_host_packer_bytes(dtype):
    """bfp8_host_*.bin: tt-metal's pack_as_bfp8_tiles (test/convert/rtn_fixtures.cpp) of the 8 stacked tiles."""
    x = rtn_fixtures.read(RTN_DATA, f"inputs_{dtype}.bin").numpy()
    pages = tiles.to_bfp8(tiles.to_tiles(x), "w", check=False)  # its edge rows include exponents 1–6
    assert pages.dtype == np.uint8 and pages.shape == (8, tiles.BFP8_TILE_BYTES)
    want = np.frombuffer((RTN_DATA / f"bfp8_host_{dtype}.bin").read_bytes(), np.uint8).reshape(8, 1088)
    bad = np.argwhere(pages != want)
    assert len(bad) == 0, f"{len(bad)} bytes differ, first at (tile, byte) {tuple(bad[0])}"
    assert not (pages[:, 64:] == 0x80).any()


def test_bfp8_decode_of_encode_is_rtns_fake_quantization():
    rng = np.random.default_rng(3)
    m = (rng.standard_normal((64, 96)) * np.exp2(rng.integers(-20, 20, (64, 1)))).astype(np.float32)
    t = tiles.to_tiles(m)
    got = tiles.from_bfp8(tiles.to_bfp8(t, "w"))
    assert got.dtype == np.float32 and got.shape == t.shape
    # rtn blocks along the last dim: the face rows are the tiles' rows in 16-value halves
    want = rtn.fake(torch.from_numpy(t), "bfp8").numpy()
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_bfp8_takes_bf16_bits():
    rng = np.random.default_rng(4)
    f = rng.standard_normal((1, 32, 32)).astype(np.float32)
    bits = (f.view(np.uint32) >> 16).astype(np.uint16)
    as_float = (bits.astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(tiles.to_bfp8(bits, "w"), tiles.to_bfp8(as_float, "w"))


@pytest.mark.parametrize("value", [2.0**-121, 2.0**-127, 2.0**-140])
def test_bfp8_stops_naming_the_tensor_on_an_exponent_below_7(value):
    t = np.zeros((2, 32, 32), np.float32)
    t[1, 20, 3] = value  # biased exponent 6 and below (a subnormal leader has none: its row encodes as zeros)
    if value < 2.0**-126:
        assert not tiles.to_bfp8(t, "w")[1, 64:].any()
        return
    with pytest.raises(ValueError, match=r"layers\.0\.x\.weight: tile 1 face row 36: shared exponent 6, outside 7–254"):
        tiles.to_bfp8(t, "layers.0.x.weight")


def test_bfp8_accepts_the_range_ends():
    t = np.zeros((1, 32, 32), np.float32)
    t[0, 0, 0], t[0, 1, 0] = 2.0**-120, 2.0**127  # exponents 7 and 254
    e = tiles.to_bfp8(t, "w")[0, :64]
    assert (e[0], e[1]) == (7, 254)
