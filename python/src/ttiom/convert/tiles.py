# SPDX-License-Identifier: Apache-2.0
"""Tile layout of docs/formats.md § Layout and § Tile byte layout: 32 × 32 tiles, 16 × 16 faces."""

import numpy as np

TILE = 32
FACE = 16


def _as_3d(m: np.ndarray) -> np.ndarray:
    if m.ndim == 2:
        return m[None]
    if m.ndim != 3:
        raise ValueError(f"expected a [B, R, C] or [R, C] array, got shape {m.shape}")
    return m


def to_tiles(m: np.ndarray) -> np.ndarray:
    """[B, R, C] (or [R, C]) → a new [n, 32, 32]: zero-padded to whole tiles, tiles in order (b, tr, tc)."""
    m = _as_3d(np.asarray(m))
    b, r, c = m.shape
    rt, ct = -(-r // TILE), -(-c // TILE)
    if (r, c) != (rt * TILE, ct * TILE):
        padded = np.zeros((b, rt * TILE, ct * TILE), dtype=m.dtype)
        padded[:, :r, :c] = m
        m = padded
    t = m.reshape(b, rt, TILE, ct, TILE).transpose(0, 1, 3, 2, 4)
    # Always a copy: with Ct = 1 and no padding the transpose is already contiguous, a view of m.
    return t.copy().reshape(b * rt * ct, TILE, TILE)


def from_tiles(tiles: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Inverse of to_tiles: [n, 32, 32] → a new [B, R, C] of `shape` ((B, R, C) or (R, C)), padding dropped."""
    if len(shape) == 2:
        shape = (1, *shape)
    b, r, c = shape
    rt, ct = -(-r // TILE), -(-c // TILE)
    if tiles.shape != (b * rt * ct, TILE, TILE):
        raise ValueError(f"{tiles.shape[0]} tiles do not make a matrix of shape {shape}")
    m = tiles.reshape(b, rt, ct, TILE, TILE).transpose(0, 1, 3, 2, 4).reshape(b, rt * TILE, ct * TILE)
    return m[:, :r, :c].copy()  # a copy even where the slice is a contiguous view of tiles


def to_faces(tiles: np.ndarray) -> np.ndarray:
    """[n, 32, 32] → [n, 1024] in TILED_NFACES order: element (i, j) at m = 256f + 16fr + fc."""
    n = tiles.shape[0]
    f = tiles.reshape(n, 2, FACE, 2, FACE).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(f).reshape(n, TILE * TILE)


def from_faces(faces: np.ndarray) -> np.ndarray:
    """Inverse of to_faces: [n, 1024] → [n, 32, 32]."""
    n = faces.shape[0]
    t = faces.reshape(n, 2, 2, FACE, FACE).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(t).reshape(n, TILE, TILE)


# BFP8_b tiles: docs/formats.md § Device Pack, format code 2 (OP-BFP8-SLOT-MATMUL § Layout's page). Per tile the 64
# shared exponents by face row (byte 16f + fr), then element m at byte 64 + m: sign in bit 7, 7-bit magnitude.

BFP8_TILE_BYTES = 1088
BFP8_EXPONENTS = (7, 254)  # a face row with a nonzero magnitude: every value a normal fp32, exact in bf16


def _float32(t: np.ndarray) -> np.ndarray:
    """fp32 values; uint16 is bf16 bits."""
    if t.dtype == np.uint16:
        return (t.astype(np.uint32) << 16).view(np.float32)
    return np.asarray(t, dtype=np.float32)


def to_bfp8(t: np.ndarray, name: str, check: bool = True) -> np.ndarray:
    """[n, 32, 32] fp32 (or bf16 bits as uint16) → uint8 [n, 1088] by tt-metal's host packer rule (rtn.bfp8 on each
    face row's 16 values). ValueError naming `name` for a face row with a nonzero magnitude whose shared exponent is
    outside BFP8_EXPONENTS (`check` False: the packer's bytes for any finite input, as its test fixture needs)."""
    import torch

    from ttiom.convert import rtn

    n = t.shape[0]
    rows = torch.from_numpy(np.ascontiguousarray(to_faces(_float32(t))).reshape(n, 64, FACE))
    e, sm = rtn.bfp8(rows)
    e, sm = e.reshape(n, 64).numpy(), sm.reshape(n, 64, FACE).numpy()
    lo, hi = BFP8_EXPONENTS
    bad = ((sm & 0x7F) != 0).any(-1) & ((e < lo) | (e > hi))
    if check and bad.any():
        tile, row = (int(x) for x in np.argwhere(bad)[0])
        raise ValueError(
            f"{name}: tile {tile} face row {row}: shared exponent {e[tile, row]}, outside {lo}–{hi} "
            f"({int(bad.sum())} face rows in all)"
        )
    return np.concatenate([e, sm.reshape(n, TILE * TILE)], axis=1)


def from_bfp8(pages: np.ndarray) -> np.ndarray:
    """Inverse of to_bfp8's layout: uint8 [n, 1088] → the fp32 values [n, 32, 32]."""
    import torch

    from ttiom.convert import rtn

    pages = np.asarray(pages, np.uint8).reshape(-1, BFP8_TILE_BYTES)
    e, sm = torch.from_numpy(pages[:, :64].copy()), torch.from_numpy(pages[:, 64:].copy())
    return from_faces(rtn.decode_bfp8(e, sm).numpy())
