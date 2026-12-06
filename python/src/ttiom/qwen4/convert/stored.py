# SPDX-License-Identifier: Apache-2.0
"""Qwen's stored transforms (QWEN-PACKS spec § Stored transforms), pure functions of checkpoint tensors in HF's layout
([N, K] rows are outputs) and their inverses, which unpack uses. Every transform moves values; none rounds."""

import dataclasses
from collections.abc import Callable

import numpy as np


def rope_permutation(d: int, r: int) -> np.ndarray:
    """perm [d]: new[j] = old[perm[j]]. HF rotates the first r of a head's d dims in rotate-half pairs (i, i + r/2);
    the device rotates the last r in adjacent pairs: new[j] = old[r + j] for j < d − r, new[d − r + 2i] = old[i],
    new[d − r + 2i + 1] = old[i + r/2] for i < r/2."""
    if r % 2 or not 0 < r <= d:
        raise ValueError(f"rope_permutation: r {r} for d {d}: need an even r in 2…d")
    half = r // 2
    rot = np.empty(r, np.int64)
    rot[0::2], rot[1::2] = np.arange(half), np.arange(half) + half
    return np.concatenate([np.arange(r, d), rot])


def permute_heads(w: np.ndarray, d: int, r: int, block: int | None = None) -> np.ndarray:
    """w [n·d (or n·block), ...] with the rope permutation on the rows of each head of width d; `block`: each head's
    rows start a block of that many rows (q_proj's [q d ‖ gate d]) whose rows after d are kept."""
    block = d if block is None else block
    if w.shape[0] % block:
        raise ValueError(f"permute_heads: {w.shape[0]} rows are no whole number of {block}-row heads")
    out = np.array(w, copy=True)
    perm = rope_permutation(d, r)
    for h in range(w.shape[0] // block):
        rows = slice(h * block, h * block + d)
        out[rows] = w[rows][perm]
    return out


def unpermute_heads(w: np.ndarray, d: int, r: int, block: int | None = None) -> np.ndarray:
    """Inverse of permute_heads."""
    block = d if block is None else block
    out = np.array(w, copy=True)
    inv = np.argsort(rope_permutation(d, r))
    for h in range(w.shape[0] // block):
        rows = slice(h * block, h * block + d)
        out[rows] = w[rows][inv]
    return out


INJECT_PITCH = 32  # hc_post reads stream s's inject at element column 32s of the tiles after the down's


def down_inject(down: np.ndarray, inject: np.ndarray) -> np.ndarray:
    """input_mix_weight_down [L, K] and block_inject_weight [S, K] → [L + 32·S, K]: rows 0…L−1 the down, row L + 32s
    inject row s, other rows +0 (stored kn: columns)."""
    low, k = down.shape
    s = inject.shape[0]
    if inject.shape[1] != k or low % INJECT_PITCH:
        raise ValueError(f"down_inject: down {list(down.shape)}, inject {list(inject.shape)}")
    out = np.zeros((low + INJECT_PITCH * s, k), np.float32)
    out[:low] = down
    out[low::INJECT_PITCH] = inject
    return out


def split_down_inject(w: np.ndarray, streams: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of down_inject: (down, inject)."""
    low = w.shape[0] - INJECT_PITCH * streams
    return w[:low].copy(), w[low::INJECT_PITCH].copy()


def conv_taps(w: np.ndarray) -> np.ndarray:
    """A depthwise conv [C, 1, T] → [T, C], one row per tap."""
    if w.ndim != 3 or w.shape[1] != 1:
        raise ValueError(f"conv_taps: shape {list(w.shape)}, expected [C, 1, T]")
    return np.ascontiguousarray(w[:, 0, :].T)


def conv_weight(w: np.ndarray) -> np.ndarray:
    """Inverse of conv_taps."""
    return np.ascontiguousarray(w.T)[:, None, :]


def rotary(text: dict) -> int:
    """r, the rotated dims of a head: head_dim · partial_rotary_factor (rope_parameters' or the top level's) of a
    config.json text_config."""
    factor = text.get("rope_parameters", {}).get("partial_rotary_factor", text.get("partial_rotary_factor"))
    return int(text["head_dim"] * factor)


@dataclasses.dataclass(frozen=True)
class Transform:
    """forward(text_config, *source values) -> the stored HF-layout values; inverse(text_config, stored) -> the
    sources' values, in the Pack tensor's tensor.source order."""

    forward: Callable[..., np.ndarray]
    inverse: Callable[[dict, np.ndarray], tuple[np.ndarray, ...]]


def _rope(width: str, q_block: bool) -> Transform:
    def args(t: dict) -> tuple[int, int, int | None]:
        return t[width], rotary(t), 2 * t[width] if q_block else None

    def forward(t: dict, w: np.ndarray) -> np.ndarray:
        d, r, block = args(t)
        return permute_heads(w, d, r, block=block)

    def inverse(t: dict, w: np.ndarray) -> tuple[np.ndarray]:
        d, r, block = args(t)
        return (unpermute_heads(w, d, r, block=block),)

    return Transform(forward, inverse)


# The stored transforms by name (the rules' table names each tensor's): rope_q on q_proj (the q half of each head's
# [q ‖ gate]), rope on k_proj and the q/k norms, rope_index on the indexer's (indexer_head_dim), conv on conv1d,
# inject on a hyper-connection's down and inject. rules.stored applies forward, unpack the inverse.
TRANSFORMS = {
    "rope_q": _rope("head_dim", True),
    "rope": _rope("head_dim", False),
    "rope_index": _rope("indexer_head_dim", False),
    "conv": Transform(lambda t, w: conv_taps(w), lambda t, w: (conv_weight(w),)),
    "inject": Transform(
        lambda t, down, inject: down_inject(down, inject), lambda t, w: split_down_inject(w, t["hc_count"])
    ),
}
