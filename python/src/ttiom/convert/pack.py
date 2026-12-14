# SPDX-License-Identifier: Apache-2.0
"""Encoders for portable MXFP4 GGUF v3 tensors: dense BF16/F32, FP8 folding, stacked block_mxfp4, and Engram rows."""

import os
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType

from ttiom.convert import gguf as tg
from ttiom.convert import quant
from ttiom.convert.sources import Checkpoint
from ttiom.deepseek.convert.rules import TensorSpec

QT = GGMLQuantizationType
_CHUNK_BYTES = 16 << 20  # 16 MiB streaming chunks
_ENGRAM_CHUNK_ROWS = 65536


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    view = memoryview(data).cast("B")
    written = 0
    while written < len(view):
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError(f"pwrite wrote {n} bytes at offset {offset + written}")
        written += n


def _fadvise_dontneed(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise") and length > 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def canonicalize_bf16(raw: bytes | np.ndarray, name: str = "") -> bytes:
    """Validate finite BF16 values and canonicalize -0 (0x8000) to +0 (0x0000)."""
    u16 = np.frombuffer(raw, dtype="<u2").copy()
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values (NaN/Inf)")
    u16[u16 == 0x8000] = 0
    return u16.tobytes()


def bf16_to_f32(raw: bytes | np.ndarray, name: str = "") -> bytes:
    """Validate finite BF16 values, canonicalize -0 -> +0, and widen losslessly to F32."""
    u16 = np.frombuffer(raw, dtype="<u2").copy()
    if ((u16 & 0x7F80) == 0x7F80).any():
        raise ValueError(f"{name}: contains non-finite BF16 values (NaN/Inf)")
    u16[u16 == 0x8000] = 0
    u32 = u16.astype("<u4") << 16
    return u32.tobytes()


def canonicalize_f32(raw: bytes | np.ndarray, name: str = "") -> bytes:
    """Validate finite F32 values and canonicalize -0.0 (0x80000000) to +0.0."""
    u32 = np.frombuffer(raw, dtype="<u4").copy()
    if ((u32 & 0x7F800000) == 0x7F800000).any():
        raise ValueError(f"{name}: contains non-finite F32 values (NaN/Inf)")
    u32[u32 == 0x80000000] = 0
    return u32.tobytes()


def fold_fp8_to_bf16(w: np.ndarray, scale: np.ndarray, name: str = "") -> bytes:
    """Fold F8_E4M3 weights with 32x32 F8_E8M0 scales into exact BF16, rejecting non-finite or inexact values."""
    f32 = quant.dequant_fp8(w, scale, block=(32, 32))
    if not np.isfinite(f32).all():
        raise ValueError(f"{name}: FP8 dequant produced non-finite values")
    bits = f32.astype("<f4", copy=False).view("<u4")
    if (bits & 0xFFFF).any():
        raise ValueError(f"{name}: FP8 dequant is not an exact BF16 value (lower 16 mantissa bits non-zero)")
    u16 = (bits >> 16).astype("<u2")
    u16[u16 == 0x8000] = 0
    return u16.tobytes()


def pack_mxfp4_slice(weight_bytes: np.ndarray, scale_bytes: np.ndarray, name: str = "") -> bytes:
    """Pack one expert matrix [N, K/2] E2M1 + [N, K/32] E8M0 into ggml block_mxfp4 bytes.

    Checkpoint packs (2j, 2j+1) in each byte; ggml block_mxfp4 packs byte 0 = scale,
    byte 1 + j = elem[j] | (elem[16 + j] << 4) for j = 0..15.
    Canonicalizes -0 (0x8) -> +0 (0x0) and rejects E8M0 0xFF (NaN).
    """
    w = weight_bytes.view(np.uint8)
    s = scale_bytes.view(np.uint8)
    if (s == 0xFF).any():
        raise ValueError(f"{name}: E8M0 scale contains 0xFF (NaN)")
    n, half_k = w.shape
    nb = half_k // 16
    if half_k % 16 != 0 or s.shape != (n, nb):
        raise ValueError(f"{name}: incompatible MXFP4 shapes weight={w.shape}, scale={s.shape}")

    w_blocks = w.reshape(n, nb, 16)
    elems = np.empty((n, nb, 32), dtype=np.uint8)
    elems[..., 0::2] = w_blocks & 0x0F
    elems[..., 1::2] = (w_blocks >> 4) & 0x0F
    elems[elems == 0x8] = 0

    out = np.empty((n, nb, 17), dtype=np.uint8)
    out[..., 0] = s
    out[..., 1:] = elems[..., :16] | (elems[..., 16:] << 4)
    return out.tobytes()


def write_dense_tensor(checkpoint: Checkpoint, spec: TensorSpec, fd: int, offset: int) -> bytes:
    """Stream-convert a dense tensor into `fd` at `offset` and return its pieced XXH3-128 digest."""
    w_name = spec.sources[0]
    w_info = checkpoint.tensors[w_name]
    hasher = tg.Hasher()
    pos = offset

    if w_info.dtype == "F8_E4M3":
        s_name = spec.sources[1]
        n_rows, n_cols = w_info.shape
        scales_all = checkpoint.read(s_name)  # [ceil(N/32), ceil(K/32)] uint8
        # Chunk in multiples of 32 rows so 32x32 scale blocks align cleanly
        rows_per_chunk = max(32, (_CHUNK_BYTES // max(1, n_cols * 2)) // 32 * 32)
        for start in range(0, n_rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, n_rows)
            w_chunk = checkpoint.read(w_name, rows=range(start, stop))
            s_chunk = scales_all[start // 32 : -(-stop // 32)]
            buf = fold_fp8_to_bf16(w_chunk, s_chunk, name=spec.name)
            _pwrite_all(fd, buf, pos)
            hasher.update(buf)
            pos += len(buf)
    elif len(w_info.shape) >= 2:
        n_rows = w_info.shape[0]
        row_elems = w_info.nbytes // n_rows // (2 if w_info.dtype == "BF16" else 4)
        out_item = 4 if spec.ggml_type == QT.F32 else 2
        rows_per_chunk = max(1, _CHUNK_BYTES // max(1, row_elems * out_item))
        for start in range(0, n_rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, n_rows)
            raw = checkpoint.read(w_name, rows=range(start, stop))
            if w_info.dtype == "BF16" and spec.ggml_type == QT.BF16:
                buf = canonicalize_bf16(raw, name=spec.name)
            elif w_info.dtype == "BF16" and spec.ggml_type == QT.F32:
                buf = bf16_to_f32(raw, name=spec.name)
            elif w_info.dtype == "F32" and spec.ggml_type == QT.F32:
                buf = canonicalize_f32(raw, name=spec.name)
            else:
                raise ValueError(f"{spec.name}: unsupported conversion {w_info.dtype} -> {spec.ggml_type.name}")
            _pwrite_all(fd, buf, pos)
            hasher.update(buf)
            pos += len(buf)
    else:
        raw = checkpoint.read(w_name)
        if w_info.dtype == "BF16" and spec.ggml_type == QT.BF16:
            buf = canonicalize_bf16(raw, name=spec.name)
        elif w_info.dtype == "BF16" and spec.ggml_type == QT.F32:
            buf = bf16_to_f32(raw, name=spec.name)
        elif w_info.dtype == "F32" and spec.ggml_type == QT.F32:
            buf = canonicalize_f32(raw, name=spec.name)
        else:
            raise ValueError(f"{spec.name}: unsupported conversion {w_info.dtype} -> {spec.ggml_type.name}")
        _pwrite_all(fd, buf, pos)
        hasher.update(buf)
        pos += len(buf)

    if pos - offset != spec.nbytes:
        raise ValueError(f"{spec.name}: wrote {pos - offset} bytes, expected {spec.nbytes}")
    return hasher.digest()


def write_mxfp4_exps(checkpoint: Checkpoint, spec: TensorSpec, fd: int, offset: int) -> bytes:
    """Stream-stack all experts E = 0..n_experts-1 into `fd` at `offset` as GGML_TYPE_MXFP4."""
    layer = spec.layer
    w_key = spec.matrix
    k, n, n_experts = spec.ne
    slice_bytes = (k // 32) * 17 * n
    hasher = tg.Hasher()
    for e in range(n_experts):
        w_name = f"layers.{layer}.ffn.experts.{e}.{w_key}.weight"
        s_name = f"layers.{layer}.ffn.experts.{e}.{w_key}.scale"
        w = checkpoint.read(w_name)
        s = checkpoint.read(s_name)
        buf = pack_mxfp4_slice(w, s, name=f"{spec.name}[{e}]")
        if len(buf) != slice_bytes:
            raise ValueError(f"{spec.name}[{e}]: packed {len(buf)} bytes, expected {slice_bytes}")
        _pwrite_all(fd, buf, offset + e * slice_bytes)
        hasher.update(buf)
    return hasher.digest()


def write_engram_embed(checkpoint: Checkpoint, spec: TensorSpec, fd: int, offset: int) -> bytes:
    """Stream unpadded 264-B Engram rows (256 FP8 + 8 E8M0) into `fd` with POSIX_FADV_DONTNEED."""
    w_name, s_name = spec.sources
    row_bytes, n_rows = spec.ne
    head_dim = checkpoint.tensors[w_name].shape[1]
    hasher = tg.Hasher()
    for start in range(0, n_rows, _ENGRAM_CHUNK_ROWS):
        stop = min(start + _ENGRAM_CHUNK_ROWS, n_rows)
        r = range(start, stop)
        w = checkpoint.read(w_name, rows=r)
        s = checkpoint.read(s_name, rows=r)
        if (s == 0xFF).any():
            raise ValueError(f"{spec.name}: E8M0 scale contains 0xFF (NaN) in rows {start}..{stop}")
        if ((w & 0x7F) == 0x7F).any():
            raise ValueError(f"{spec.name}: FP8 value contains NaN in rows {start}..{stop}")
        buf = np.empty((stop - start, row_bytes), dtype=np.uint8)
        buf[:, :head_dim] = w
        buf[:, head_dim:] = s
        raw = buf.tobytes()
        chunk_off = offset + start * row_bytes
        _pwrite_all(fd, raw, chunk_off)
        _fadvise_dontneed(fd, chunk_off, len(raw))
        hasher.update(raw)
    return hasher.digest()


def write_tensor_to_file(
    checkpoint: Checkpoint,
    shard_path: Path,
    spec: TensorSpec,
    offset: int,
) -> bytes:
    """Worker entry point: open `shard_path` and write one tensor at `offset`."""
    fd = os.open(shard_path, os.O_RDWR)
    try:
        if spec.kind == "dense":
            return write_dense_tensor(checkpoint, spec, fd, offset)
        if spec.kind == "mxfp4_exps":
            return write_mxfp4_exps(checkpoint, spec, fd, offset)
        if spec.kind == "engram_embed":
            return write_engram_embed(checkpoint, spec, fd, offset)
        raise ValueError(f"{spec.name}: unexpected worker tensor kind {spec.kind!r}")
    finally:
        os.close(fd)
