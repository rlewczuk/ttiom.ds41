# SPDX-License-Identifier: Apache-2.0
"""The Engram File writer: the fixed-D header, the row tables streamed from their checkpoint source tensors in
blocks, the Model's other tensors (rules.engram_tensor) and the checksum patch. docs/formats.md § Engram File defines
the file; the Model's rules plan it and check its sources before the header is written. BUILD calls these functions
from its workers; nothing here orchestrates."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import gguf
import numpy as np
import torch

from ttiom.convert import gguf as ttgguf
from ttiom.convert import rtn
from ttiom.convert.gguf import PIECE, Hasher, combine_pieces, cs, lohi
from ttiom.convert.plan import BLOCK_BYTES, ENGRAM_ARCH, ENGRAM_D, ROW_BYTES, ROWS_PER_BLOCK, Entry, Plan, RowLayout
from ttiom.convert.sources import Checkpoint

if TYPE_CHECKING:
    from ttiom.convert.rules import ModelRules, Sources

CHUNK_BLOCKS = 4096  # 16 MiB of output per inner chunk


class EngramMismatch(ValueError):
    """A source disagrees with the plan or with another source: names the key or tensor, expected and found."""

    def __init__(self, item: str, expected, found):
        super().__init__(f"{item}: expected {expected!r}, found {found!r}")
        self.item, self.expected, self.found = item, expected, found


def write_header(path: Path | str, plan: Plan, rules: "ModelRules", src: "Sources") -> None:
    """`path` afresh: the header of D bytes, then zeros (sparse) up to the planned end. The rules' checks
    (engram_check) run first, so a mismatch writes nothing."""
    rules.engram_check(plan, src)
    tensors = [(e.name, e.ggml_type, e.ne, e.bytes) for e in plan.engram]
    offsets = ttgguf.write_header(path, ENGRAM_ARCH, ENGRAM_D, plan.engram_kvs, tensors)
    for entry, offset in zip(plan.engram, offsets, strict=True):
        if offset != entry.offset:
            os.unlink(path)
            raise EngramMismatch(f"{entry.name} offset", entry.offset, offset)
    os.truncate(path, plan.engram_bytes)


def piece_count(entry: Entry, piece: int = PIECE) -> int:
    """The pieces of the entry's payload, ⌈bytes / piece⌉."""
    return -(-entry.bytes // piece)


def _pwrite(fd: int, data, offset: int) -> None:
    view = memoryview(data).cast("B")
    while len(view):
        n = os.pwrite(fd, view, offset)
        if n == 0:
            raise OSError(f"pwrite wrote nothing at {offset}")
        view, offset = view[n:], offset + n


def _chunk(out: int, sources: dict[str, int], entry: Entry, checkpoint: Checkpoint, blocks: range, hasher) -> None:
    """Blocks [blocks.start, blocks.stop) of the row table: read, placed, written and hashed. Its arrays die on
    return, so at most one chunk is alive at a time."""
    r0, r1 = blocks.start * ROWS_PER_BLOCK, min(blocks.stop * ROWS_PER_BLOCK, entry.rows)
    full, rem = divmod(r1 - r0, ROWS_PER_BLOCK)
    buf = np.zeros((len(blocks), BLOCK_BYTES), np.uint8)
    # A 3-D view: buf[:, :3960].reshape(-1, 264) would be a copy, and assigning into it would leave buf zero.
    slots = buf[:, : ROWS_PER_BLOCK * ROW_BYTES].reshape(len(blocks), ROWS_PER_BLOCK, ROW_BYTES)
    start = 0
    for name in entry.sources:  # weight, then scale
        part = checkpoint.read(name, rows=range(r0, r1))
        width = part.shape[1]
        slots[:full, :, start : start + width] = part[: full * ROWS_PER_BLOCK].reshape(full, ROWS_PER_BLOCK, width)
        if rem:  # the table's last block
            slots[full, :rem, start : start + width] = part[full * ROWS_PER_BLOCK :]
        start += width
        info = checkpoint.tensors[name]
        # the 203 GB stream must not evict PACK's page cache
        os.posix_fadvise(sources[info.file], info.offset + r0 * width, (r1 - r0) * width, os.POSIX_FADV_DONTNEED)
    _pwrite(out, buf, entry.offset + blocks.start * BLOCK_BYTES)
    hasher.update(buf)


def _chunk_v2(
    out: int, sources: dict[str, int], entry: Entry, checkpoint: Checkpoint, blocks: range, hasher, layout: RowLayout
) -> None:
    """_chunk for version 2: table row r is a row of the sources concatenated along dim 0, encoded in the layout's
    row format and placed rows_per_block to a block."""
    rpb, rb = layout.rows_per_block, layout.row_bytes
    r0, r1 = blocks.start * rpb, min(blocks.stop * rpb, entry.rows)
    rows = np.empty((r1 - r0, rb), np.uint8)
    encode = getattr(rtn, layout.row_format)  # plan.ROW_FORMATS' names are rtn's: bf16 [n, values] -> uint8 [n, bytes]
    first = 0  # the table row of the source's row 0
    for name in entry.sources:
        info = checkpoint.tensors[name]
        a, b = max(r0, first), min(r1, first + info.shape[0])
        if a < b:
            part = checkpoint.read(name, rows=range(a - first, b - first))
            values = torch.from_numpy(part).view(torch.bfloat16)
            rows[a - r0 : b - r0] = encode(values).numpy()
            width = part.shape[1]
            os.posix_fadvise(
                sources[info.file], info.offset + (a - first) * width, (b - a) * width, os.POSIX_FADV_DONTNEED
            )
        first += info.shape[0]
    buf = np.zeros((len(blocks), BLOCK_BYTES), np.uint8)
    slots = buf[:, : rpb * rb].reshape(len(blocks), rpb, rb)  # a view, as _chunk's
    full, rem = divmod(r1 - r0, rpb)
    slots[:full] = rows[: full * rpb].reshape(full, rpb, rb)
    if rem:
        slots[full, :rem] = rows[full * rpb :]
    _pwrite(out, buf, entry.offset + blocks.start * BLOCK_BYTES)
    hasher.update(buf)


def row_layout(path: Path | str) -> RowLayout | None:
    """The row layout of the Engram File header at path: None for version 1, else its version-2 keys'."""
    fields = gguf.GGUFReader(path).fields

    def value(key: str):
        return fields[f"{ENGRAM_ARCH}.{key}"].contents()

    if value("version_major") == 1:
        return None
    layout = RowLayout(value("row_format"), value("row_values"))
    found = (value("row_bytes"), value("rows_per_block"))
    if found != (layout.row_bytes, layout.rows_per_block):
        raise EngramMismatch(f"{path} row_bytes, rows_per_block", (layout.row_bytes, layout.rows_per_block), found)
    return layout


def write_rows(
    path: Path | str,
    entry: Entry,
    checkpoint: Checkpoint,
    pieces: range,
    piece: int = PIECE,
    chunk_blocks: int = CHUNK_BLOCKS,
) -> list[bytes]:
    """Writes the row table's bytes [pieces.start * piece, min(pieces.stop * piece, entry.bytes)) into the file
    made by write_header, then fdatasyncs. Returns each piece's digest, in order. Any split of the pieces gives the
    same bytes and digests."""
    if piece % BLOCK_BYTES or not 0 < piece <= PIECE:
        raise ValueError(f"{entry.name}: piece {piece} is no multiple of {BLOCK_BYTES} in (0, {PIECE}]")
    n = piece_count(entry, piece)
    if not (isinstance(pieces, range) and pieces.step == 1 and 0 <= pieces.start <= pieces.stop <= n):
        raise ValueError(f"{entry.name}: pieces {pieces!r} is no step-1 range in range({n})")
    if chunk_blocks <= 0:
        raise ValueError(f"{entry.name}: chunk_blocks {chunk_blocks} is not positive")
    n_blocks, per_piece = entry.bytes // BLOCK_BYTES, piece // BLOCK_BYTES
    layout = row_layout(path)
    files = {checkpoint.tensors[name].file for name in entry.sources}
    out = os.open(path, os.O_WRONLY)
    sources: dict[str, int] = {}
    try:
        for file in files:
            sources[file] = os.open(checkpoint.dir / file, os.O_RDONLY)
        digests = []
        for p in pieces:
            hasher = Hasher()
            end = min((p + 1) * per_piece, n_blocks)
            for b in range(p * per_piece, end, chunk_blocks):
                chunk = range(b, min(b + chunk_blocks, end))
                if layout is None:
                    _chunk(out, sources, entry, checkpoint, chunk, hasher)
                else:
                    _chunk_v2(out, sources, entry, checkpoint, chunk, hasher, layout)
            digests.append(hasher.digest())
        os.fdatasync(out)
    finally:
        for fd in (out, *sources.values()):
            os.close(fd)
    return digests


def write_tensor(path: Path | str, entry: Entry, rules: "ModelRules", src: "Sources") -> bytes:
    """Writes one entry's payload into the file made by write_header and returns its cs: a row table from the
    checkpoint, any other tensor as rules.engram_tensor gives it. Idempotent; safe to run concurrently with calls for
    other entries."""
    if entry.rows is not None:
        return combine_pieces(write_rows(path, entry, src.checkpoint, range(piece_count(entry))))
    data = rules.engram_tensor(src, entry.name)
    if len(data) != entry.bytes:
        raise EngramMismatch(f"{entry.name} bytes", entry.bytes, len(data))
    fd = os.open(path, os.O_WRONLY)
    try:
        _pwrite(fd, data, entry.offset)
        os.fdatasync(fd)
    finally:
        os.close(fd)
    return cs(data)


def patch_checksums(path: Path | str, plan: Plan, digests: Mapping[str, bytes]) -> None:
    """Writes `digests` (entry name -> 16-B digest, one per entry) into ttiom-engram.tensor.checksum, then
    fdatasyncs."""
    names = [e.name for e in plan.engram]
    missing, extra = [n for n in names if n not in digests], [n for n in digests if n not in names]
    if missing or extra:
        raise ValueError(f"{path}: checksums missing for {missing}, extra for {extra}")
    ttgguf.patch_array(path, f"{ENGRAM_ARCH}.tensor.checksum", [v for n in names for v in lohi(digests[n])])
    fd = os.open(path, os.O_WRONLY)
    try:
        os.fdatasync(fd)
    finally:
        os.close(fd)
