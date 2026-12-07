# SPDX-License-Identifier: Apache-2.0
"""The converter's checkpoint, indexed from its headers alone (safetensors). Payloads are read on demand with
os.preadv; no file or mapping stays open between calls, so the sources pickle to worker processes and are safe across
threads. A Model's other sources are its own (ttiom.<model>.convert)."""

import json
import math
import os
import struct
from pathlib import Path
from typing import NamedTuple

import numpy as np


class SourceError(ValueError):
    """A source's files disagree with each other or are cut short."""


# safetensors dtype -> bytes per element, for the dtypes of the checkpoint
ITEMSIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "I32": 4, "I64": 8}


def _pread(path: Path, offset: int, n: int, what: str) -> np.ndarray:
    """n bytes of `path` at `offset` into one fresh buffer."""
    buf = np.empty(n, np.uint8)
    view, got = memoryview(buf), 0
    fd = os.open(path, os.O_RDONLY)
    try:
        while got < n:
            k = os.preadv(fd, [view[got:]], offset + got)
            if k == 0:
                raise SourceError(f"{path.name}: {what}: {n - got} bytes missing at {offset + got}")
            got += k
    finally:
        os.close(fd)
    return buf


def _stat(root: Path, names: list[str]) -> list[tuple[str, int, int]]:
    return [(name, (s := os.stat(root / name)).st_size, s.st_mtime_ns) for name in names]


class TensorInfo(NamedTuple):
    file: str
    dtype: str  # safetensors dtype
    shape: tuple[int, ...]  # as stored
    offset: int  # absolute, in the file
    nbytes: int


def _safetensors_header(path: Path) -> tuple[dict, int]:
    """A shard's header JSON and where its data section starts."""
    try:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
    except (OSError, struct.error, ValueError) as e:
        raise SourceError(f"{path.name}: no readable safetensors header: {e}") from e
    return header, 8 + length


class Checkpoint:
    """The original checkpoint by its index and its shards' safetensors headers. metadata: the files besides the
    shards that stat() covers (the Model's ModelRules.metadata), the index first."""

    INDEX = "model.safetensors.index.json"

    def __init__(self, dir: Path | str, metadata: tuple[str, ...] = (INDEX, "config.json")):
        self.dir = Path(dir)
        self.metadata = tuple(metadata)
        weight_map: dict[str, str] = json.loads((self.dir / self.INDEX).read_text())["weight_map"]
        self.files: list[str] = sorted(set(weight_map.values()))
        tensors: dict[str, TensorInfo] = {}
        for file in self.files:
            header, data_start = _safetensors_header(self.dir / file)
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                if weight_map.get(name) != file:
                    where = f"in {weight_map[name]}" if name in weight_map else "missing"
                    raise SourceError(f"{file}: holds {name}, which the index lists {where}")
                dtype, shape, (begin, end) = entry["dtype"], tuple(entry["shape"]), entry["data_offsets"]
                if dtype not in ITEMSIZE:
                    raise SourceError(f"{file}: {name}: unknown dtype {dtype}")
                if end - begin != math.prod(shape) * ITEMSIZE[dtype]:
                    raise SourceError(f"{file}: {name}: bytes [{begin}, {end}) do not hold {dtype} {list(shape)}")
                tensors[name] = TensorInfo(file, dtype, shape, data_start + begin, end - begin)
        for name, file in weight_map.items():
            if name not in tensors:
                raise SourceError(f"{file}: lacks {name}, which the index lists there")
        self.tensors: dict[str, TensorInfo] = {name: tensors[name] for name in sorted(tensors)}

    def read(self, name: str, rows: range | None = None, *, at: tuple[int, ...] = ()) -> np.ndarray:
        """The stored bytes of `name`, uint8 [*shape[:-1], shape[-1] * itemsize] ([nbytes] for a 1-D tensor); with
        `rows` (a step-1 range over dimension 0 of a tensor of 2 or more dimensions), only those rows. `at` fixes the
        leading indices first (tensor[at]: Qwen's stacked experts), leaving 2 or more dimensions for `rows`; one
        contiguous read either way."""
        info = self.tensors[name]
        shape = (*info.shape[:-1], info.shape[-1] * ITEMSIZE[info.dtype]) if len(info.shape) > 1 else (info.nbytes,)
        offset, n = info.offset, info.nbytes
        if at:
            ok = len(at) <= len(shape) - 2 and all(0 <= i < d for i, d in zip(at, shape, strict=False))
            if not ok:
                raise ValueError(f"{info.file}: {name} {list(info.shape)}: at {at!r} is no leading index of a matrix")
            n = math.prod(shape[len(at) :])
            offset += sum(i * math.prod(shape[j + 1 :]) for j, i in enumerate(at))
            shape = shape[len(at) :]
        if rows is not None:
            ok = isinstance(rows, range) and rows.step == 1 and 0 <= rows.start <= rows.stop <= shape[0]
            if not ok or len(shape) < 2:
                raise ValueError(f"{info.file}: {name} {list(info.shape)}: rows {rows!r} is no step-1 range in it")
            row_bytes = n // shape[0] if shape[0] else 0
            offset, n = offset + rows.start * row_bytes, len(rows) * row_bytes
            shape = (len(rows), *shape[1:])
        return _pread(self.dir / info.file, offset, n, name).reshape(shape)

    def stat(self) -> list[tuple[str, int, int]]:
        """(name relative to dir, size, mtime_ns) of the metadata files and every shard."""
        return _stat(self.dir, [*self.metadata, *self.files])

    def text(self, name: str) -> str:
        """The file `name` (relative to dir) as UTF-8 text, verbatim: a config the Packs store."""
        return (self.dir / name).read_bytes().decode("utf-8")
