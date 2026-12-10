# SPDX-License-Identifier: Apache-2.0
"""The converter tests' helpers shared by every Model: copies of a Model Directory that cost only the blocks they
change, and the hollow files (a fixed-D GGUF whose filler is a hole). A Model's mini sources are its own
(ttiom.<model>.convert.testing)."""

import contextlib
import errno
import os
from pathlib import Path

from ttiom.convert.hollow import filler_range, write_hollow_header  # noqa: F401 (the tests' hollow files)

# A test's copy of a Model Directory hard-links its files over this size (the Pack, the Engram File, the shards) to one
# shared writable copy, and copies only the smaller ones (docs/TESTING_MANUAL.md § Test disk writes).
LINKED = 64 << 10

# The converter string of the cached test bases (coded-base, host-result): fixed, so that neither their bytes nor their
# cache keys name the commit and a commit outside python/ does not rewrite them.
CONVERTER = "ttiom-convert 0.0.0+gfixture"


@contextlib.contextmanager
def fixed_converter():
    """ttiom.convert.plan.converter() returns CONVERTER inside the block (every plan, Coded Pack and Host Pack header
    takes its string from there), the live one again after it."""
    from ttiom.convert import plan

    live = plan.converter
    plan.converter = lambda: CONVERTER
    try:
        yield
    finally:
        plan.converter = live


def restore_blocks(path: Path | str, want: bytes, block: int = 4096) -> None:
    """path back to `want`'s bytes and size, rewriting only the blocks that differ: a test's in-place change to a
    shared copy is undone at the cost of the blocks it changed."""
    with open(path, "r+b") as f:
        have = f.read()
        for at in range(0, len(want), block):
            if have[at : at + block] != want[at : at + block]:
                f.seek(at)
                f.write(want[at : at + block])
        f.truncate(len(want))


def copy_sparse(src: Path | str, dst: Path | str, skip: tuple[int, int] = (0, 0)) -> Path:
    """dst, a copy of src that writes only src's data extents (SEEK_DATA / SEEK_HOLE), so that its holes stay holes: a
    test's copy of a header written by write_header costs its D bytes, not the file's size. skip: a byte range
    [start, end) left as a hole too."""
    with open(src, "rb") as f, open(dst, "wb") as g:
        size, at = os.fstat(f.fileno()).st_size, 0
        while at < size:
            try:
                start = os.lseek(f.fileno(), at, os.SEEK_DATA)
            except OSError as error:
                if error.errno != errno.ENXIO:  # ENXIO: only a hole is left
                    raise
                break
            end = os.lseek(f.fileno(), start, os.SEEK_HOLE)
            for a, b in (
                ((start, min(end, skip[0])), (max(start, skip[1]), end)) if skip[0] < skip[1] else ((start, end),)
            ):
                f.seek(a)
                g.seek(a)
                while a < b:
                    chunk = f.read(min(b - a, 1 << 24))
                    g.write(chunk)
                    a += len(chunk)
            at = end
        g.truncate(size)
    return Path(dst)


def hollow_copy(src: Path | str, dst: Path | str, arch: str) -> Path:
    """dst, a sparse copy of the fixed-D GGUF src (copy_sparse) without its filler's value, left as a hole."""
    return copy_sparse(src, dst, skip=filler_range(src, arch))
