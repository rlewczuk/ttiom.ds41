# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack writer: its plan from the checkpoint's headers, the Coded Form pages of one expert matrix, the
fixed-D header, each tensor's payload at its planned offset, and the checksum patch. docs/formats.md § Coded Pack
defines the bytes; the Model's rules give the matrices, their pages and the quant key (coded_tensors, expert_pages,
coded_quant) and, through the FileRole of each form's role, the version; ttiom-convert build (build.py) calls these
functions and owns their order. The MXFP4 page layout is the one MXFP4-PROBE proved lossless (findings.md § Tile
layout); a BFP8_b page is one tile of § BFP8_b page layout."""

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import gguf as ttgguf
from ttiom.convert import pack, plan, tiles
from ttiom.convert.plan import Entry, PlanError
from ttiom.convert.sources import Checkpoint

if TYPE_CHECKING:
    from ttiom.convert.rules import ModelRules, Sources

CODED_FILE = "coded-pack.gguf"
CODED_ARCH = "ttiom-coded"
CODED_D = plan.PACK_D
CHECKSUM_KEY = f"{CODED_ARCH}.tensor.checksum"
PAGE = 1088
CODES = 512  # a tile's code bytes
CHUNK_BUDGET = pack.CHUNK_BUDGET  # code bytes read per band
S_MIN, S_MAX = 3, 252  # the scale bytes the decode is exact for (§ Page layout, Range)
# form -> (file, manifest role): version 1 is mxfp4; version 2 names its form (§ Coded Pack, version 2)
FORMS = {"mxfp4": (CODED_FILE, "coded-pack"), "bfp8_b": ("coded-pack-bfp8.gguf", "coded-pack-bfp8")}
_GRID = {"mxfp4": (32, 64, 2048), "bfp8_b": (32, 32, 1024)}  # form -> (N step, K step, elements a page)

# § Page layout, Codes: the stored nibble of each E2M1 code; 5 and 6 swap (and 13, 14), -0 (8) becomes +0.
NIB = np.array([0, 1, 2, 3, 4, 6, 5, 7, 0, 9, 10, 11, 12, 14, 13, 15], np.uint8)
BYTE = (NIB[np.arange(256) & 15] | (NIB[np.arange(256) >> 4] << 4)).astype(np.uint8)


@dataclasses.dataclass(frozen=True)
class CodedPlan:
    entries: tuple[Entry, ...]  # shape = (N, K), the logical matrix W
    kvs: list[tuple]
    converter: str
    bytes: int  # the file
    header: int  # the header without the filler
    sources: tuple[str, ...]  # the checkpoint shards read, in checkpoint order
    form: str = "mxfp4"


def page_count(form: str, n: int, k: int) -> int:
    """P, the pages of W [N, K] in `form`; ValueError when W is no whole number of its pages' tiles."""
    rn, rk, per = _GRID[form]
    if n % rn or k % rk:
        raise ValueError(f"W [{n}, {k}]: N must be a multiple of {rn} and K of {rk} ({form} pages)")
    return n * k // per


def check_scale_range(name: str, scales: np.ndarray) -> None:
    lo, hi = int(scales.min()), int(scales.max())
    if lo < S_MIN or hi > S_MAX:
        raise ValueError(f"{name}: scale bytes {lo}..{hi}, outside {S_MIN}..{S_MAX}, where the Coded Form is exact")


def pages(codes: np.ndarray, scales: np.ndarray, name: str = "matrix") -> np.ndarray:
    """W's checkpoint bytes, codes uint8 [N, K/2] (element 2j in the low nibble of byte j) and E8M0 scales uint8
    [N, K/32], -> uint8 [N·K/2048, 1088] Coded Form pages. N may be any multiple of 32 (a band of whole tile rows)."""
    n, kb = codes.shape
    if n % 32 or kb % 32 or scales.shape != (n, kb // 16):
        raise ValueError(
            f"{name}: codes {list(codes.shape)} and scales {list(scales.shape)} are no [N, K/2] and [N, K/32]"
        )
    check_scale_range(name, scales)
    rt, ct = n // 32, kb // 16
    # byte (32 tr + 16 ih + fr, 16 tc + 8 jh + b) -> tile (tr, tc), face 2 ih + jh, face row fr, byte b
    c = codes.reshape(rt, 2, 16, ct, 2, 8).transpose(0, 3, 1, 4, 2, 5).reshape(rt * ct, CODES)
    c = BYTE[c]
    e = (scales.reshape(rt, 32, ct).transpose(0, 2, 1).reshape(rt * ct, 32) + 1).astype(np.uint8)
    out = np.empty((rt * ct // 2, PAGE), np.uint8)
    out[:, :512] = c[0::2]
    out[:, 512:544] = e[0::2]
    out[:, 544:576] = e[1::2]
    out[:, 576:] = c[1::2]
    return out


def bfp8_pages(w: np.ndarray, name: str = "matrix") -> np.ndarray:
    """W fp32 (or bf16 bits as uint16) [N, K], N and K multiples of 32 -> uint8 [N·K/1024, 1088] BFP8_b pages, one
    tile each in tile row order (§ BFP8_b page layout); ValueError naming `name` for an exponent outside 7-254."""
    n, k = w.shape
    if n % 32 or k % 32:
        raise ValueError(f"{name}: W [{n}, {k}]: N and K must be multiples of 32")
    return tiles.to_bfp8(tiles.to_tiles(w), name)


def _kvs(rules: "ModelRules", src: "Sources", entries: tuple[Entry, ...], conv: str, major: int, form: str) -> list:
    """§ Coded Pack § Keys without general.architecture, general.alignment and the filler; version 2 adds form and
    quant after the converter."""
    a, checkpoint, V = CODED_ARCH, src.checkpoint, GGUFValueType
    v2 = [(f"{a}.form", V.STRING, form), (f"{a}.quant", V.STRING, rules.coded_quant(src, form))] if major == 2 else []
    return [
        ("general.name", V.STRING, rules.manifest_name),
        (f"{a}.version_major", V.UINT32, major),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        *v2,
        *plan.config_kvs(rules, checkpoint, a),
        (f"{a}.expert.layers", V.UINT32, src.shape["layers"]),
        (f"{a}.expert.count", V.UINT32, src.shape["experts"]),
        (f"{a}.source.files", V.ARRAY, list(checkpoint.files), V.STRING),
        (f"{a}.tensor.shape", V.ARRAY, [v for e in entries for v in e.shape], V.UINT32),
        (f"{a}.tensor.source", V.ARRAY, [",".join(e.sources) for e in entries], V.STRING),
        (f"{a}.tensor.source_file", V.ARRAY, [e.source_file for e in entries], V.UINT16),
        (f"{a}.tensor.checksum", V.ARRAY, [0] * (2 * len(entries)), V.UINT64),
    ]


def make_plan(rules: "ModelRules", src: "Sources", conv: str | None = None, form: str = "mxfp4") -> CodedPlan:
    """The Coded Pack of `form` of the rules' coded_tensors (§ Tensor order and names), at the major of the FileRole
    the rules list for FORMS[form]'s role (1: mxfp4 only, today's keys; 2: form and quant); conv: the converter string
    (None: this checkout's). A Model without that role, a version-1 role of another form, or a matrix the pages cannot
    hold fails the plan naming it."""
    if form not in FORMS:
        raise PlanError(f"{form}: no Coded Pack form, expected one of {', '.join(FORMS)}")
    file, role = FORMS[form]
    f = next((f for f in rules.files if f.role == role), None)
    if f is None:
        raise PlanError(f"{rules.manifest_name} lists no {role} file ({file}) for {form} pages")
    if f.major not in (1, 2) or (f.major == 1 and form != "mxfp4"):
        raise PlanError(f"{file}: version {f.major} of the {role} role cannot hold {form} pages")
    specs = []
    for t in rules.coded_tensors(src):
        n, k = t["shape"]
        try:
            p = page_count(form, n, k)
        except ValueError as e:
            raise PlanError(f"{t['name']}: {e}") from None
        specs.append({**t, "ggml_type": GGMLQuantizationType.I8, "ne": (PAGE, p), "bytes": PAGE * p})
    entries, size = plan._entries(specs, CODED_D)
    conv = plan.converter() if conv is None else conv
    kvs = _kvs(rules, src, entries, conv, f.major, form)
    used = {e.source_file for e in entries}
    checkpoint = src.checkpoint
    return CodedPlan(
        entries=entries,
        kvs=kvs,
        converter=conv,
        bytes=size,
        header=plan._header(CODED_ARCH, CODED_D, kvs, entries),
        sources=tuple(f for i, f in enumerate(checkpoint.files) if i in used),
        form=form,
    )


def plan_hash(p: CodedPlan, checkpoint: Checkpoint) -> str:
    """The cs_hex over the plan (the converter, the entries and the keys) and the checkpoint's names, sizes and
    mtimes: what a resumed step must find unchanged."""
    doc = {"converter": p.converter, "entries": p.entries, "kvs": p.kvs, "sources": checkpoint.stat()}
    text = json.dumps(plan._jsonable(doc), sort_keys=True, separators=(",", ":"))
    return ttgguf.cs_hex(text.encode("utf-8"))


def write_header(path: Path | str, p: CodedPlan) -> None:
    """Creates `path` afresh: the header with zeroed checksums, then sparse zeros up to the planned end."""
    Path(path).unlink(missing_ok=True)
    tensors = [(e.name, e.ggml_type, e.ne, e.bytes) for e in p.entries]
    offsets = ttgguf.write_header(path, CODED_ARCH, CODED_D, p.kvs, tensors)
    for e, offset in zip(p.entries, offsets, strict=True):
        if offset != e.offset:
            raise ValueError(f"{e.name}: the header puts it at {offset}, the plan at {e.offset}")
    if (end := os.stat(path).st_size) != p.bytes:
        raise ValueError(f"{path}: the file ends at {end}, the plan at {p.bytes}")
    pack.sync(path)


def write_tensor(
    path: Path | str, entry: Entry, rules: "ModelRules", src: "Sources", form: str, budget: int = CHUNK_BUDGET
) -> bytes:
    """Writes the entry's pages of `form` (rules.expert_pages, in bands of whole tile rows of at most about `budget`
    bytes) at its offset of the existing file, and returns their 16-B canonical digest. Its own fd, never truncating:
    tensors can be written concurrently, and a rewrite is idempotent. A value the form cannot hold (an MXFP4 scale byte
    outside S_MIN..S_MAX, a BFP8_b exponent outside 7-254) fails before any write."""
    return pack.write_chunks(path, entry, rules.expert_pages(src, entry, form, budget))


def patch_checksums(path: Path | str, p: CodedPlan, digests: Mapping[str, bytes]) -> None:
    """Writes each tensor's 16-B canonical digest into the checksum array, in plan order."""
    names = [e.name for e in p.entries]
    missing = [n for n in names if n not in digests]
    extra = sorted(set(digests) - set(names))
    if missing:
        raise ValueError(f"{missing[0]}: no digest ({len(missing)} tensors without one)")
    if extra:
        raise ValueError(f"{extra[0]}: a digest for no tensor of the plan ({len(extra)} in all)")
    ttgguf.patch_array(path, CHECKSUM_KEY, [v for n in names for v in ttgguf.lohi(digests[n])])
    pack.sync(path)
