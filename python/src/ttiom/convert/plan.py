# SPDX-License-Identifier: Apache-2.0
"""The converter's plan, from the sources' headers alone: every Device Pack and Engram File tensor (name, format,
orientation, shapes, sources, offset, size), both files' keys, the copies, the free-space check, the plan hash and
the converter string. docs/formats.md § Device Pack and § Engram File define the containers; the Model's rules
(ttiom.convert.rules) say where each checkpoint tensor goes."""

import dataclasses
import importlib.metadata
import json
import os
import shutil
import subprocess
from enum import Enum, IntEnum
from pathlib import Path
from typing import TYPE_CHECKING

from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import gguf as ttgguf
from ttiom.convert.sources import Checkpoint, TensorInfo

if TYPE_CHECKING:
    from ttiom.convert.rules import ModelRules, Sources, TensorClass

PACK_FILE = "device-pack.gguf"
ENGRAM_FILE = "engram.gguf"
PROFILE_FILE = "usage-profile.shipped"

TILE = (32, 32, 16, 16)
ROW_MAJOR = (0, 0, 0, 0)
ALIGNMENT = ttgguf.ALIGNMENT
PACK_ARCH = "ttiom-pack"
PACK_D = 16 << 20
ENGRAM_ARCH = "ttiom-engram"
ENGRAM_D = 64 << 10


class PlanError(ValueError):
    """The sources cannot be planned: names the tensor, key or file and the found and expected values."""


class Format(IntEnum):
    """ttiom-pack.tensor.format."""

    bf16 = 0
    fp32 = 1
    bfp8_b = 2  # from version 3


class Orientation(IntEnum):
    nk = 0
    kn = 1


@dataclasses.dataclass(frozen=True)
class Entry:
    index: int  # tensor-info index in its file
    name: str
    ggml_type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order
    bytes: int  # the payload, exactly the GGUF size of ne
    offset: int  # absolute, in the file
    sources: tuple[str, ...]  # weight then scale, or the ISTA tensor
    source_file: int  # index into the file's source.files
    format: Format | None = None  # Pack only
    orientation: Orientation | None = None
    tile: tuple[int, int, int, int] | None = None
    shape: tuple[int, int, int] | None = None  # B, R, C
    padded_shape: tuple[int, int, int] | None = None
    rows: int | None = None  # Engram row tables only


@dataclasses.dataclass(frozen=True)
class Copy:
    name: str  # in the Model Directory
    path: Path  # the source
    size: int


@dataclasses.dataclass(frozen=True)
class Plan:
    pack: tuple[Entry, ...]
    engram: tuple[Entry, ...]
    pack_kvs: list[tuple]
    engram_kvs: list[tuple]
    copies: tuple[Copy, ...]
    converter: str
    shape: dict
    pack_bytes: int
    engram_bytes: int
    total_bytes: int
    pack_header: int
    engram_header: int
    excluded: tuple[str, ...]


_REPO = Path(__file__).resolve().parents[4]


def converter() -> str:
    """`ttiom-convert <version>+g<commit>` of this checkout (or `+unknown` outside git)."""
    try:
        version = importlib.metadata.version("ttiom")
    except importlib.metadata.PackageNotFoundError as e:
        raise PlanError(f"converter: the ttiom package is not installed: {e}") from e
    if not (_REPO / ".git").exists():
        return f"ttiom-convert {version}+unknown"
    try:
        git = subprocess.run(
            ["git", "-C", str(_REPO), "rev-parse", "--short=7", "HEAD"], capture_output=True, text=True
        )
    except FileNotFoundError as e:
        raise PlanError(f"converter: no git to name the commit of {_REPO}: {e}") from e
    commit = git.stdout.strip()
    if git.returncode or not commit:
        raise PlanError(f"converter: git finds no commit for {_REPO}: {git.stderr.strip()}")
    return f"ttiom-convert {version}+g{commit}"


Q = GGMLQuantizationType
NK, KN = Orientation.nk, Orientation.kn

_DTYPE_FORMAT = {"F8_E4M3": Format.bf16, "BF16": Format.bf16, "F32": Format.fp32}
_SCALED = ("F8_E4M3",)
_TILE_BYTES = {Format.bf16: 2048, Format.fp32: 4096, Format.bfp8_b: 1088}  # § Tile byte layout
_STORED_AS = ("BF16", "F32")  # the source dtypes a class's own format applies to
_ELEMENT_BYTES = {Format.bf16: 2, Format.fp32: 4}


def _pad(n: int) -> int:
    return -(-n // ALIGNMENT) * ALIGNMENT


def _blocks32(n: int) -> int:
    return -(-n // 32)


def _shape(info: TensorInfo) -> list[int]:
    return list(info.shape)


@dataclasses.dataclass
class _Classes:
    all: dict[str, "TensorClass"]  # every checkpoint tensor
    weights: dict[str, "TensorClass"]  # the Pack's, in checkpoint order
    excluded: list[str]
    parts: dict[str, list[str]]  # Pack weight -> the parts stored in it, in checkpoint order


def _classify(rules: "ModelRules", src: "Sources") -> _Classes:
    """Every checkpoint name in exactly one class of the rules; a scale goes with its Pack weight."""
    from ttiom.convert.rules import EXCLUDED, PACK, PART, SCALE

    classes = {name: rules.classify(src, name) for name in src.checkpoint.tensors}
    weights = {name: c for name, c in classes.items() if c.kind == PACK}
    parts: dict[str, list[str]] = {}
    for name, c in classes.items():
        if c.kind == SCALE:
            weight = name.removesuffix(".scale") + ".weight"
            if weight not in weights:
                raise PlanError(f"{name}: a scale without its Pack weight {weight}")
        if c.kind == PART:
            if c.into not in weights:
                raise PlanError(f"{name}: a part of {c.into}, which is no Pack weight")
            check_dtype(src.checkpoint, name, c.dtype)
            parts.setdefault(c.into, []).append(name)
    rules.check_classes(src, classes)
    return _Classes(classes, weights, sorted(n for n, c in classes.items() if c.kind == EXCLUDED), parts)


def check_dtype(checkpoint: Checkpoint, name: str, want: str | None) -> str:
    """The tensor's checkpoint dtype; PlanError unless it is `want` (None: any)."""
    dtype = checkpoint.tensors[name].dtype
    if want is not None and dtype != want:
        raise PlanError(f"{name}: stored as {dtype}, expected {want}")
    return dtype


def _check_scale(checkpoint: Checkpoint, classes: _Classes, name: str, dtype: str, shape: list[int]) -> str | None:
    """The scale folded into `name`, checked against the weight's dtype, logical shape [R, C] and shard."""
    scale = name.removesuffix(".weight") + ".scale"
    has = scale in checkpoint.tensors
    if (dtype in _SCALED) != has:
        what = "has no scale" if not has else "has a scale"
        raise PlanError(f"{name}: {dtype} {what} {scale}; scales go with {' and '.join(_SCALED)} only")
    if not has:
        return None
    check_dtype(checkpoint, scale, classes.all[scale].dtype)
    w, s = checkpoint.tensors[name], checkpoint.tensors[scale]
    if len(shape) != 2:
        raise PlanError(f"{name}: {dtype} {shape} with a scale is not 2-D")
    r, c = shape
    want = [_blocks32(r), _blocks32(c)]
    if _shape(s) != want:
        raise PlanError(f"{scale}: shape {_shape(s)}, expected {want} for {dtype} {name} {shape}")
    if s.file != w.file:
        raise PlanError(f"{scale}: in {s.file}, but its weight {name} is in {w.file}")
    return scale


def _stored(name: str, shape: list[int], orientation: Orientation, groups: int) -> tuple[int, int, int]:
    """The stored shape B, R, C (docs/formats.md § Layout, § Small and odd tensors)."""
    if len(shape) == 1:
        if orientation != NK:
            raise PlanError(f"{name}: a 1-D tensor {shape} cannot be stored {orientation.name}")
        return 1, 1, shape[0]
    if len(shape) != 2:
        raise PlanError(f"{name}: shape {shape} is neither 1-D nor 2-D")
    n, k = shape
    if n % groups:
        raise PlanError(f"{name}: {groups} stored matrices do not divide its {n} rows")
    n //= groups
    return (groups, n, k) if orientation == NK else (groups, k, n)


def _format(name: str, cls: "TensorClass", dtype: str, dense_bf16: bool) -> Format:
    """The stored format: the class's own (BF16 and F32 sources only; bfp8_b as bf16 with dense_bf16), else the
    dtype's."""
    if cls.format is None:
        return _DTYPE_FORMAT[dtype]
    if dtype not in _STORED_AS:
        raise PlanError(f"{name}: a {dtype} source cannot be stored {cls.format.name}")
    if cls.format == Format.bfp8_b and dense_bf16:
        return Format.bf16
    return cls.format


def _pack_specs(rules: "ModelRules", checkpoint: Checkpoint, classes: _Classes, dense_bf16: bool) -> list[dict]:
    """The Pack entries' fields but index and offset, in file order (§ Tensor order and names): the layers' tensors
    by (layer, stored name), then the rules' pack_tail (stored names)."""
    file_index = {f: i for i, f in enumerate(checkpoint.files)}
    dense, tail, names = [], {}, {}
    for name, cls in classes.weights.items():
        dtype = check_dtype(checkpoint, name, cls.dtype)
        info = checkpoint.tensors[name]
        stored_name = cls.name or name
        if stored_name in names:
            raise PlanError(f"{name}: stored as {stored_name}, as {names[stored_name]} is")
        names[stored_name] = name
        shape = list(cls.shape) if cls.shape is not None else _shape(info)
        scale = _check_scale(checkpoint, classes, name, dtype, _shape(info))
        orientation, row_major = cls.orientation, cls.row_major
        fmt = _format(name, cls, dtype, dense_bf16)
        if fmt == Format.bfp8_b and row_major:
            raise PlanError(f"{name}: bfp8_b is tiled only, not row-major")
        b, r, c = _stored(name, shape, orientation, cls.groups)
        if row_major:
            if b != 1:
                raise PlanError(f"{name}: a row-major tensor of {b} matrices")
            eb = _ELEMENT_BYTES[fmt]
            tile, padded, size, ne = ROW_MAJOR, (b, r, c), r * c * eb, (c * eb, r)
        else:
            tiles, tb = b * _blocks32(r) * _blocks32(c), _TILE_BYTES[fmt]
            tile, padded, size, ne = TILE, (b, _blocks32(r) * 32, _blocks32(c) * 32), tiles * tb, (tb, tiles)
        spec = {
            "name": stored_name,
            "ggml_type": Q.I8,
            "ne": ne,
            "bytes": size,
            "sources": (name, scale) if scale else (name, *classes.parts.get(name, ())),
            "source_file": file_index[info.file],
            "format": fmt,
            "orientation": orientation,
            "tile": tile,
            "shape": (b, r, c),
            "padded_shape": padded,
        }
        if cls.layer is not None:
            dense.append(((cls.layer, stored_name.encode()), spec))
        elif stored_name in rules.pack_tail:
            tail[stored_name] = spec
        else:
            raise PlanError(f"{name}: a Pack tensor of no layer, and not in the rules' tail {list(rules.pack_tail)}")
    absent = [name for name in rules.pack_tail if name not in tail]
    if absent:
        raise PlanError(f"{absent[0]}: missing in the checkpoint")
    return [s for _, s in sorted(dense, key=lambda x: x[0])] + [tail[name] for name in rules.pack_tail]


def _entries(specs: list[dict], d: int) -> tuple[tuple[Entry, ...], int]:
    """Entries at offsets D + Σ pad4096(bytes) (§ Byte order and GGUF rules), and the file size."""
    out, offset = [], d
    for index, spec in enumerate(specs):
        out.append(Entry(index=index, offset=offset, **spec))
        offset += _pad(spec["bytes"])
    return tuple(out), offset


V = GGUFValueType

# § Engram File § Rows and blocks: a row is 264 bytes, 15 rows per 4 KiB block (version 1)
ROW_BYTES, ROWS_PER_BLOCK, BLOCK_BYTES = 264, 15, 4096
# § Engram File § Version 2: a row format's stored bytes per 32 values, the one table of row formats. The names are
# FAKE-QUANT's: ttiom.convert.rtn.<name> is the format's encoder (engram._chunk_v2).
ROW_FORMATS = {"q8_0": 34}


@dataclasses.dataclass(frozen=True)
class RowLayout:
    """A version-2 Engram File's rows: each row_values values stored in row_format, whole rows per 4 KiB block."""

    row_format: str
    row_values: int

    def __post_init__(self):
        if self.row_format not in ROW_FORMATS or self.row_values <= 0 or self.row_values % 32:
            raise PlanError(
                f"row layout: {self.row_format} rows of {self.row_values} values; the formats are "
                f"{', '.join(ROW_FORMATS)}, the values a positive multiple of 32"
            )

    @property
    def row_bytes(self) -> int:
        return self.row_values // 32 * ROW_FORMATS[self.row_format]

    @property
    def rows_per_block(self) -> int:
        return BLOCK_BYTES // self.row_bytes

    def blocks(self, rows: int) -> int:
        return -(-rows // self.rows_per_block)


def config_kvs(rules: "ModelRules", checkpoint: Checkpoint, arch: str) -> list[tuple]:
    """The rules' config keys of a Pack of architecture `arch`: each checkpoint file verbatim, in key order."""
    return [(f"{arch}.{key}", V.STRING, checkpoint.text(file)) for key, file in rules.config_keys.items()]


def _engram_kvs(
    name: str, model: list[tuple], files: list[str], engram: tuple[Entry, ...], conv: str, layout: RowLayout | None
) -> list[tuple]:
    """§ Engram File § Keys without general.architecture, general.alignment and the filler: version 1 without a row
    layout, else version 2 (§ Version 2)."""
    a = ENGRAM_ARCH
    if layout is None:
        rows = [
            (f"{a}.row_bytes", V.UINT32, ROW_BYTES),
            (f"{a}.rows_per_block", V.UINT32, ROWS_PER_BLOCK),
        ]
    else:
        rows = [
            (f"{a}.row_values", V.UINT32, layout.row_values),
            (f"{a}.row_format", V.STRING, layout.row_format),
            (f"{a}.row_bytes", V.UINT32, layout.row_bytes),
            (f"{a}.rows_per_block", V.UINT32, layout.rows_per_block),
        ]
    return [
        ("general.name", V.STRING, name),
        (f"{a}.version_major", V.UINT32, 1 if layout is None else 2),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        *model,
        *rows,
        (f"{a}.block_bytes", V.UINT32, BLOCK_BYTES),
        (f"{a}.source.files", V.ARRAY, list(files), V.STRING),
        (f"{a}.tensor.source", V.ARRAY, [",".join(e.sources) for e in engram], V.STRING),
        (f"{a}.tensor.source_file", V.ARRAY, [e.source_file for e in engram], V.UINT16),
        (f"{a}.tensor.checksum", V.ARRAY, [0] * (2 * len(engram)), V.UINT64),
    ]


def _pack_kvs(rules: "ModelRules", src: "Sources", pack: tuple[Entry, ...], conv: str) -> list[tuple]:
    """§ Device Pack § Keys without general.architecture, general.alignment and the filler."""
    a, checkpoint, shape = PACK_ARCH, src.checkpoint, src.shape
    return [
        ("general.name", V.STRING, rules.manifest_name),
        (f"{a}.version_major", V.UINT32, pack_major(pack)),
        (f"{a}.version_minor", V.UINT32, 0),
        (f"{a}.converter", V.STRING, conv),
        *config_kvs(rules, checkpoint, a),
        (f"{a}.expert.layers", V.UINT32, shape["layers"]),
        (f"{a}.expert.count", V.UINT32, shape["experts"]),
        *rules.tokenizer_keys(src),
        (f"{a}.source.files", V.ARRAY, list(checkpoint.files), V.STRING),
        (f"{a}.tensor.format", V.ARRAY, [int(e.format) for e in pack], V.UINT8),
        (f"{a}.tensor.orientation", V.ARRAY, [int(e.orientation) for e in pack], V.UINT8),
        (f"{a}.tensor.tile", V.ARRAY, [v for e in pack for v in e.tile], V.UINT8),
        (f"{a}.tensor.shape", V.ARRAY, [v for e in pack for v in e.shape], V.UINT32),
        (f"{a}.tensor.padded_shape", V.ARRAY, [v for e in pack for v in e.padded_shape], V.UINT32),
        (f"{a}.tensor.source", V.ARRAY, [",".join(e.sources) for e in pack], V.STRING),
        (f"{a}.tensor.source_file", V.ARRAY, [e.source_file for e in pack], V.UINT16),
        (f"{a}.tensor.checksum", V.ARRAY, [0] * (2 * len(pack)), V.UINT64),
    ]


def pack_major(pack: tuple[Entry, ...]) -> int:
    """§ Magic and version: 3 when a tensor is bfp8_b (a format code version 2 does not have), else 2."""
    return 3 if any(e.format == Format.bfp8_b for e in pack) else 2


def _header(arch: str, d: int, kvs: list[tuple], entries: tuple[Entry, ...]) -> int:
    """The header's bytes without the filler key, as GGUF's write_header measures it; it must fit D with the
    filler record (key, type, empty string)."""
    try:
        size = ttgguf.header_size(arch, kvs, [(e.name, e.ggml_type, e.ne, e.bytes) for e in entries])
    except ValueError as e:
        raise PlanError(f"{arch}: {e}") from e
    need = size + 8 + len(f"{arch}.header_pad".encode()) + 4 + 8
    if need > d:
        raise PlanError(f"{arch}: the header needs {need} bytes with its filler, more than D = {d}")
    return size


def lists(rules: "ModelRules", name: str) -> bool:
    """Whether the Model's files hold `name`: the one source of which of the shared GGUFs a Model has."""
    return any(f.name == name for f in rules.files)


def make_plan(rules: "ModelRules", src: "Sources", profile: Path | str | None = None, dense_bf16: bool = False) -> Plan:
    """The plan of the Model Directory from the Model's sources `src`; `profile` is the Usage Profile to copy (None:
    the rules' default); `dense_bf16` stores every tensor the rules give bfp8_b as bf16. The Engram File is planned
    when the rules' files list it (lists), and is empty (no entries, 0 bytes) otherwise."""
    classes = _classify(rules, src)
    pack, pack_bytes = _entries(_pack_specs(rules, src.checkpoint, classes, dense_bf16), PACK_D)
    conv = converter()
    if lists(rules, ENGRAM_FILE):
        eplan = rules.engram_plan(src)
        engram, engram_bytes = _entries(eplan.specs, ENGRAM_D)
        engram_kvs = _engram_kvs(rules.manifest_name, eplan.model_kvs, eplan.files, engram, conv, eplan.layout)
        engram_header = _header(ENGRAM_ARCH, ENGRAM_D, engram_kvs, engram)
    else:
        engram, engram_bytes, engram_kvs, engram_header = (), 0, [], 0
    pack_kvs = _pack_kvs(rules, src, pack, conv)
    copies = rules.copies(src, profile)
    return Plan(
        pack=pack,
        engram=engram,
        pack_kvs=pack_kvs,
        engram_kvs=engram_kvs,
        copies=copies,
        converter=conv,
        shape=dict(src.shape),
        pack_bytes=pack_bytes,
        engram_bytes=engram_bytes,
        total_bytes=pack_bytes + engram_bytes + sum(c.size for c in copies),
        pack_header=_header(PACK_ARCH, PACK_D, pack_kvs, pack),
        engram_header=engram_header,
        excluded=tuple(classes.excluded),
    )


_RESERVE = 1 << 20  # the manifest and the journal


def check_free_space(plan: Plan, model_dir: Path | str) -> None:
    """Raises PlanError unless the filesystem of `model_dir` (or of its nearest existing ancestor) has room for the
    planned outputs not yet in it. Creates nothing."""
    planned = {PACK_FILE: plan.pack_bytes, ENGRAM_FILE: plan.engram_bytes, **{c.name: c.size for c in plan.copies}}
    check_room(planned, model_dir)


def check_room(planned: dict[str, int], model_dir: Path | str) -> None:
    """check_free_space for the outputs `planned` (name -> bytes) and the reserve for the manifest and journal."""
    model_dir = Path(model_dir).absolute()
    present = 0
    for name, size in planned.items():
        path = model_dir / name
        if path.is_file():
            present += min(path.stat().st_blocks * 512, size)
    needed = sum(planned.values()) + _RESERVE - present
    where = next(p for p in (model_dir, *model_dir.parents) if p.exists())
    free = shutil.disk_usage(where).free
    if needed > free:
        raise PlanError(
            f"{model_dir}: needs {needed} B ({needed / 1e9:.2f} GB), "
            f"but {where} has {free} B ({free / 1e9:.2f} GB) free"
        )


def _jsonable(x):
    """x with enums by name (IntEnums too, which json.dumps would write as ints), dataclasses as dicts, tuples
    as lists."""
    if isinstance(x, Enum):
        return x.name
    if dataclasses.is_dataclass(x):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


def plan_hash(plan: Plan, src: "Sources") -> str:
    """The cs_hex over the plan, the converter, the sources' names, sizes and mtimes and the Model's other hashed
    sources (src.hashed(): DeepSeek's ISTA headers): what a resumed build must find unchanged."""
    sources: dict = {"checkpoint": src.checkpoint.stat()}
    profile = next((Path(c.path) for c in plan.copies if c.name == PROFILE_FILE), None)
    if profile is not None:
        st = os.stat(profile)
        sources["profile"] = (profile.name, st.st_size, st.st_mtime_ns)
    doc = {
        "converter": plan.converter,
        "pack": plan.pack,
        "engram": plan.engram,
        "pack_kvs": plan.pack_kvs,
        "engram_kvs": plan.engram_kvs,
        "copies": [(c.name, c.size) for c in plan.copies],
        "sources": sources,
    }
    for key, value in src.hashed().items():
        if key == "sources":
            sources.update(value)
        else:
            doc[key] = value
    text = json.dumps(_jsonable(doc), sort_keys=True, separators=(",", ":"))
    return ttgguf.cs_hex(text.encode("utf-8"))
