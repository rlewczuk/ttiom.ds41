# SPDX-License-Identifier: Apache-2.0
"""The synthetic Coded Pack (docs/formats.md § Coded Pack) for CodedPack and ModelDir, and its broken variants.

Runs after the PACK part, whose Device Pack it belongs to: it reads general.name, the config strings, the expert
counts and source.files from that file; in the full set, before MODELDIR's, which lists it. MXFP4 pages follow
§ Page layout, built with numpy from random `.weight` bytes and `.scale` bytes in 3-252; BFP8_b pages (version 2)
follow § BFP8_b page layout, from random face-row exponents and sign-magnitude bytes, their expected values computed
from the draws in [N, K] coordinates. Never through the converter.

- OUT/model/coded-pack.gguf (version 1), beside the Device Pack.
- Without --only-pack also OUT/coded-variants/<case>.gguf at the mini shape, each opened against
  pack-variants/minor.gguf, and OUT/coded-variants/v2.f32, the expected values of the v2 variant's expert 0 gate.

record["coded"]: path, size, data_offset, layers, experts, page_bytes, version, form, tensors (name, n, k, pages,
source, source_file, offset, size, checksum), expert_regions, variants (file, pack, opens, message; when it opens
also version, form and per-tensor pages; v2 also decode: tensor, file, rows, cols).
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import gguf
import numpy as np

from . import common, pack

V = gguf.GGUFValueType
ARCH = "ttiom-coded"
D = pack.D
SMALL_D = 64 * 1024  # the variants that fail at or before the data offset check
NAME = "coded-pack.gguf"
PAGE = 1088
SEED = 0x636F6465
SEED_V2 = 0x636F6432  # the version 2 variants' draws
MATRICES = ("w1", "w3", "w2")  # gate, up, down: § Coded Pack, Tensor order and names

# § Page layout, Codes: the checkpoint nibble -> the stored nibble.
NIBBLE = np.arange(16, dtype=np.uint8)
NIBBLE[[5, 6, 13, 14, 8]] = [6, 5, 14, 13, 0]


@dataclass
class Tensor:
    name: str
    n: int
    k: int
    source: str
    source_file: int
    payload: bytes
    values: np.ndarray | None = None  # bfp8_b: the expected W [N, K] in fp32


@dataclass
class Build:
    """What write_fixed_d gets; a variant mutates it."""

    keys: dict  # general.name, config strings (config.inference None: absent), layers, count, source.files
    tensors: list[Tensor]
    extra_kvs: dict  # key -> (type, value[, sub_type]): overrides or additions to make_kvs
    d: int = D
    arch: str = ARCH
    version: int = 1
    form: str | None = "mxfp4"  # written by version 2 only; None: left out
    quant: str = "synthetic"  # version 2's ttiom-coded.quant, which no reader checks


def pages(weight: np.ndarray, scale: np.ndarray) -> bytes:
    """§ Page layout of W [N, K] from .weight [N, K/2] (two E2M1 codes a byte) and .scale [N, K/32] (E8M0)."""
    n, half = weight.shape
    rt, ct = n // 32, half // 16
    mapped = NIBBLE[weight & 0x0F] | (NIBBLE[weight >> 4] << 4)
    # Code byte 128f + 8fr + b of tile (tr, tc) = .weight[32tr + 16(f // 2) + fr, 16tc + 8(f % 2) + b].
    codes = mapped.reshape(rt, 2, 16, ct, 2, 8).transpose(0, 3, 1, 4, 2, 5).reshape(rt, ct // 2, 2, 512)
    # Exponent i of tile (tr, tc) = .scale[32tr + i, tc] + 1.
    exps = (scale + 1).astype(np.uint8).reshape(rt, 32, ct).transpose(0, 2, 1).reshape(rt, ct // 2, 2, 32)
    page = np.concatenate([codes[:, :, 0], exps[:, :, 0], exps[:, :, 1], codes[:, :, 1]], axis=-1)
    assert page.shape[-1] == PAGE
    return np.ascontiguousarray(page).tobytes()


def bfp8_pages(n: int, k: int, rng: np.random.Generator) -> tuple[bytes, np.ndarray]:
    """§ BFP8_b page layout of a random W [N, K], and W's values in fp32, computed from the draws.

    Each face row (16 consecutive K values of one output row) draws its exponent e in 117-127 and 16 sign-magnitude
    bytes other than 0x80, one of them with magnitude q >= 64 (as tt-metal's packer writes e, the row's largest).
    """
    exps = rng.integers(117, 128, (n, k // 16), dtype=np.uint8)
    elements = rng.integers(0, 255, (n, k // 16, 16), dtype=np.uint8)
    elements[elements >= 0x80] += 1  # 0-254 onto the 255 bytes other than 0x80
    big = rng.integers(0, 16, (n, k // 16))
    rows, groups = np.indices((n, k // 16))
    elements[rows, groups, big] = (elements[rows, groups, big] & 0x80) | rng.integers(64, 128, (n, k // 16))
    elements = elements.reshape(n, k)
    sign = np.where(elements >> 7, -1.0, 1.0)
    values = sign * (elements & 0x7F) * np.exp2(np.repeat(exps, 16, axis=1).astype(np.float64) - 133)
    rt, ct = n // 32, k // 32
    # Element m = 256f + 16fr + fc of tile (tr, tc) = W[32tr + 16(f // 2) + fr, 32tc + 16(f % 2) + fc].
    tile_elements = elements.reshape(rt, 2, 16, ct, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(rt, ct, 1024)
    # Byte 16f + fr of tile (tr, tc) = the exponent of W[32tr + 16(f // 2) + fr, 32tc + 16(f % 2) + 0...15].
    tile_exps = exps.reshape(rt, 2, 16, ct, 2).transpose(0, 3, 1, 4, 2).reshape(rt, ct, 64)
    page = np.concatenate([tile_exps, tile_elements], axis=-1)  # page tr·Ct + tc
    assert page.shape[-1] == PAGE
    return np.ascontiguousarray(page).tobytes(), values.astype(np.float32)


def make_tensors(shape: dict, rng: np.random.Generator, form: str = "mxfp4") -> list[Tensor]:
    """The experts' matrices in § Tensor order: W [N, K] is gate and up [intermediate, hidden], down the reverse."""
    h, i = shape["hidden"], shape["intermediate"]
    tensors = []
    for layer in range(shape["layers"]):
        for expert in range(shape["experts"]):
            for matrix in MATRICES:
                name = f"layers.{layer}.ffn.experts.{expert}.{matrix}.weight"
                n, k = (h, i) if matrix == "w2" else (i, h)
                if form == "bfp8_b":
                    payload, values = bfp8_pages(n, k, rng)
                    tensors.append(Tensor(name, n, k, name, layer % 2, payload, values))
                    continue
                weight = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
                scale = rng.integers(3, 253, (n, k // 32), dtype=np.uint8)
                source = f"{name},{name.removesuffix('.weight')}.scale"
                tensors.append(Tensor(name, n, k, source, layer % 2, pages(weight, scale)))
    return tensors


def page_count(t: Tensor, form: str) -> int:
    return t.n * t.k // (1024 if form == "bfp8_b" else 2048)


def pack_keys(path: Path) -> dict:
    """The same-model keys of the Device Pack at path (§ Coded Pack, Keys) and its source.files; None: absent."""
    reader = gguf.GGUFReader(path)

    def kv(key: str):
        field = reader.get_field(key)
        return None if field is None else field.contents()

    return {
        "general.name": kv("general.name"),
        "config.hf": kv(f"{pack.ARCH}.config.hf"),
        "config.inference": kv(f"{pack.ARCH}.config.inference"),
        "expert.layers": kv(f"{pack.ARCH}.expert.layers"),
        "expert.count": kv(f"{pack.ARCH}.expert.count"),
        "source.files": kv(f"{pack.ARCH}.source.files"),
    }


def make_kvs(build: Build) -> list[tuple]:
    """The keys before header_pad (general.architecture and .alignment come from write_fixed_d): version 1's 13,
    version 2 adds form and quant after converter; config.inference only when keys has it."""
    k, t = build.keys, build.tensors
    v2 = {}
    if build.version >= 2:
        if build.form is not None:
            v2[f"{ARCH}.form"] = (V.STRING, build.form)
        v2[f"{ARCH}.quant"] = (V.STRING, build.quant)
    inference = {} if k["config.inference"] is None else {f"{ARCH}.config.inference": (V.STRING, k["config.inference"])}
    kvs = {
        "general.name": (V.STRING, k["general.name"]),
        f"{ARCH}.version_major": (V.UINT32, build.version),
        f"{ARCH}.version_minor": (V.UINT32, 0),
        f"{ARCH}.converter": (V.STRING, "ttiom-convert 0.0.0+gsynthetic"),
        **v2,
        f"{ARCH}.config.hf": (V.STRING, k["config.hf"]),
        **inference,
        f"{ARCH}.expert.layers": (V.UINT32, k["expert.layers"]),
        f"{ARCH}.expert.count": (V.UINT32, k["expert.count"]),
        f"{ARCH}.source.files": (V.ARRAY, k["source.files"], V.STRING),
        f"{ARCH}.tensor.shape": (V.ARRAY, [v for x in t for v in (x.n, x.k)], V.UINT32),
        f"{ARCH}.tensor.source": (V.ARRAY, [x.source for x in t], V.STRING),
        f"{ARCH}.tensor.source_file": (V.ARRAY, [x.source_file for x in t], V.UINT16),
        f"{ARCH}.tensor.checksum": (V.ARRAY, [0] * (2 * len(t)), V.UINT64),
    }
    kvs.update(build.extra_kvs)
    return [(key, *value) for key, value in kvs.items()]


def write_build(build: Build, path: Path, out: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = [(x.name, gguf.GGMLQuantizationType.I8, [PAGE, len(x.payload) // PAGE], x.payload) for x in build.tensors]
    return common.write_fixed_d(path, build.arch, build.d, make_kvs(build), tensors, f"{ARCH}.tensor.checksum", out=out)


def tensor_records(build: Build, described: dict, path: Path) -> list[dict]:
    """record["coded"]["tensors"] of a written build: per tensor its keys and its payload as gguf-py reads it."""
    tensors = []
    for x, t in zip(build.tensors, described["tensors"], strict=True):
        if x.name != t["name"]:
            raise ValueError(f"{path}: tensor {t['name']} where {x.name} was written")
        tensors.append(
            {
                "name": x.name,
                "n": x.n,
                "k": x.k,
                "pages": page_count(x, build.form),
                "source": x.source,
                "source_file": x.source_file,
                "offset": t["offset"],
                "size": t["size"],
                "checksum": t["checksum"],
            }
        )
    return tensors


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    shape = {"layers": args.layers, "experts": args.experts, "hidden": args.hidden, "intermediate": args.intermediate}
    keys = pack_keys(out / "model" / "device-pack.gguf")
    build = Build(keys, make_tensors(shape, np.random.default_rng(SEED)), {})
    path = out / "model" / NAME
    described = write_build(build, path, out)

    tensors = tensor_records(build, described, path)
    experts = shape["experts"]
    regions = []
    for layer in range(shape["layers"]):
        for expert in range(experts):
            gate, _, down = tensors[3 * (layer * experts + expert) : 3 * (layer * experts + expert) + 3]
            regions.append(
                {
                    "layer": layer,
                    "expert": expert,
                    "offset": gate["offset"],
                    "size": down["offset"] + down["size"] - gate["offset"],
                }
            )
    record["coded"] = {
        "path": described["file"],
        "size": described["size"],
        "data_offset": described["data_offset"],
        "layers": shape["layers"],
        "experts": experts,
        "page_bytes": PAGE,
        "version": build.version,
        "form": build.form,
        "tensors": tensors,
        "expert_regions": regions,
        "variants": {} if args.only_pack else write_variants(out),
    }


# Variants: each breaks one rule of CodedPack::open on a fresh mini build, opened against the mini Device Pack.


@dataclass
class Variant:
    mutate: Callable[[Build], None]
    message: str  # a substring of the LoadError; empty if the file opens
    after: Callable[[Path], None] | None = None
    shape: dict | None = None  # pack.MINI unless given
    version: int = 1
    form: str = "mxfp4"  # the pages'; a mutation may change the key's value
    seed: int = SEED + 1


def write_variant_set(
    out: Path, directory: str, pack_file: str, cases: dict[str, Variant], shape: dict
) -> tuple[dict, dict[str, Build]]:
    """Each case's file at OUT/<directory>/<case>.gguf, opened against OUT/<pack_file>: its record entry, and the
    builds by case."""
    keys = pack_keys(out / pack_file)
    results, builds = {}, {}
    for case, variant in cases.items():
        tensors = make_tensors(variant.shape or shape, np.random.default_rng(variant.seed), variant.form)
        build = Build(dict(keys), tensors, {}, version=variant.version, form=variant.form)
        variant.mutate(build)
        path = out / directory / f"{case}.gguf"
        described = write_build(build, path, out)
        if variant.after:
            variant.after(path)
        results[case] = {
            "file": path.relative_to(out).as_posix(),
            "pack": pack_file,
            "opens": not variant.message,
            "message": variant.message,
        }
        if not variant.message:
            results[case] |= {
                "version": build.version,
                "form": build.form,
                "pages": [t["pages"] for t in tensor_records(build, described, path)],
            }
        builds[case] = build
    return results, builds


def write_variants(out: Path) -> dict:
    results, builds = write_variant_set(out, "coded-variants", "pack-variants/minor.gguf", variants(), pack.MINI)
    gate = builds["v2"].tensors[0]
    decode = out / "coded-variants" / "v2.f32"
    decode.write_bytes(gate.values.astype("<f4").tobytes())
    results["v2"]["decode"] = {
        "tensor": gate.name,
        "file": decode.relative_to(out).as_posix(),
        "rows": gate.n,
        "cols": gate.k,
    }
    return results


def _small(mutate: Callable[[Build], None]) -> Callable[[Build], None]:
    def small(build: Build) -> None:
        build.d = SMALL_D
        mutate(build)

    return small


def _minor(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.version_minor"] = (V.UINT32, 3)
    build.extra_kvs[f"{ARCH}.future"] = (V.STRING, "a key this reader does not know")


def _arch(build: Build) -> None:
    build.arch = pack.ARCH


def _major(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.version_major"] = (V.UINT32, 3)


def _no_form(build: Build) -> None:
    build.form = None


def _form(build: Build) -> None:
    build.form = "fp4x"


def _no_inference(build: Build) -> None:
    build.keys["config.inference"] = None


def _layers(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.expert.layers"] = (V.UINT32, build.keys["expert.layers"] + 1)


def _experts(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.expert.count"] = (V.UINT32, build.keys["expert.count"] + 1)


def _order(build: Build) -> None:
    build.tensors[0], build.tensors[1] = build.tensors[1], build.tensors[0]


def _size(build: Build) -> None:
    """tensor.shape [N, K + 64] for expert 1's up, whose pages stay those of [N, K]."""
    i = next(i for i, x in enumerate(build.tensors) if x.name == "layers.0.ffn.experts.1.w3.weight")
    build.tensors[i] = replace(build.tensors[i], k=build.tensors[i].k + 64)


def _length(build: Build) -> None:
    build.extra_kvs[f"{ARCH}.tensor.source_file"] = (V.ARRAY, [x.source_file for x in build.tensors[:-1]], V.UINT16)


def variants() -> dict[str, Variant]:
    """Acceptance item 2: case -> mutation and the item the error names."""
    return {
        "minor": Variant(_minor, ""),
        "arch": Variant(_small(_arch), "general.architecture"),
        "major": Variant(_small(_major), f"{ARCH}.version_major: 3, this reader knows 1–2"),
        "layers": Variant(_small(_layers), f"{ARCH}.expert.layers"),
        "experts": Variant(_small(_experts), f"{ARCH}.expert.count"),
        # Hidden 512: matrices of 64 pages, whole 4096-byte blocks, so the tensor offsets stay valid at alignment 32.
        "alignment": Variant(
            _small(lambda b: None),
            "general.alignment",
            after=pack._set_alignment_32,
            shape={**pack.MINI, "hidden": 512},
        ),
        "offset": Variant(_small(lambda b: None), str(D)),
        "order": Variant(_order, "layers.0.ffn.experts.0.w1.weight"),
        "size": Variant(_size, "layers.0.ffn.experts.1.w3.weight"),
        "length": Variant(_length, f"{ARCH}.tensor.source_file"),
        # Version 2: a BFP8_b file that opens (gate [256, 512], 128 pages), then the form and config.inference rules.
        "v2": Variant(lambda b: None, "", shape={**pack.MINI, "hidden": 512}, version=2, form="bfp8_b", seed=SEED_V2),
        "v2_no_form": Variant(_small(_no_form), f"{ARCH}.form", version=2, seed=SEED_V2),
        "v2_form": Variant(_small(_form), f"{ARCH}.form", version=2, seed=SEED_V2),
        "v2_inference": Variant(_small(_no_inference), f"{ARCH}.config.inference: missing", version=2, seed=SEED_V2),
    }
