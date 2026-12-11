# SPDX-License-Identifier: Apache-2.0
"""The mini Qwen Model Directory with both version 2 Coded Packs (docs/formats.md § Coded Pack), for CodedPack and
ModelDir with Qwen's roles, and the 8-bit run's host and device tests.

Runs after the QWEN4 part: hard-links its converter-written device-pack.gguf, engram.gguf and usage-profile.shipped,
and builds beside them,
at its mini shape, coded-pack.gguf (form mxfp4) and coded-pack-bfp8.gguf (form bfp8_b) as fixtures/coded.py does,
from numpy draws, never through the converter. The packs take the Qwen Pack's keys (it has no config.inference).

- OUT/qwen4-coded/: manifest.json [1, 3] (the Pack's, the Engram File's and the Usage Profile's entries copied from
  qwen4-model's, the packs' entries [2, 0] with the Pack's sources) and the five files.
- OUT/qwen4-coded-no-bfp8/: the same without the BFP8_b pack, manifest [1, 2].
- OUT/qwen4-coded-swapped/: each pack under the other's name; each entry keeps its name's role, format, version and
  coverage, with the other pack's size, checksum and sources, so ModelDir reaches the role-to-form check.
- OUT/qwen4-coded-bfp8.f32: every BFP8_b matrix's expected values (fp32 LE, [N, K] each, in tensor order), from the
  draws.
- OUT/qwen4-coded-variants/inference.gguf: a version 2 file with config.inference, against the Qwen Pack.

record["qwen4_coded"]: dir, no_bfp8_dir, swapped_dir, shape, packs (per file name: version, form, tensors as
record["coded"]'s), bfp8_decode, variants (as record["coded"]["variants"]).
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from . import coded, common

SEED_MXFP4 = 0x71636D78
SEED_BFP8 = 0x71636238
SEED_VARIANTS = 0x71637661
BFP8_NAME = "coded-pack-bfp8.gguf"
CREATED = "2026-01-01T00:00:00Z"


def _entry(path: Path, name: str, role: str, sources: list) -> dict:
    return {
        "name": name,
        "role": role,
        "format": coded.ARCH,
        "version": [2, 0],
        "size": path.stat().st_size,
        "checksum": common.cs_file(path, 0, coded.D).hex(),
        "covers": "header",
        "header_bytes": coded.D,
        "sources": sources,
    }


def _write_dir(directory: Path, base: dict, entries: list[dict], links: dict[str, Path], version: list[int]) -> None:
    directory.mkdir()
    for name, target in links.items():
        (directory / name).hardlink_to(target)
    manifest = {**base, "version": version, "created": CREATED, "files": entries}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    q = record["qwen4"]
    model = out / q["dir"]
    shape = q["shape"]
    keys = coded.pack_keys(model / "device-pack.gguf")
    base = json.loads((model / "manifest.json").read_text())
    by_name = {e["name"]: e for e in base["files"]}
    linked = ("device-pack.gguf", "engram.gguf", "usage-profile.shipped")
    fixed = [copy.deepcopy(by_name[name]) for name in linked]
    sources = copy.deepcopy(by_name["device-pack.gguf"]["sources"])

    d = out / "qwen4-coded"
    d.mkdir()
    for name in linked:
        (d / name).hardlink_to(model / name)
    packs, entries, builds = {}, {}, {}
    for name, role, form, seed in (
        (coded.NAME, "coded-pack", "mxfp4", SEED_MXFP4),
        (BFP8_NAME, "coded-pack-bfp8", "bfp8_b", SEED_BFP8),
    ):
        tensors = coded.make_tensors(shape, np.random.default_rng(seed), form)
        build = coded.Build(
            keys, tensors, {}, version=2, form=form, quant="rtn bfp8" if form == "bfp8_b" else "synthetic"
        )
        described = coded.write_build(build, d / name, out)
        packs[name] = {"version": 2, "form": form, "tensors": coded.tensor_records(build, described, d / name)}
        entries[name] = _entry(d / name, name, role, sources)
        builds[name] = build
    manifest = {
        **base,
        "version": [1, 3],
        "created": CREATED,
        "files": [*fixed, entries[coded.NAME], entries[BFP8_NAME]],
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    decode = out / "qwen4-coded-bfp8.f32"
    decode.write_bytes(b"".join(t.values.astype("<f4").tobytes() for t in builds[BFP8_NAME].tensors))

    files = {name: d / name for name in (*linked, coded.NAME)}
    no_bfp8 = out / "qwen4-coded-no-bfp8"
    _write_dir(no_bfp8, base, [*fixed, entries[coded.NAME]], files, [1, 2])

    swapped = out / "qwen4-coded-swapped"
    crossed = []
    for name, other in ((coded.NAME, BFP8_NAME), (BFP8_NAME, coded.NAME)):
        e = dict(entries[name])
        e |= {k: entries[other][k] for k in ("size", "checksum", "sources")}
        crossed.append(e)
    swapped_files = {**files, coded.NAME: d / BFP8_NAME, BFP8_NAME: d / coded.NAME}
    _write_dir(swapped, base, [*fixed, *crossed], swapped_files, [1, 3])

    variants, _ = coded.write_variant_set(
        out,
        "qwen4-coded-variants",
        f"{q['dir']}/device-pack.gguf",
        {
            "inference": coded.Variant(
                _with_inference, f"{coded.ARCH}.config.inference: present", version=2, seed=SEED_VARIANTS
            )
        },
        shape,
    )
    record["qwen4_coded"] = {
        "dir": d.relative_to(out).as_posix(),
        "no_bfp8_dir": no_bfp8.relative_to(out).as_posix(),
        "swapped_dir": swapped.relative_to(out).as_posix(),
        "shape": shape,
        "packs": packs,
        "bfp8_decode": decode.relative_to(out).as_posix(),
        "variants": variants,
    }


def _with_inference(build: coded.Build) -> None:
    build.d = coded.SMALL_D
    build.keys["config.inference"] = "{}"
