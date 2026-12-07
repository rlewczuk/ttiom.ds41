# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack writer's versions and forms: DeepSeek's version 1 pinned byte for byte (its sha256 recorded before
version 2 existed), and version 2's keys, page counts and refusals on stub rules."""

import dataclasses
import hashlib

import numpy as np
import pytest
import torch

from ttiom.convert import coded, rtn, tiles, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.plan import PACK_D, PlanError
from ttiom.convert.rules import FileRole
from ttiom.convert.testing import write_hollow_header
from ttiom.deepseek.convert import sources as ds_sources
from ttiom.deepseek.convert.rules import RULES as DS_RULES

CONV = "ttiom-convert 0.0.0+gfixture"
# DeepSeek's mini coded-pack.gguf (coded_base's sources, CONV, a hollow header), recorded at da614605, before the
# writer knew version 2. A real header gives 6305372871c0feee038d2ba368102585bce6743eb61da6301207c5c26ba4f01c.
DEEPSEEK_V1_SHA256 = "ca51ec25825b2352b9a618c17700b4527b6658cc64e012d577da00a7eca656b6"
DEEPSEEK_V1_BYTES = 17_661_952


@pytest.fixture
def hollow(monkeypatch):
    monkeypatch.setattr(ttgguf, "write_header", write_hollow_header)


def _write(path, rules, src, p, form="mxfp4"):
    coded.write_header(path, p)
    digests = {e.name: coded.write_tensor(path, e, rules, src, form) for e in p.entries}
    coded.patch_checksums(path, p, digests)
    return path


def test_deepseeks_version_1_coded_pack_is_byte_identical(coded_base, tmp_path, hollow):
    src = ds_sources.load(coded_base / "checkpoint", coded_base / "ista")
    p = coded.make_plan(DS_RULES, src, conv=CONV)
    path = _write(tmp_path / "coded-pack.gguf", DS_RULES, src, p)
    assert path.stat().st_size == DEEPSEEK_V1_BYTES
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DEEPSEEK_V1_SHA256


# make_plan on stub rules: the version from the role's FileRole, the keys, P per form, the refusals.


class _Checkpoint:
    files = ["a.safetensors", "b.safetensors"]

    def text(self, name: str) -> str:
        return f"{{{name}}}"


@dataclasses.dataclass
class _Src:
    checkpoint: _Checkpoint = dataclasses.field(default_factory=_Checkpoint)
    shape: dict = dataclasses.field(default_factory=lambda: {"layers": 1, "experts": 1})


@dataclasses.dataclass
class _Rules:
    files: tuple
    shapes: tuple = ((64, 128), (64, 128), (128, 64))
    manifest_name: str = "Stub-1"
    config_keys: dict = dataclasses.field(default_factory=lambda: {"config.hf": "config.json"})

    def coded_tensors(self, src):
        return [
            {"name": f"layers.0.ffn.experts.0.{w}.weight", "shape": s, "sources": (f"src.{w}",), "source_file": 1}
            for w, s in zip(("w1", "w3", "w2"), self.shapes, strict=True)
        ]

    def coded_quant(self, src, form):
        return f"quant of {form}"


V1 = FileRole("coded-pack.gguf", "coded-pack", "ttiom-coded", 1, PACK_D)
V2 = FileRole("coded-pack.gguf", "coded-pack", "ttiom-coded", 2, PACK_D)
V2_BFP8 = FileRole("coded-pack-bfp8.gguf", "coded-pack-bfp8", "ttiom-coded", 2, PACK_D, optional=True)


def _keys(p) -> dict:
    return {k: v for k, _, v, *_ in p.kvs}


def test_forms_name_their_file_and_role():
    assert coded.FORMS == {
        "mxfp4": ("coded-pack.gguf", "coded-pack"),
        "bfp8_b": ("coded-pack-bfp8.gguf", "coded-pack-bfp8"),
    }


def test_a_version_1_role_gives_todays_keys_and_mxfp4_pages():
    p = coded.make_plan(_Rules((V1,)), _Src(), conv=CONV)
    assert [k for k, *_ in p.kvs][:5] == [
        "general.name",
        "ttiom-coded.version_major",
        "ttiom-coded.version_minor",
        "ttiom-coded.converter",
        "ttiom-coded.config.hf",
    ]
    assert (_keys(p)["ttiom-coded.version_major"], p.form) == (1, "mxfp4")
    assert [e.ne for e in p.entries] == [(1088, 4), (1088, 4), (1088, 4)]


@pytest.mark.parametrize("form, file, pages", [("mxfp4", "coded-pack.gguf", 4), ("bfp8_b", "coded-pack-bfp8.gguf", 8)])
def test_a_version_2_role_adds_form_and_quant_after_the_converter(form, file, pages):
    p = coded.make_plan(_Rules((V2, V2_BFP8)), _Src(), conv=CONV, form=form)
    assert [k for k, *_ in p.kvs][:7] == [
        "general.name",
        "ttiom-coded.version_major",
        "ttiom-coded.version_minor",
        "ttiom-coded.converter",
        "ttiom-coded.form",
        "ttiom-coded.quant",
        "ttiom-coded.config.hf",
    ]
    keys = _keys(p)
    assert (keys["ttiom-coded.version_major"], keys["ttiom-coded.version_minor"]) == (2, 0)
    assert (keys["ttiom-coded.form"], keys["ttiom-coded.quant"], p.form) == (form, f"quant of {form}", form)
    assert [e.ne for e in p.entries] == [(1088, pages)] * 3
    assert [e.bytes for e in p.entries] == [1088 * pages] * 3


@pytest.mark.parametrize(
    "files, form, shapes, match",
    [
        ((V1,), "bfp8_b", None, "coded-pack-bfp8.gguf.*for bfp8_b"),  # no such role
        ((V1, dataclasses.replace(V2_BFP8, major=1)), "bfp8_b", None, "version 1 of the coded-pack-bfp8 role"),
        ((V2,), "int4", None, "int4: no Coded Pack form"),
        ((V2,), "mxfp4", ((64, 96), (64, 128), (128, 64)), r"w1\.weight: W \[64, 96\]: .*K of 64"),
        ((V2, V2_BFP8), "bfp8_b", ((48, 128), (64, 128), (128, 64)), r"w1\.weight: W \[48, 128\]: N .* of 32"),
    ],
)
def test_make_plan_refuses_naming_the_role_or_matrix(files, form, shapes, match):
    rules = _Rules(files) if shapes is None else _Rules(files, shapes)
    with pytest.raises(PlanError, match=match):
        coded.make_plan(rules, _Src(), conv=CONV, form=form)


def test_page_count_per_form():
    assert coded.page_count("mxfp4", 512, 2048) == 512
    assert coded.page_count("bfp8_b", 512, 2048) == 1024
    assert coded.page_count("bfp8_b", 32, 96) == 3
    with pytest.raises(ValueError, match="K of 64"):
        coded.page_count("mxfp4", 32, 96)


def test_bfp8_pages_are_the_tiles_in_tile_row_order():
    w = (torch.randn(64, 96, generator=torch.Generator().manual_seed(2)) * 0.05).bfloat16()
    bits = w.view(torch.int16).numpy().view(np.uint16)
    pages = coded.bfp8_pages(bits, "m")
    assert pages.shape == (6, 1088) and pages.dtype == np.uint8
    # page tr·Ct + tc decodes to W's tile (tr, tc)
    values = tiles.from_bfp8(pages)
    for tr in range(2):
        for tc in range(3):
            tile = w.float()[32 * tr : 32 * tr + 32, 32 * tc : 32 * tc + 32]
            want = rtn.decode_bfp8(*rtn.bfp8(tile)).reshape(32, 32)
            assert torch.equal(torch.from_numpy(values[3 * tr + tc]), want)
    assert np.array_equal(coded.bfp8_pages(w.float().numpy(), "m"), pages)
    with pytest.raises(ValueError, match="m: W \\[64, 80\\]"):
        coded.bfp8_pages(bits[:, :80], "m")


# verify._open_coded on header-only hollow files of stub plans.


def _header(tmp_path, p, edit=None, name="c.gguf") -> verify._Gguf:
    kvs = [kv for kv in p.kvs]
    if edit is not None:
        kvs = edit(kvs)
    coded.write_header(tmp_path / name, dataclasses.replace(p, kvs=kvs))
    return verify._Gguf(tmp_path, name)


def _v2(form="mxfp4"):
    return coded.make_plan(_Rules((V2, V2_BFP8)), _Src(), conv=CONV, form=form)


def _drop(key):
    return lambda kvs: [kv for kv in kvs if kv[0] != key]


def _set(key, value):
    return lambda kvs: [(k, t, value, *rest) if k == key else (k, t, v, *rest) for k, t, v, *rest in kvs]


@pytest.mark.parametrize("form", ["mxfp4", "bfp8_b"])
def test_open_coded_reads_version_2_of_each_form(tmp_path, hollow, form):
    tensors = verify._open_coded(_header(tmp_path, _v2(form)), (1, 2), form)
    pages = 4 if form == "mxfp4" else 8
    assert [(t.shape, t.size) for t in tensors] == [((64, 128), 1088 * pages)] * 2 + [((128, 64), 1088 * pages)]


def test_open_coded_reads_version_1_as_mxfp4_only(tmp_path, hollow):
    p = coded.make_plan(_Rules((V1,)), _Src(), conv=CONV)
    assert len(verify._open_coded(_header(tmp_path, p), (1, 2), "mxfp4")) == 3
    with pytest.raises(verify.VerifyError, match="version 1 holds mxfp4 pages, but its role holds bfp8_b"):
        verify._open_coded(_header(tmp_path, p, name="d.gguf"), (1, 2), "bfp8_b")


@pytest.mark.parametrize(
    "form, edit, role_form, match",
    [
        ("mxfp4", _drop("ttiom-coded.form"), "mxfp4", "key 'ttiom-coded.form': missing"),
        ("mxfp4", _set("ttiom-coded.form", "int4"), "mxfp4", "ttiom-coded.form: 'int4', no form this reader knows"),
        ("bfp8_b", None, "mxfp4", "ttiom-coded.form: bfp8_b, but its role holds mxfp4"),
        ("mxfp4", None, "bfp8_b", "ttiom-coded.form: mxfp4, but its role holds bfp8_b"),
        ("mxfp4", _drop("ttiom-coded.quant"), "mxfp4", "key 'ttiom-coded.quant': missing"),
        (
            "mxfp4",
            _set("ttiom-coded.tensor.shape", [64, 64, 64, 128, 128, 64]),
            "mxfp4",
            r"layers\.0\.ffn\.experts\.0\.w1\.weight.*ne \[1088, 4\].*\{64, 64\} gives I8 with ne \[1088, 2\] in mxfp4",
        ),
        (
            "bfp8_b",
            _set("ttiom-coded.tensor.shape", [64, 128, 64, 128, 128, 32]),
            "bfp8_b",
            r"w2\.weight.*\{128, 32\} gives I8 with ne \[1088, 4\] in bfp8_b",
        ),
    ],
)
def test_open_coded_refuses_a_bad_version_2_naming_key_and_value(tmp_path, hollow, form, edit, role_form, match):
    g = _header(tmp_path, _v2(form), edit)
    with pytest.raises(verify.VerifyError, match=match):
        verify._open_coded(g, (1, 2), role_form)
