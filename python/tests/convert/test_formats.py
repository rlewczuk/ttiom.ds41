# SPDX-License-Identifier: Apache-2.0
"""The shared plan and Pack writer driven by a rules object's values (docs/MODELS.md § 6.4): a class's own stored
format (bfp8_b, version 3; --dense-bf16 back to bf16 and version 2), stored name and shape, a part folded into another
tensor's sources, and ModelRules.stored's transformed values. A stub Model on a 3-tensor checkpoint; the Qwen mini
build (tests/qwen4/convert/test_build.py) runs the same through build, verify and resume."""

import json
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from ttiom.convert import pack, plan, rtn, tiles
from ttiom.convert.plan import Format, Orientation, PlanError
from ttiom.convert.rules import PACK, PART, FileRole, TensorClass
from ttiom.convert.sources import Checkpoint

KN, NK = Orientation.kn, Orientation.nk


def _write(root: Path) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(5)
    t = {
        "a.weight": torch.randn(64, 96, generator=g).bfloat16(),  # [N, K] stored kn bfp8_b
        "b.weight": torch.randn(32, 64, generator=g).bfloat16(),  # transformed: rows reversed, then the part's rows
        "b.extra": torch.randn(4, 64, generator=g).bfloat16(),
        "embed.weight": torch.randn(16, 64, generator=g).bfloat16(),
    }
    root.mkdir()
    save_file(t, root / "model.safetensors")
    index = {"weight_map": dict.fromkeys(t, "model.safetensors")}
    (root / Checkpoint.INDEX).write_text(json.dumps(index))
    (root / "config.json").write_text("{}")
    return t


class Rules:
    """A stub Model: a is bfp8_b, b.weight + b.extra is stored as layers.0.merged by `stored`."""

    model_type, manifest_name = "stub_formats", "Stub-Formats"
    config_keys, pack_tail = {}, ("embed.weight",)
    files = (FileRole("device-pack.gguf", "device-pack", "ttiom-pack", 3, plan.PACK_D, oldest=2),)

    def classify(self, src, name):
        if name == "a.weight":
            return TensorClass(PACK, KN, layer=0, dtype="BF16", format=Format.bfp8_b, name="layers.0.a.weight")
        if name == "b.weight":
            return TensorClass(PACK, NK, layer=0, dtype="BF16", name="layers.0.merged", shape=(36, 64))
        if name == "b.extra":
            return TensorClass(PART, dtype="BF16", into="b.weight")
        return TensorClass(PACK, NK, row_major=True, dtype="BF16")

    def check_classes(self, src, classes):
        pass

    def tokenizer_keys(self, src):
        return []

    def stored(self, src, entry):
        if entry.name != "layers.0.merged":
            return None
        b, extra = (torch.from_numpy(src.checkpoint.read(n).view(np.int16)).view(torch.bfloat16) for n in entry.sources)
        return torch.cat([b.flip(0), extra]).float().numpy()

    def copies(self, src, profile):
        return ()


RULES = Rules()


@pytest.fixture(scope="module")
def stub(tmp_path_factory):
    root = tmp_path_factory.mktemp("formats") / "checkpoint"
    tensors = _write(root)
    src = types.SimpleNamespace(checkpoint=Checkpoint(root), shape={"layers": 1, "experts": 0}, hashed=dict)
    return src, tensors


def _payload(e, src) -> np.ndarray:
    return np.concatenate(list(pack.payload(e, src.checkpoint, stored=RULES.stored(src, e))))


def test_a_class_format_name_shape_and_part_make_the_entries(stub):
    src, _ = stub
    p = plan.make_plan(RULES, src)
    a, merged, embed = p.pack
    assert [e.name for e in p.pack] == ["layers.0.a.weight", "layers.0.merged", "embed.weight"]
    assert (a.format, a.shape, a.ne, a.bytes) == (Format.bfp8_b, (1, 96, 64), (1088, 6), 6 * 1088)
    assert (merged.format, merged.shape, merged.sources) == (Format.bf16, (1, 36, 64), ("b.weight", "b.extra"))
    assert merged.padded_shape == (1, 64, 64) and merged.bytes == 4 * 2048
    kvs = {k: v for k, _, v, *_ in p.pack_kvs}
    assert kvs["ttiom-pack.version_major"] == 3
    assert list(kvs["ttiom-pack.tensor.format"]) == [2, 0, 0]


def test_dense_bf16_stores_bfp8_b_as_bf16_in_a_version_2_pack_of_another_hash(stub):
    src, _ = stub
    mix, dense = plan.make_plan(RULES, src), plan.make_plan(RULES, src, dense_bf16=True)
    assert [e.format for e in dense.pack] == [Format.bf16] * 3
    assert dense.pack[0].bytes == 6 * 2048
    assert {k: v for k, _, v, *_ in dense.pack_kvs}["ttiom-pack.version_major"] == 2
    assert plan.plan_hash(mix, src) != plan.plan_hash(dense, src)


def test_a_bfp8_b_payload_is_the_host_packers_tiles_of_the_stored_matrix(stub):
    src, tensors = stub
    a = plan.make_plan(RULES, src).pack[0]
    got = _payload(a, src).reshape(-1, tiles.BFP8_TILE_BYTES)
    stored_kn = tensors["a.weight"].float().numpy().T  # [K, N]
    assert np.array_equal(got, tiles.to_bfp8(tiles.to_tiles(stored_kn), a.name))
    values = tiles.from_tiles(tiles.from_bfp8(got), (96, 64))[0]
    # blocks of 16 along the stored rows: along N
    assert np.array_equal(values, rtn.fake(torch.from_numpy(stored_kn.copy()), "bfp8").numpy())


def test_the_rules_values_are_stored_and_a_part_is_a_source(stub):
    src, tensors = stub
    merged = plan.make_plan(RULES, src).pack[1]
    got = _payload(merged, src).view("<u2").reshape(-1, 1024)
    want = torch.cat([tensors["b.weight"].flip(0), tensors["b.extra"]]).view(torch.int16).numpy().view(np.uint16)
    assert np.array_equal(tiles.from_tiles(tiles.from_faces(got), (36, 64))[0], want)


def test_stored_values_of_the_wrong_shape_or_inexact_in_bf16_are_refused(stub):
    src, _ = stub
    merged = plan.make_plan(RULES, src).pack[1]
    with pytest.raises(ValueError, match=r"layers\.0\.merged: the rules' values \[32, 64\]"):
        list(pack.payload(merged, src.checkpoint, stored=np.zeros((32, 64), np.float32)))
    odd = np.zeros((36, 64), np.float32)
    odd[3, 5] = 1 + 2**-10
    with pytest.raises(ValueError, match=r"layers\.0\.merged: a value not exact in bf16 at stored \(b, r, c\)"):
        list(pack.payload(merged, src.checkpoint, stored=odd))


def test_a_part_of_no_pack_weight_and_two_tensors_of_one_stored_name_are_refused(stub, monkeypatch):
    src, _ = stub
    monkeypatch.setattr(Rules, "classify", lambda self, s, n: TensorClass(PART, into="nope.weight"))
    with pytest.raises(PlanError, match="a part of nope.weight, which is no Pack weight"):
        plan.make_plan(RULES, src)
    same = TensorClass(PACK, NK, layer=0, name="layers.0.x")
    monkeypatch.setattr(Rules, "classify", lambda self, s, n: same)
    with pytest.raises(PlanError, match="stored as layers.0.x, as .* is"):
        plan.make_plan(RULES, src)


def test_bfp8_b_row_major_is_refused(stub, monkeypatch):
    src, _ = stub
    monkeypatch.setattr(Rules, "classify", lambda self, s, n: TensorClass(PACK, NK, True, format=Format.bfp8_b))
    with pytest.raises(PlanError, match="bfp8_b is tiled only"):
        plan.make_plan(RULES, src)
