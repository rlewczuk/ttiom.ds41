# SPDX-License-Identifier: Apache-2.0
"""decoded_checkpoint.py on the mini Qwen checkpoint and its two Coded Packs (a hollow build, then the
coded-pack-bfp8 step, as test_coded_bfp8.py): the expert tensors hold the tests' decoders' values in bf16, every other
byte and file is the checkpoint's, and a value not exact in bf16 is refused."""

import json
import os

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from ttiom.convert import build, coded_bfp8, step
from ttiom.convert import gguf as ttgguf
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import testing

from ...convert import checks, coded_decode, forked
from . import decoded_checkpoint as dc

S = testing.DEFAULT_SHAPE
EXPERT_SHARD = "model-00002-of-00002.safetensors"  # every layer's tensors
OTHER_SHARD = "model-00001-of-00002.safetensors"

forkserver_workers = forked.forkserver_workers("ttiom.convert.build", "ttiom.qwen4.convert.rules")


@pytest.fixture(scope="module", autouse=True)
def hollow():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttgguf, "write_header", write_hollow_header)
        mp.setattr(build, "fallocate", lambda path, size: None)
        mp.setattr(step, "fallocate", lambda path, size: None)
        yield


# ~2.5 MiB: the mini checkpoint, its hollow Model Directory with both packs, once for the module.
@pytest.fixture(scope="module")
def model(tmp_path_factory):
    root = tmp_path_factory.mktemp("decoded")
    checkpoint, model = root / "checkpoint", root / "model"
    testing.write_mini_checkpoint(checkpoint)
    stats = testing.write_expert_stats(root / "expert-stats")
    with testing.pinned(checkpoint):
        profile = testing.write_mini_profile(root / "usage-profile.shipped")
        build.build(checkpoint, model, 2, False, dirs={"expert-stats": stats}, profile=profile)
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    return checkpoint, model


def _pages(pack, name: str) -> np.ndarray:
    with checks.gguf_reader(pack) as r:
        (pages,) = [np.array(t.data).view(np.uint8) for t in r.tensors if t.name == name]
    return pages


@pytest.mark.parametrize(
    ("file", "decode"),
    [("coded-pack.gguf", coded_decode.to_values), ("coded-pack-bfp8.gguf", coded_decode.bfp8_to_values)],
)
def test_the_experts_hold_the_packs_decoded_values_and_all_else_is_the_checkpoints(model, tmp_path, file, decode):
    checkpoint, model_dir = model
    out = tmp_path / "out"
    record = dc.decode(model_dir / file, checkpoint, out, jobs=2)
    assert json.loads((out / "decoded.json").read_text()) == record
    assert record["form"] == {"coded-pack.gguf": "mxfp4", "coded-pack-bfp8.gguf": "bfp8_b"}[file]

    got, src = load_file(out / EXPERT_SHARD), load_file(checkpoint / EXPERT_SHARD)
    assert sorted(got) == sorted(src)
    i = S.intermediate
    for layer in range(S.layers):
        p = f"{testing.PREFIX}layers.{layer}.mlp.experts."
        for e in range(S.experts):
            parts = (("gate_up_proj", "w1", slice(0, i)), ("gate_up_proj", "w3", slice(i, 2 * i)))
            for kind, w, rows in (*parts, ("down_proj", "w2", slice(None))):
                name = f"layers.{layer}.ffn.experts.{e}.{w}.weight"
                want = got[p + kind][e, rows]
                values = decode(_pages(model_dir / file, name), *want.shape)
                expect = torch.from_numpy(values).bfloat16()
                assert torch.equal(want.float(), expect.float()), name
                assert torch.equal(expect.float(), torch.from_numpy(values)), name  # exact in bf16
    # every byte outside the expert tensors, the header included, is the checkpoint's
    start, header = dc.read_header(checkpoint / EXPERT_SHARD)
    a, b = (checkpoint / EXPERT_SHARD).read_bytes(), (out / EXPERT_SHARD).read_bytes()
    assert len(a) == len(b)
    mask = np.ones(len(a), bool)
    for name, t in header.items():
        if ".mlp.experts." in name:
            mask[start + t["data_offsets"][0] : start + t["data_offsets"][1]] = False
    assert mask[:start].all()
    assert np.array_equal(np.frombuffer(a, np.uint8)[mask], np.frombuffer(b, np.uint8)[mask])
    assert a != b
    # every other file is a hard link
    others = sorted(p.name for p in checkpoint.iterdir() if p.name != EXPERT_SHARD)
    assert OTHER_SHARD in others
    assert sorted(p.name for p in out.iterdir()) == sorted([*others, EXPERT_SHARD, "decoded.json"])
    for name in others:
        assert os.path.samefile(checkpoint / name, out / name), name


def test_a_value_not_exact_in_bf16_is_refused_naming_the_matrix():
    with pytest.raises(dc.DecodeError, match=r"layers\.3\.w1: 1 values not exact in bf16"):
        dc.to_bf16(np.array([1.0, 1 + 2**-9, 2.0], np.float32), "layers.3.w1")
    assert dc.to_bf16(np.array([1.0, -0.5], np.float32), "x").tolist() == [0x3F80, 0xBF00]


def test_a_refusal_leaves_no_rewritten_shard(model, tmp_path, monkeypatch):
    checkpoint, model_dir = model
    monkeypatch.setitem(dc._DECODE, "bfp8_b", lambda pages, n, k: np.full((n, k), 1 + 2**-9, np.float32))
    with pytest.raises(dc.DecodeError, match="not exact in bf16"):
        dc.decode(model_dir / "coded-pack-bfp8.gguf", checkpoint, tmp_path / "out", jobs=1)
    assert not (tmp_path / "out" / EXPERT_SHARD).exists()
    assert not (tmp_path / "out" / f"{EXPERT_SHARD}.tmp").exists()
