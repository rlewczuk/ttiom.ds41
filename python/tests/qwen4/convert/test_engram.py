# SPDX-License-Identifier: Apache-2.0
"""Qwen's Engram File, version 2 (QWEN-ENGRAM-FILE spec § Version 2), from the mini checkpoint: its keys and tensors,
every row at docs/formats.md's offset against ttiom.convert.rtn's encoding of the checkpoint row, the hash tensors
against the buffers, the writer's refusals and verify's version-2 checks. Expected values come from the spec and from
safetensors' own reading of the checkpoint, not from the converter. A build writes ~2 MiB (hollow headers)."""

import filecmp
import json
import os
import shutil
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
import xxhash
from safetensors.torch import load_file, save_file

from ttiom.convert import build, engram, plan, rtn, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.gguf import cs_file
from ttiom.convert.plan import ENGRAM_FILE, PlanError
from ttiom.convert.sources import Checkpoint
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import testing
from ttiom.qwen4.convert.rules import RULES

from ...convert import checks, forked

S = testing.DEFAULT_SHAPE
SHAPE = verify.ModelShape(
    layers=S.layers, experts=S.experts, hidden=S.hidden, intermediate=S.intermediate, ista_tensors=0
)
D, ROW_BYTES, RPB = 65536, 136, 30  # spec § Version 2, q8_0: 4 Q8_0 blocks of 34 B a row, ⌊4096 / 136⌋ a block
ROWS = S.engram_shards * S.engram_rows
STEM = f"{testing.PREFIX}layers.{S.engram_layer}.ple.ple_embedding."

forkserver_workers = forked.forkserver_workers("ttiom.convert.build", "ttiom.qwen4.convert.rules")


@pytest.fixture(scope="module", autouse=True)
def hollow():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttgguf, "write_header", write_hollow_header)
        mp.setattr(build, "fallocate", lambda path, size: None)
        yield


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen4") / "checkpoint"
    testing.write_mini_checkpoint(d)
    return d


@pytest.fixture(scope="module")
def profile(tmp_path_factory) -> Path:
    return testing.write_mini_profile(tmp_path_factory.mktemp("qwen4-profile") / "usage-profile.shipped")


@pytest.fixture(scope="module")
def model(checkpoint, profile, tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4")
    stats = testing.write_expert_stats(root / "expert-stats")
    with testing.pinned(checkpoint):
        build.build(checkpoint, root / "model", 2, False, dirs={"expert-stats": stats}, profile=profile)
    return root / "model"


def _checkpoint_tensors(checkpoint: Path) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(checkpoint.glob("*.safetensors")):
        out |= load_file(f)
    return out


def _value(reader: gguf.GGUFReader, key: str):
    return reader.fields[key].contents()


def test_the_keys_are_version_2s_in_the_specs_order(model):
    with checks.gguf_reader(model / ENGRAM_FILE) as r:
        a = "ttiom-engram."
        keys = [k for k in r.fields if not k.startswith("GGUF.")]
        assert keys == [
            "general.architecture",
            "general.alignment",
            "general.name",
            *(a + k for k in ("version_major", "version_minor", "converter", "layer_ids", "num_embeddings")),
            *(a + k for k in ("hash_family", "row_values", "row_format", "row_bytes", "rows_per_block", "block_bytes")),
            *(a + k for k in ("source.files", "tensor.source", "tensor.source_file", "tensor.checksum", "header_pad")),
        ]
        want = {
            "general.name": "Qwen4-35B-A3B",
            a + "version_major": 2,
            a + "version_minor": 0,
            a + "layer_ids": [S.engram_layer],
            a + "num_embeddings": [ROWS],
            a + "hash_family": "qwen4",
            a + "row_values": 128,
            a + "row_format": "q8_0",
            a + "row_bytes": ROW_BYTES,
            a + "rows_per_block": RPB,
            a + "block_bytes": 4096,
            a + "source.files": ["model-00002-of-00002.safetensors"],
            a + "tensor.source_file": [0, 0, 0, 0],
        }
        assert {k: _value(r, k) for k in want} == want
        shards = ",".join(f"{STEM}ngram_embedding.shard_{i}.weight" for i in range(S.engram_shards))
        buffers = [f"{STEM}{b}" for b in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")]
        assert _value(r, a + "tensor.source") == [shards, *buffers]
    manifest = json.loads((model / "manifest.json").read_text())
    assert [(f["name"], f["version"]) for f in manifest["files"]] == [
        ("device-pack.gguf", [3, 0]),
        (ENGRAM_FILE, [2, 0]),
        ("usage-profile.shipped", [1, 0]),
        ("coded-pack.gguf", [2, 0]),
    ]


def test_the_four_tensors_and_their_offsets(model):
    with checks.gguf_reader(model / ENGRAM_FILE) as r:
        blocks = -(-ROWS // RPB)
        got = [(t.name, t.tensor_type, t.shape.tolist(), int(t.data_offset)) for t in r.tensors]
    assert got == [
        (f"layers.{S.engram_layer}.engram.rows", gguf.GGMLQuantizationType.I8, [4096, blocks], D),
        ("engram_multipliers.weight", gguf.GGMLQuantizationType.I64, [3, 1], D + blocks * 4096),
        ("engram_primes.weight", gguf.GGMLQuantizationType.I64, [16, 1], D + blocks * 4096 + 4096),
        ("engram_offsets.weight", gguf.GGMLQuantizationType.I64, [16, 1], D + blocks * 4096 + 8192),
    ]


def test_every_row_is_rtns_q8_0_of_the_checkpoint_row_at_the_formulas_offset(model, checkpoint):
    t = _checkpoint_tensors(checkpoint)
    x = torch.cat([t[f"{STEM}ngram_embedding.shard_{i}.weight"] for i in range(S.engram_shards)])
    assert x.shape == (ROWS, 128)
    data = np.fromfile(model / ENGRAM_FILE, np.uint8)
    got = np.stack([data[D + r // RPB * 4096 + r % RPB * ROW_BYTES :][:ROW_BYTES] for r in range(ROWS)])
    want = rtn.q8_0(x).numpy()
    assert np.array_equal(got, want)
    decoded = rtn.decode_q8_0(torch.from_numpy(got)).bfloat16()
    assert torch.equal(decoded.view(torch.int16), rtn.decode_q8_0(rtn.q8_0(x)).bfloat16().view(torch.int16))
    # the edge rows: a zero row, a subnormal fp16 scale, exact ties rounded away from zero
    assert not got[0].any()
    d = torch.from_numpy(got[1].reshape(4, 34)[:, :2].copy()).view(torch.float16).float()
    assert (d > 0).all() and (d < 2**-14).all()
    assert got[2].reshape(4, 34)[0, 2:5].view(np.int8).tolist() == [127, -127, 1]  # 0.5 -> 1
    # the rest of each block and the slots after the last row are zero
    blocks = data[D : D + -(-ROWS // RPB) * 4096].reshape(-1, 4096)
    assert not blocks[:, RPB * ROW_BYTES :].any()
    assert not blocks[-1, ROWS % RPB * ROW_BYTES :].any()


def test_the_hash_tensors_are_the_buffers(model, checkpoint):
    t = _checkpoint_tensors(checkpoint)
    with checks.gguf_reader(model / ENGRAM_FILE) as r:
        tensors = {x.name: np.asarray(x.data).reshape(-1).tolist() for x in r.tensors}
    assert tensors["engram_multipliers.weight"] == t[f"{STEM}layer_multipliers"].tolist() == [3, 5, 7]
    assert tensors["engram_primes.weight"] == t[f"{STEM}ngram_heads_vocab_sizes"].tolist()
    assert tensors["engram_offsets.weight"] == t[f"{STEM}ngram_heads_offsets"].tolist()


def test_verify_passes(model):
    verify.full_check(model, shape=SHAPE)


def _tampered(checkpoint: Path, dst: Path, name: str, value: torch.Tensor) -> Path:
    shutil.copytree(checkpoint, dst)
    f = dst / "model-00002-of-00002.safetensors"
    t = load_file(f)
    t[name] = value
    save_file(t, f)
    return dst


def _plan(ck: Path, profile: Path):
    with testing.pinned(ck):
        src = RULES.open(Checkpoint(ck, RULES.metadata), {})
        return plan.make_plan(RULES, src, profile=profile), src


def test_split_row_writes_equal_one_write_tensor(checkpoint, profile, tmp_path):
    """_chunk_v2's boundaries: one block a chunk and a piece, so chunks start at rows > 0 and block 2 (rows 60-89)
    straddles the shard boundary at row 64, written in thirds out of order against one whole write."""
    p, src = _plan(checkpoint, profile)
    (entry,) = [e for e in p.engram if e.rows is not None]
    split, whole = tmp_path / "split.gguf", tmp_path / "whole.gguf"
    for path in (split, whole):
        engram.write_header(path, p, RULES, src)
    piece = 4096
    n = engram.piece_count(entry, piece)
    assert n == -(-ROWS // RPB) == 5 and S.engram_rows % RPB
    digests = {}
    for pieces in (range(3, 5), range(1, 3), range(0, 1)):
        got = engram.write_rows(split, entry, src.checkpoint, pieces, piece=piece, chunk_blocks=1)
        assert len(got) == len(pieces)
        digests.update(zip(pieces, got, strict=True))
    digest = engram.write_tensor(whole, entry, RULES, src)
    with open(split, "rb") as f:
        f.seek(entry.offset)
        payload = f.read(entry.bytes)
    pieced = [xxhash.xxh3_128_digest(payload[i : i + piece]) for i in range(0, len(payload), piece)]
    assert [digests[i] for i in range(n)] == pieced
    assert digest == xxhash.xxh3_128_digest(payload)  # write_tensor's one default piece
    assert filecmp.cmp(split, whole, shallow=False)


PRIMES = torch.full((16,), S.engram_prime, dtype=torch.int64)


@pytest.mark.parametrize(
    ("name", "value", "match"),
    [
        (
            "ngram_heads_offsets",
            torch.arange(16, dtype=torch.int64) * 8,
            r"ngram_heads_offsets\[1\]: expected 7, found 8",
        ),
        (
            "ngram_heads_vocab_sizes",
            torch.cat([PRIMES[:15], torch.tensor([24])]),
            r"\[-1\] \+ primes\[-1\]: expected '<= 128 rows', found 129",
        ),
        ("layer_multipliers", torch.tensor([3, 4, 7]), r"layer_multipliers\[1\]: expected 'odd and > 0', found 4"),
        (
            "ngram_heads_offsets",
            torch.arange(15, dtype=torch.int64) * 7,
            r"ngram_heads_offsets length, as ngram_heads_vocab_sizes': expected 16, found 15",
        ),
    ],
)
def test_the_writer_refuses_bad_hash_buffers_before_writing(checkpoint, profile, tmp_path, name, value, match):
    ck = _tampered(checkpoint, tmp_path / "ck", f"{STEM}{name}", value)
    p, src = _plan(ck, profile)
    with pytest.raises(engram.EngramMismatch, match=match):
        engram.write_header(tmp_path / ENGRAM_FILE, p, RULES, src)
    assert not (tmp_path / ENGRAM_FILE).exists()


def test_a_wrong_shard_shape_is_refused_naming_it(checkpoint, profile, tmp_path):
    name = f"{STEM}ngram_embedding.shard_1.weight"
    ck = _tampered(checkpoint, tmp_path / "ck", name, torch.zeros(S.engram_rows, 64).bfloat16())
    with pytest.raises(PlanError, match=rf"{name}: shape \[64, 64\], expected \[64, 128\]"):
        _plan(ck, profile)


def test_a_shard_gap_is_refused(checkpoint, profile, tmp_path):
    ck = tmp_path / "ck"
    shutil.copytree(checkpoint, ck)
    f = ck / "model-00002-of-00002.safetensors"
    t = load_file(f)
    t[f"{STEM}ngram_embedding.shard_3.weight"] = t[f"{STEM}ngram_embedding.shard_1.weight"].clone()
    save_file(t, f)
    index = json.loads((ck / "model.safetensors.index.json").read_text())
    index["weight_map"][f"{STEM}ngram_embedding.shard_3.weight"] = f.name
    (ck / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(PlanError, match=r"shard_2\.weight: missing, shard 3 is not"):
        _plan(ck, profile)


def _header_patch(model: Path, key: str, value: int) -> None:
    """The UINT32 key's value in engram.gguf set, and the manifest's header checksum with it."""
    path = model / ENGRAM_FILE
    with checks.gguf_reader(path) as r:
        offset = int(r.fields[key].offset)
    with open(path, "r+b") as f:
        f.seek(offset + 8 + len(key.encode()) + 4)
        f.write(np.uint32(value).tobytes())
    m = json.loads((model / "manifest.json").read_text())
    entry = next(e for e in m["files"] if e["name"] == ENGRAM_FILE)
    entry["checksum"] = cs_file(path, 0, D).hex()
    (model / "manifest.json").write_text(json.dumps(m))


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("ttiom-engram.rows_per_block", 31, r"rows_per_block is 31, not 30"),
        ("ttiom-engram.row_bytes", 132, r"rows_per_block is 30, not 31"),
        ("ttiom-engram.block_bytes", 8192, r"block_bytes is 8192, not 4096"),
    ],
)
def test_verify_refuses_a_bad_version_2_layout(model, tmp_path, key, value, match):
    copy = tmp_path / "model"
    copy.mkdir()
    for f in model.iterdir():  # linked, not copied: a copy would fill the hollow Pack header's 16 MiB
        if f.name in (ENGRAM_FILE, "manifest.json"):
            shutil.copyfile(f, copy / f.name)
        else:
            os.link(f, copy / f.name)
    _header_patch(copy, key, value)
    with pytest.raises(verify.VerifyError, match=match):
        verify.quick_check(copy, shape=SHAPE)
