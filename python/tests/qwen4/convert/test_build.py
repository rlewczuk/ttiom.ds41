# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert build on the mini Qwen checkpoint: the Model from config.json's model_type, the Device Pack version
3.0 at QUANT-FORMATS' mix (2.0 with --dense-bf16), verify, resume, and unpack(build) against the checkpoint. The
headers are hollow and nothing is reserved (as tests/convert/test_build.py's Device-Pack-only build): a build writes
~2 MiB."""

import json
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from ttiom.convert import build, journal, rtn, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.gguf import cs_file
from ttiom.convert.plan import ENGRAM_FILE, PACK_D, PACK_FILE, Format
from ttiom.convert.sources import Checkpoint
from ttiom.convert.step import BuildError
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import stored as tf
from ttiom.qwen4.convert import testing
from ttiom.qwen4.convert.rules import FORMATS, RULES, read, transform_of, weight_class
from ttiom.qwen4.convert.unpack import unpack

from ...convert import forked

S = testing.DEFAULT_SHAPE
SHAPE = verify.ModelShape(
    layers=S.layers, experts=S.experts, hidden=S.hidden, intermediate=S.intermediate, ista_tensors=0
)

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


def _build(checkpoint: Path, model: Path, **kwargs) -> build.Summary:
    with testing.pinned(checkpoint):
        return build.build(checkpoint, model, 2, False, **kwargs)


@pytest.fixture(scope="module")
def reference(checkpoint, tmp_path_factory):
    model = tmp_path_factory.mktemp("qwen4") / "model"
    _build(checkpoint, model)
    return model


def _version(model: Path) -> tuple[int, int]:
    r = gguf.GGUFReader(model / PACK_FILE)
    return tuple(r.fields[f"ttiom-pack.version_{k}"].parts[-1][0].item() for k in ("major", "minor"))


def _formats(model: Path) -> list[int]:
    f = gguf.GGUFReader(model / PACK_FILE).fields["ttiom-pack.tensor.format"]
    return [f.parts[i][0].item() for i in f.data]


def test_the_build_is_qwens_version_3_and_passes_the_full_check(reference):
    manifest = json.loads((reference / "manifest.json").read_text())
    assert manifest["model"] == "Qwen4-35B-A3B"
    assert [(f["name"], f["version"]) for f in manifest["files"]] == [(PACK_FILE, [3, 0]), (ENGRAM_FILE, [2, 0])]
    assert _version(reference) == (3, 0)
    assert 2 in _formats(reference)
    verify.full_check(reference, shape=SHAPE)


def test_the_header_has_config_hf_and_the_tokenizer_keys(reference, checkpoint):
    from ttiom.convert import qwen4_tokenizer

    r = gguf.GGUFReader(reference / PACK_FILE)
    assert bytes(r.fields["ttiom-pack.config.hf"].parts[-1]) == (checkpoint / "config.json").read_bytes()
    assert "ttiom-pack.config.inference" not in r.fields
    with testing.pinned(checkpoint):
        want = qwen4_tokenizer.metadata(checkpoint)
    for key, _, value, *_ in want:
        f = r.fields[key]
        items = value if isinstance(value, list) else [value]
        got = [bytes(f.parts[i]).decode() if isinstance(items[0], str) else f.parts[i][0].item() for i in f.data]
        got = got if isinstance(value, list) else got[0]
        assert got == value, key


def test_unpack_gives_the_checkpoint_bf16_exactly_and_bfp8_b_by_rtn_along_n(reference, checkpoint):
    src = RULES.open(Checkpoint(checkpoint), {})
    got = unpack(reference, src.text)
    expected = [n for n in src.checkpoint.tensors if weight_class(n) not in ("expert", "engram", "excluded")]
    assert sorted(got) == sorted(expected)
    r = S.head_dim // 4
    rope = {
        "rope_q": lambda w: tf.permute_heads(w, S.head_dim, r, block=2 * S.head_dim),
        "rope": lambda w: tf.permute_heads(w, S.head_dim, r),
        "rope_index": lambda w: tf.permute_heads(w, S.index_head_dim, r),
    }
    bfp8 = 0
    for name, values in got.items():
        hf = read(src.checkpoint, name)
        assert values.shape == hf.shape, name
        if FORMATS.get(weight_class(name)) == Format.bfp8_b:
            # stored kn, the RoPE tensors' rows permuted: each face row's 16 values run along the stored N
            permute = rope.get(transform_of(name), lambda w: w)
            values, hf = permute(values), permute(hf)
            kn = np.zeros((hf.shape[1], -(-hf.shape[0] // 32) * 32), np.float32)  # N padded with zeros, as tiled
            kn[:, : hf.shape[0]] = hf.T
            hf = rtn.fake(torch.from_numpy(kn), "bfp8").numpy()[:, : hf.shape[0]].T
            bfp8 += 1
        assert np.array_equal(values.view(np.uint32), np.ascontiguousarray(hf).view(np.uint32)), name
    # shared ×3 and hc_mix_up ×2 a layer, gdn_z ×3, Engram ×2, the mixer's up, QSA ×4, the head
    assert bfp8 == 4 * 5 + 3 + 2 + 1 + 4 + 1


def _snapshot(model: Path) -> dict[str, bytes]:
    return {p.name: cs_file(p) for p in sorted(model.iterdir()) if p.name != journal.NAME}


def test_an_interrupted_build_resumes_to_the_same_bytes(reference, checkpoint, tmp_path):
    model = tmp_path / "model"  # built again, not copied: a copy would fill the hollow header's 16 MiB
    _build(checkpoint, model)
    (model / "manifest.json").unlink()
    lines = (model / journal.NAME).read_text().splitlines(keepends=True)
    first = 1 + max(i for i, line in enumerate(lines) if line.startswith("header "))  # the hash, the header line
    tensors = len(lines) - first
    (model / journal.NAME).write_text("".join(lines[: first + tensors // 2]))
    journaled = {
        (line.split()[1], line.split()[3]) for line in lines[: first + tensors // 2] if line.startswith("tensor ")
    }
    assert any(file == ENGRAM_FILE for file, _ in journaled)  # the row table is the first item
    for file in (PACK_FILE, ENGRAM_FILE):
        with open(model / file, "r+b") as f:  # the unjournaled tensors' bytes as a kill leaves them: not written
            for t in gguf.GGUFReader(reference / file).tensors:
                if (file, t.name) not in journaled:
                    f.seek(int(t.data_offset))
                    f.write(bytes(int(t.n_bytes)))
    summary = _build(checkpoint, model)
    assert summary.converted == tensors - tensors // 2
    assert _snapshot(model) | {"manifest.json": b""} == _snapshot(reference) | {"manifest.json": b""}


def test_dense_bf16_builds_a_version_2_pack_and_a_resume_with_the_other_setting_is_refused(checkpoint, tmp_path):
    model = tmp_path / "model"
    _build(checkpoint, model, dense_bf16=True)
    assert _version(model) == (2, 0)
    assert set(_formats(model)) == {0}
    verify.full_check(model, shape=SHAPE)
    (model / "manifest.json").unlink()
    before = _snapshot(model)
    with pytest.raises(BuildError, match="nothing was changed"):
        _build(checkpoint, model)
    assert _snapshot(model) == before


def test_verify_refuses_bfp8_b_in_a_version_2_pack(checkpoint, tmp_path):
    model = tmp_path / "model"
    _build(checkpoint, model)
    key = b"ttiom-pack.version_major"
    header = (model / PACK_FILE).read_bytes()[:65536]
    at = header.find(key) + len(key) + 4
    assert header[at] == 3
    with open(model / PACK_FILE, "r+b") as f:
        f.seek(at)
        f.write(b"\x02")
    m = json.loads((model / "manifest.json").read_text())
    m["files"][0]["checksum"] = cs_file(model / PACK_FILE, 0, PACK_D).hex()
    (model / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(verify.VerifyError, match="code 2 in a version 2 Pack, expected 0 or 1"):
        verify.quick_check(model, shape=SHAPE)
