# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert build on the mini Qwen checkpoint with synthetic expert statistics: the Model from config.json's
model_type, the Device Pack version 3.0 at QUANT-FORMATS' mix (2.0 with --dense-bf16), the Coded Pack version 2.0 of
M2's MXFP4 pages, verify, resume, determinism, the statistics' refusals, and unpack(build) against the checkpoint. The
headers are hollow and nothing is reserved (as tests/convert/test_build.py's Device-Pack-only build): a build writes
~2.2 MiB."""

import hashlib
import json
import shutil
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from ttiom.convert import build, cli, coded, journal, quant, rtn, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.gguf import cs_file
from ttiom.convert.plan import ENGRAM_FILE, PACK_D, PACK_FILE, Format, PlanError
from ttiom.convert.sources import Checkpoint, SourceError
from ttiom.convert.step import BuildError
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import rules, testing
from ttiom.qwen4.convert import stored as tf
from ttiom.qwen4.convert.rules import FORMATS, RULES, read, transform_of, weight_class
from ttiom.qwen4.convert.unpack import unpack

from ...convert import checks, coded_decode, forked

S = testing.DEFAULT_SHAPE
CODED = "coded-pack.gguf"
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
    """The mini checkpoint, and its synthetic statistics beside it (_stats)."""
    d = tmp_path_factory.mktemp("qwen4") / "checkpoint"
    testing.write_mini_checkpoint(d)
    testing.write_expert_stats(_stats(d))
    testing.write_mini_profile(d.parent / "usage-profile.shipped")
    return d


def _stats(checkpoint: Path) -> Path:
    return checkpoint.parent / "expert-stats"


def _build(checkpoint: Path, model: Path, jobs: int = 2, **kwargs) -> build.Summary:
    kwargs.setdefault("dirs", {"expert-stats": _stats(checkpoint)})
    kwargs.setdefault("profile", checkpoint.parent / "usage-profile.shipped")
    with testing.pinned(checkpoint):
        return build.build(checkpoint, model, jobs, False, **kwargs)


@pytest.fixture(scope="module")
def reference(checkpoint, tmp_path_factory):
    model = tmp_path_factory.mktemp("qwen4") / "model"
    _build(checkpoint, model)
    return model


def _version(model: Path) -> tuple[int, int]:
    with checks.gguf_reader(model / PACK_FILE) as r:
        return tuple(r.fields[f"ttiom-pack.version_{k}"].parts[-1][0].item() for k in ("major", "minor"))


def _formats(model: Path) -> list[int]:
    with checks.gguf_reader(model / PACK_FILE) as r:
        f = r.fields["ttiom-pack.tensor.format"]
        formats = [f.parts[i][0].item() for i in f.data]
        del f
    return formats


def test_the_build_is_qwens_version_3_and_passes_the_full_check(reference):
    manifest = json.loads((reference / "manifest.json").read_text())
    assert manifest["model"] == "Qwen4-35B-A3B"
    assert [(f["name"], f["role"], f["version"]) for f in manifest["files"]] == [
        (PACK_FILE, "device-pack", [3, 0]),
        (ENGRAM_FILE, "engram", [2, 0]),
        ("usage-profile.shipped", "usage-profile", [1, 0]),
        (CODED, "coded-pack", [2, 0]),
    ]
    assert _version(reference) == (3, 0)
    assert 2 in _formats(reference)
    verify.full_check(reference, shape=SHAPE)


def test_the_header_has_config_hf_and_the_tokenizer_keys(reference, checkpoint):
    from ttiom.convert import qwen4_tokenizer

    with checks.gguf_reader(reference / PACK_FILE) as r:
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
        del f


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
    # the journal is in completion order, so a kill can leave any finished subset: keep the Engram row table and the
    # first other half, not a prefix (under load the row table can finish past the first half)
    head, tensor_lines = lines[:first], lines[first:]
    rows = next(line for line in tensor_lines if line.split()[3].endswith(".engram.rows"))
    kept = [rows] + [line for line in tensor_lines if line is not rows][: tensors // 2 - 1]
    (model / journal.NAME).write_text("".join(head + kept))
    journaled = {(line.split()[1], line.split()[3]) for line in kept}
    assert any(file == ENGRAM_FILE for file, _ in journaled)
    assert any(
        t.name not in {n for f, n in journaled if f == CODED} for t in gguf.GGUFReader(reference / CODED).tensors
    )
    for file in (PACK_FILE, ENGRAM_FILE, CODED):
        with checks.gguf_reader(reference / file) as r:
            spans = [(t.name, int(t.data_offset), int(t.n_bytes)) for t in r.tensors]
        with open(model / file, "r+b") as f:  # the unjournaled tensors' bytes as a kill leaves them: not written
            for name, offset, n in spans:
                if (file, name) not in journaled:
                    f.seek(offset)
                    f.write(bytes(n))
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


# The Coded Pack (CODED-V2): version 2 of M2's MXFP4 pages from the statistics.

D = 16_777_216
INTER = S.intermediate


def _names() -> list[str]:
    return [
        f"layers.{la}.ffn.experts.{e}.{w}.weight"
        for la in range(S.layers)
        for e in range(S.experts)
        for w in "w1 w3 w2".split()
    ]


def _sources(name: str) -> str:
    _, la, _, _, e, w, _ = name.split(".")
    p = f"{testing.PREFIX}layers.{la}.mlp.experts."
    gate, up = f"{p}gate_up_proj[{e},0:{INTER}]", f"{p}gate_up_proj[{e},{INTER}:{2 * INTER}]"
    return {"w1": gate, "w3": up, "w2": f"{p}down_proj[{e}]"}[w]


def test_the_coded_pack_is_version_2_of_mxfp4_with_its_keys_and_layout(reference, checkpoint):
    path = reference / CODED
    with checks.gguf_reader(path) as r:
        a = "ttiom-coded"
        assert [k for k in r.fields if not k.startswith("GGUF.")] == [
            "general.architecture",
            "general.alignment",
            "general.name",
            *(f"{a}.{k}" for k in ("version_major", "version_minor", "converter", "form", "quant", "config.hf")),
            *(f"{a}.{k}" for k in ("expert.layers", "expert.count", "source.files", "tensor.shape", "tensor.source")),
            *(f"{a}.{k}" for k in ("tensor.source_file", "tensor.checksum", "header_pad")),
        ]

        def value(k):
            return r.get_field(f"{a}.{k}").contents()

        sha = hashlib.sha256((_stats(checkpoint) / "manifest.json").read_bytes()).hexdigest()
        assert (value("version_major"), value("version_minor"), value("form")) == (2, 0, "mxfp4")
        assert value("quant") == f"m2 damp=1.0 stats={sha}"
        assert value("config.hf") == (checkpoint / "config.json").read_text()
        assert (value("expert.layers"), value("expert.count")) == (S.layers, S.experts)
        assert value("source.files") == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        assert set(value("tensor.source_file")) == {1}
        names = _names()
        assert [t.name for t in r.tensors] == names
        assert value("tensor.shape") == [64, 64] * 48
        assert value("tensor.source") == [_sources(n) for n in names]
        assert [(t.tensor_type, t.shape.tolist(), int(t.data_offset)) for t in r.tensors] == [
            (gguf.GGMLQuantizationType.I8, [1088, 2], D + 4096 * i) for i in range(48)
        ]
        assert path.stat().st_size == 16_973_824 == D + 48 * 4096


def test_every_coded_page_is_m2_of_the_checkpoint_and_the_statistics_bitwise(reference, checkpoint):
    weights = load_file(checkpoint / "model-00002-of-00002.safetensors")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with checks.gguf_reader(reference / CODED) as r:
            tensors = [(t.name, np.array(t.data)) for t in r.tensors]
        for name, data in tensors:
            _, la, _, _, e, w, _ = name.split(".")
            p = f"{testing.PREFIX}layers.{la}.mlp.experts."
            gate_up, down = weights[p + "gate_up_proj"][int(e)], weights[p + "down_proj"][int(e)]
            W = {"w1": gate_up[:INTER], "w3": gate_up[INTER:], "w2": down}[w]
            h = load_file(_stats(checkpoint) / f"layer-{int(la):02d}.safetensors")
            Hm = h[f"experts.{e}.{'down' if w == 'w2' else 'gate_up'}"]
            codes, scales = quant.m2(W, Hm)
            want = coded_decode.plus_zero(quant.dequant_fp4(codes.numpy(), scales.numpy()))
            got = coded_decode.to_values(data, *W.shape)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), name
    finally:
        torch.set_num_threads(n)


def test_the_cli_at_one_job_writes_the_same_coded_pack(reference, checkpoint, tmp_path, monkeypatch):
    # the CLI copies the committed 40-layer profile; the mini Model takes the fixture's
    monkeypatch.setattr(rules, "_default_profile", lambda: checkpoint.parent / "usage-profile.shipped")
    model = tmp_path / "model"
    argv = ["build", "--checkpoint-dir", str(checkpoint), "--expert-stats-dir", str(_stats(checkpoint))]
    with testing.pinned(checkpoint):
        assert cli.main([*argv, "--model-dir", str(model), "--jobs", "1"]) == 0
    assert (model / CODED).read_bytes() == (reference / CODED).read_bytes()
    verify.quick_check(model, shape=SHAPE)


def test_a_build_worker_runs_torch_at_one_thread(checkpoint, tmp_path):
    n = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        build._init(RULES.model_type, checkpoint, {"expert-stats": _stats(checkpoint)}, tmp_path)
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(n)
        build._W.clear()


def _bad_stats(checkpoint: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(_stats(checkpoint), tmp_path / "expert-stats"))


@pytest.mark.parametrize(
    "key, value",
    [
        ("method", "m1"),
        ("statistic", "diag"),
        ("layers", 40),
        ("experts", 256),
        ("hidden", 2048),
        ("intermediate", 512),
        ("manifest.json", None),
    ],
)
def test_statistics_of_another_model_are_refused_before_the_directory_is_touched(checkpoint, tmp_path, key, value):
    st = _bad_stats(checkpoint, tmp_path)
    if value is None:
        (st / "manifest.json").unlink()
        match = "manifest.json: missing"
    else:
        m = json.loads((st / "manifest.json").read_text())
        (st / "manifest.json").write_text(json.dumps(m | {key: value}))
        match = f"manifest.json: {key}: {value!r}"
    with pytest.raises(PlanError, match=match):
        _build(checkpoint, tmp_path / "model", dirs={"expert-stats": st})
    assert not (tmp_path / "model").exists()


def test_a_bad_hessian_stops_the_build_naming_file_and_tensor_with_the_journal_kept(checkpoint, tmp_path):
    st = _bad_stats(checkpoint, tmp_path)
    t = load_file(st / "layer-02.safetensors")
    t["experts.3.down"] = t["experts.3.down"].double()
    save_file(t, st / "layer-02.safetensors")
    # build re-raises the worker's error (its docstring: the SourceError of its cause)
    with pytest.raises(SourceError, match=r"layer-02\.safetensors: experts\.3\.down: F64, expected F32"):
        _build(checkpoint, tmp_path / "model", dirs={"expert-stats": st})
    assert (tmp_path / "model" / journal.NAME).exists()


def test_the_bfp8_b_plan_and_file_of_the_mini_checkpoint(checkpoint, tmp_path):
    src = RULES.open(Checkpoint(checkpoint, RULES.metadata), {})  # no statistics
    p = coded.make_plan(RULES, src, form="bfp8_b")
    keys = {k: v for k, _, v, *_ in p.kvs}
    assert (keys["ttiom-coded.version_major"], keys["ttiom-coded.version_minor"]) == (2, 0)
    assert (keys["ttiom-coded.form"], keys["ttiom-coded.quant"]) == ("bfp8_b", "rtn bfp8")
    assert {e.ne for e in p.entries} == {(1088, 4)} and p.bytes == 17_170_432 == D + 48 * 8192
    path = tmp_path / "coded-pack-bfp8.gguf"
    coded.write_header(path, p)
    digests = {e.name: coded.write_tensor(path, e, RULES, src, "bfp8_b") for e in p.entries}
    coded.patch_checksums(path, p, digests)
    assert path.stat().st_size == 17_170_432
    tensors = verify._open_coded(verify._Gguf(tmp_path, path.name), (1, 2), "bfp8_b")
    assert [t.size for t in tensors] == [4352] * 48
