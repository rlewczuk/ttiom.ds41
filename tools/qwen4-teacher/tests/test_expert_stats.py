# SPDX-License-Identifier: Apache-2.0
"""expert-stats on the tiny CPU Teacher and a tiny Calibration Set: the selection, the files and manifest, the
Hessians against an independent float64 recomputation from the test's own hooks, resume, the CLI's space error."""

import json
import os
import shutil

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import cli
from ttiom_qwen4_teacher import expert_stats as es

from ttiom.ref import dump as _dump  # isort: skip
from ttiom.ref.calibration import reader  # isort: skip

LAYERS, EXPERTS, HIDDEN, INTER, TOP_K = 4, 4, 64, 16, 2
# the tiny set: 6 documents in two categories; TOKENS of them chosen, MIN_ROWS between some layer's expert counts
DOC_TOKENS = [("code", 90), ("code", 70), ("code", 120), ("prose", 100), ("prose", 60), ("prose", 80)]
TOKENS = 300
MIN_ROWS = 150
MANIFEST = {"method", "statistic", "layers", "experts", "calibration", "tokens", "teacher", "hidden", "intermediate",
            "documents", "min_rows", "max_doc", "seed", "chunk", "inputs", "precision", "qsa", "checkpoint",
            "versions", "wall_seconds", "peak_host_bytes", "peak_gpu_bytes", "load", "argv"}  # fmt: skip


def write_set(path, docs=DOC_TOKENS, seed=3):
    """A Calibration Set directory as reader.load reads it: documents.jsonl, ids.u32 (ids < 290), calibration.json."""
    path.mkdir(parents=True)
    g = np.random.default_rng(seed)
    ids = g.integers(0, 290, sum(n for _, n in docs), dtype=np.uint32)
    lines, offset = [], 0
    for i, (cat, n) in enumerate(docs):
        lines.append(json.dumps({"index": i, "category": cat, "dataset": "t", "row": f"t:{i}", "offset": offset,
                                 "tokens": n, "decode": []}))  # fmt: skip
        offset += n
    ids.astype("<u4").tofile(path / "ids.u32")
    (path / "documents.jsonl").write_text("\n".join(lines) + "\n")
    (path / "calibration.json").write_text(json.dumps({"name": "tiny", "tokens": offset}) + "\n")
    return path


def _no_load():
    raise AssertionError("the Teacher was loaded")


@pytest.fixture(scope="module")
def calib(tmp_path_factory):
    return write_set(tmp_path_factory.mktemp("calib") / "set")


@pytest.fixture(scope="module")
def stats(teacher, tiny, calib, tmp_path_factory):
    """One run on the session Teacher, chunk 64, with the test's own Experts pre-hooks recording (rows rounded to
    bf16 in float64, top-k) per MoE layer."""
    seen: dict[int, list] = {}
    modules = [m for m in teacher.model.modules() if isinstance(m, M.Qwen4MoeTextExperts)]

    def hook_for(li):
        def hook(module, args):
            seen.setdefault(li, []).append((args[0].detach().to(torch.bfloat16).double(), args[1].detach().clone()))

        return hook

    handles = [m.register_forward_pre_hook(hook_for(li)) for li, m in enumerate(modules)]
    out = tmp_path_factory.mktemp("stats") / "out"
    try:
        assert es.run(out, calib, TOKENS, tiny, "cpu", lambda: teacher, min_rows=MIN_ROWS, chunk=64, argv=["t"])
    finally:
        for h in handles:
            h.remove()
    hooked = {li: (torch.cat([x for x, _ in v]), torch.cat([i for _, i in v])) for li, v in seen.items()}
    return out, hooked


def _gate_up_from_checkpoint(tiny, layer):
    """[E, 2I, hidden] float64 from the tiny checkpoint's per-expert gate_proj / up_proj, read here directly."""
    index = json.loads((tiny / "model.safetensors.index.json").read_text())["weight_map"]
    out = []
    for e in range(EXPERTS):
        parts = []
        for proj in ("gate_proj", "up_proj"):
            key = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
            with safe_open(tiny / index[key], "pt") as f:
                parts.append(f.get_tensor(key).double())
        out.append(torch.cat(parts))
    return torch.stack(out)


def _rel(a, b):
    return float(torch.linalg.norm(a.double() - b) / torch.linalg.norm(b))


def test_selection_takes_category_shares_cuts_and_is_deterministic():
    docs = [reader.Document(i, c, "t", "", 0, n, (), np.zeros(n, np.uint32)) for i, (c, n) in enumerate(DOC_TOKENS)]
    chosen = es.select(docs, TOKENS)
    assert chosen == es.select(docs, TOKENS)
    by_cat = {c: sum(n for d, n in chosen if d.category == c) for c in ("code", "prose")}
    want = {c: TOKENS * sum(n for cc, n in DOC_TOKENS if cc == c) / 520 for c in by_cat}
    # each category reaches its share and overshoots it by at most the + 64 of the last cut
    assert all(want[c] <= by_cat[c] <= want[c] + 64 for c in by_cat)
    assert all(16 <= n <= d.tokens for d, n in chosen)
    assert len({d.index for d, _ in chosen}) == len(chosen)
    capped = es.select(docs, TOKENS, max_doc=40)
    assert max(n for _, n in capped) <= 40


def test_selection_skips_cuts_under_16():
    docs = [reader.Document(i, "a", "t", "", 0, n, (), np.zeros(n, np.uint32)) for i, n in enumerate([10, 10, 50])]
    assert all(n >= 16 for _, n in es.select(docs, 60))


@pytest.mark.skipif(not os.environ.get("TTIOM_DATA_DIR") or not reader.default_dir("qwen4").exists(),
                    reason="no $TTIOM_DATA_DIR/calibration-qwen4")  # fmt: skip
def test_the_real_set_gives_276_documents_and_240409_tokens():
    chosen = es.select(reader.load(reader.default_dir("qwen4")), 240_000)
    assert (len(chosen), sum(n for _, n in chosen)) == (276, 240_409)


def test_files_and_manifest(stats, calib, tiny):
    out, _ = stats
    assert sorted(p.name for p in out.iterdir()) == [f"layer-{li:02d}.safetensors" for li in range(LAYERS)] + [
        "manifest.json"
    ]
    for li in range(LAYERS):
        t = load_file(out / f"layer-{li:02d}.safetensors")
        assert set(t) == {"rows"} | {f"experts.{e}.{p}" for e in range(EXPERTS) for p in ("gate_up", "down")}
        assert t["rows"].dtype == torch.int64 and t["rows"].shape == (EXPERTS,)
        for e in range(EXPERTS):
            assert t[f"experts.{e}.gate_up"].dtype == torch.float32 and t[f"experts.{e}.gate_up"].shape == (64, 64)
            assert t[f"experts.{e}.down"].dtype == torch.float32 and t[f"experts.{e}.down"].shape == (16, 16)
    m = json.loads((out / "manifest.json").read_text())
    assert MANIFEST <= set(m)
    assert (m["method"], m["statistic"], m["layers"], m["experts"]) == ("m2", "hessian", LAYERS, EXPERTS)
    assert (m["hidden"], m["intermediate"], m["min_rows"], m["max_doc"], m["seed"], m["chunk"]) == (
        HIDDEN, INTER, MIN_ROWS, 16384, 0, 64)  # fmt: skip
    assert (m["inputs"], m["precision"], m["qsa"], m["argv"]) == ("bf16", "fp32", "sparse", ["t"])
    assert m["calibration"] == reader.sha256_file(calib / "calibration.json")
    assert m["teacher"] == _dump.commit()
    assert m["tokens"] == sum(d["tokens"] for d in m["documents"]) >= TOKENS
    assert {"index", "category", "tokens"} == set(m["documents"][0])
    assert m["checkpoint"]["dir"] == str(tiny) and m["peak_gpu_bytes"] == 0 and m["peak_host_bytes"] > 0


def test_hessians_equal_an_independent_float64_recomputation(stats, tiny, teacher):
    out, hooked = stats
    m = json.loads((out / "manifest.json").read_text())
    both_sides = False
    for li in range(LAYERS):
        x, idx = hooked[li]
        assert x.shape == (m["tokens"], HIDDEN)
        w = _gate_up_from_checkpoint(tiny, li)
        modules = [m for m in teacher.model.modules() if isinstance(m, M.Qwen4MoeTextExperts)]
        assert torch.equal(w, modules[li].gate_up_proj.detach().double())  # HF's fused tensor, as the forward uses
        h_gu, h_d, n = [], [], []
        for e in range(EXPERTS):
            xe = x[(idx == e).any(dim=1)]
            n.append(len(xe))
            g, u = xe @ w[e, :INTER].T, xe @ w[e, INTER:].T
            a = torch.nn.functional.silu(g) * u
            h_gu.append(xe.T @ xe / max(len(xe), 1))
            h_d.append(a.T @ a / max(len(xe), 1))
        good = [e for e in range(EXPERTS) if n[e] >= MIN_ROWS]
        fallback = [e for e in range(EXPERTS) if n[e] < MIN_ROWS]
        both_sides |= bool(good and fallback)
        for e in fallback:
            h_gu[e] = sum(h_gu[g] for g in good) / len(good)
            h_d[e] = sum(h_d[g] for g in good) / len(good)
        t = load_file(out / f"layer-{li:02d}.safetensors")
        assert t["rows"].tolist() == n
        assert sum(n) == m["tokens"] * TOP_K
        for e in range(EXPERTS):
            assert _rel(t[f"experts.{e}.gate_up"], h_gu[e]) <= 1e-6
            assert _rel(t[f"experts.{e}.down"], h_d[e]) <= 1e-6
    assert both_sides, "no layer has experts on both sides of MIN_ROWS: change TOKENS or MIN_ROWS"


def test_no_expert_with_min_rows_is_an_error_naming_the_layer():
    x = torch.randn(10, 8)
    idx = torch.tensor([[0, 1]] * 10)
    with pytest.raises(ValueError, match="layer 7"):
        es.layer_hessians(x, idx, torch.randn(2, 4, 8), min_rows=11, layer="layer 7")


def _snapshot(d):
    return {p.relative_to(d).as_posix(): p.stat().st_mtime_ns for p in d.rglob("*")}


def test_a_present_manifest_does_nothing(stats, calib, tiny):
    out, _ = stats
    before = _snapshot(out)
    assert es.run(out, calib, TOKENS, tiny, "cpu", _no_load, min_rows=MIN_ROWS, chunk=64) is False
    assert _snapshot(out) == before


def test_resume_with_a_complete_dump_writes_only_the_missing_layer_without_a_forward(stats, teacher, calib, tiny,
                                                                                      tmp_path):  # fmt: skip
    out, _ = stats
    resumed = tmp_path / "out"
    resumed.mkdir()
    chosen = es.select(reader.load(calib), TOKENS)
    es.capture(teacher, chosen, resumed / "dump", chunk=64)
    for li in (0, 1, 3):
        shutil.copy(out / f"layer-{li:02d}.safetensors", resumed)
    stamps = {li: (resumed / f"layer-{li:02d}.safetensors").stat().st_mtime_ns for li in (0, 1, 3)}
    assert es.run(resumed, calib, TOKENS, tiny, "cpu", _no_load, min_rows=MIN_ROWS, chunk=64)
    assert stamps == {li: (resumed / f"layer-{li:02d}.safetensors").stat().st_mtime_ns for li in (0, 1, 3)}
    assert not (resumed / "dump").exists() and (resumed / "manifest.json").exists()
    a, b = load_file(resumed / "layer-02.safetensors"), load_file(out / "layer-02.safetensors")
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    m = json.loads((resumed / "manifest.json").read_text())
    assert m["checkpoint"]["dir"] == str(tiny) and m["load"] == teacher.load_info


def test_an_incomplete_dump_is_captured_again(teacher, calib, tiny, tmp_path):
    out = tmp_path / "out"
    (out / "dump").mkdir(parents=True)
    (out / "dump" / "L00.x").write_bytes(b"partial")
    loads = []

    def load():
        loads.append(1)
        return teacher

    assert es.run(out, calib, 100, tiny, "cpu", load, min_rows=1, chunk=64)
    assert loads == [1] and not (out / "dump").exists()
    assert len(list(out.glob("layer-*.safetensors"))) == LAYERS


def test_the_cli_writes_a_complete_directory(tiny, calib, tmp_path, monkeypatch):
    """The CLI end to end on the CPU; its fixed min_rows (256) is over every tiny count, so lowered here."""
    monkeypatch.setenv(cli.DEVICE_ENV, "cpu")
    monkeypatch.setattr(es, "MIN_ROWS", 1)
    out = tmp_path / "out"
    argv = ["expert-stats", "--out", str(out), "--calibration", str(calib), "--tokens", "100", "--checkpoint",
            str(tiny)]  # fmt: skip
    monkeypatch.setattr("sys.argv", ["ttiom-qwen4-teacher", *argv])
    assert cli.main(argv) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert m["min_rows"] == 1 and m["chunk"] == 2048 and m["argv"] == ["ttiom-qwen4-teacher", *argv]
    assert len(list(out.glob("layer-*.safetensors"))) == LAYERS


def test_too_little_space_exits_1_before_the_teacher_loads(tiny, calib, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(es.shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(1 << 40, 1 << 40, 1000))
    monkeypatch.setattr(cli, "_load", lambda *a: _no_load())
    argv = ["expert-stats", "--out", str(tmp_path / "o"), "--calibration", str(calib), "--checkpoint", str(tiny)]
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert "1,000 bytes free" in err and not (tmp_path / "o").exists()
