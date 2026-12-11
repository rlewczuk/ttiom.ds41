# SPDX-License-Identifier: Apache-2.0
"""trace on the tiny CPU Teacher whose routers have a planted exact tie (experts 2 and 3 share their router row): the
read-back header and coverage, the picks against an independent float64 recompute from the test's own router hooks,
the weights, an unperturbed forward, the files' order and the sidecar, the refusals."""

import json
import os
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from ttiom_qwen4_teacher import Teacher, cli
from ttiom_qwen4_teacher import trace as tr

from ttiom.ref import traces  # isort: skip
from ttiom.ref.traces import Document  # isort: skip

LAYERS, EXPERTS, K = 4, 4, 2
TIED = (2, 3)  # router rows made equal: their logits tie at every position


@pytest.fixture(scope="module")
def tiny_tie(tiny, tmp_path_factory):
    out = tmp_path_factory.mktemp("tiny-tie") / "ck"
    shutil.copytree(tiny, out)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    for layer in range(LAYERS):
        key = f"model.language_model.layers.{layer}.mlp.gate.weight"
        file = out / index["weight_map"][key]
        tensors = load_file(file)
        tensors[key][TIED[1]] = tensors[key][TIED[0]]
        save_file(tensors, file, metadata={"format": "pt"})
    return out


@pytest.fixture(scope="module")
def teacher_tie(tiny_tie):
    return Teacher.load(tiny_tie, device="cpu")


def _docs(make_ids):
    return [
        Document(7, make_ids(40, 1), [(10, 15), (30, 40)]),
        Document(3, make_ids(25, 2), []),
        Document(9, make_ids(12, 3), [(0, 12)]),
    ]


@pytest.fixture(scope="module")
def traced(teacher_tie, make_ids, tmp_path_factory):
    """One run (chunk 16, so documents take several calls) with the test's own hooks keeping every router's logits."""
    out = tmp_path_factory.mktemp("trace") / "0001.trace"
    logits = [[] for _ in range(LAYERS)]

    def keep(layer):
        return lambda m, args, output: logits[layer].append(output[0].detach().double().clone())

    handles = [g.register_forward_hook(keep(i)) for i, g in enumerate(tr.routers(teacher_tie.model))]
    try:
        side = tr.run(teacher_tie, out, _docs(make_ids), layers=LAYERS, batch=1, chunk=16, argv=["t"])
    finally:
        for h in handles:
            h.remove()
    return out, side, [torch.cat(x).numpy() for x in logits]


def _steps(path):
    return [(h, e, w) for kind, h, e, w, *_ in traces.read_trace(path) if kind == "step"]


def test_the_trace_reads_back_with_the_models_header(traced):
    out, _, _ = traced
    h = traces.read_header(out)
    assert (h["layers"], h["experts"], h["model"], h["writer"]) == (
        LAYERS,
        EXPERTS,
        "Qwen4-35B-A3B",
        "ttiom.ref teacher",
    )
    assert h["version"] == (1, 0) and h["start_unix_ns"] == 0


def test_every_document_is_covered_once_per_layer_in_its_phase_segments(traced, make_ids):
    out, _, _ = traced
    got = [(h["session"], h["layer"], h["pos"], h["tokens"], h["phase"], h["k"]) for h, _, _ in _steps(out)]
    want = [
        (d.session, layer, s, e - s, phase, K)
        for d in _docs(make_ids)
        for s, e, phase in traces._segments(d.decode, len(d.ids))
        for layer in range(LAYERS)
    ]
    assert got == want


def _reference(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float64: softmax, the K largest by (-p, id), the weights renormalized."""
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    picks = np.stack([np.lexsort((np.arange(EXPERTS), -row))[:K] for row in p])
    top = np.take_along_axis(p, picks, 1)
    return picks, top / top.sum(axis=1, keepdims=True)


def _rows(path, layer):
    """The trace's picks and weights of one layer, documents in order, positions in order."""
    rows = sorted(((h["session"], h["pos"]), e, w) for h, e, w in _steps(path) if h["layer"] == layer)
    order = {7: 0, 3: 1, 9: 2}
    rows.sort(key=lambda r: (order[r[0][0]], r[0][1]))
    return np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows])


def test_picks_are_the_reference_top_k_with_ties_to_the_lower_id(traced):
    out, _, logits = traced
    split = 0
    for layer in range(LAYERS):
        assert (logits[layer][:, TIED[0]] == logits[layer][:, TIED[1]]).all()  # the planted tie holds
        want_picks, want_weights = _reference(logits[layer])
        picks, weights = _rows(out, layer)
        np.testing.assert_array_equal(picks, want_picks)
        np.testing.assert_allclose(weights, want_weights, rtol=0, atol=1e-6)
        split += int(((picks == TIED[0]).any(axis=1) & ~(picks == TIED[1]).any(axis=1)).sum())
    assert split > 0  # rows where the tie straddles the cut: only the lower id is picked


def test_weights_sum_to_1(traced):
    out, _, _ = traced
    for _, _, w in _steps(out):
        np.testing.assert_allclose(w.astype(np.float64).sum(axis=1), 1.0, rtol=0, atol=1e-6)


def test_the_hook_leaves_the_forward_bitwise_unchanged(teacher_tie, make_ids):
    ids = make_ids(40, 1)
    teacher_tie.configure()

    def run():
        return torch.cat([teacher_tie.logits(h) for _, _, h, _ in teacher_tie.calls(ids, [16, 32, 40])])

    plain = run()
    recorder = tr.Recorder(teacher_tie.model, LAYERS)
    try:
        hooked = run()
    finally:
        recorder.remove()
    assert torch.equal(plain, hooked)
    assert sum(len(p) for p in recorder.picks[0]) == 40


def test_the_sidecar_and_the_file_order(teacher_tie, make_ids, tmp_path, monkeypatch, traced):
    _, side, _ = traced
    assert side["batch"] == 1 and side["layers"] == LAYERS and side["tokens"] == 77
    assert side["documents"] == [
        {"session": 7, "tokens": 40},
        {"session": 3, "tokens": 25},
        {"session": 9, "tokens": 12},
    ]
    for key in ("wall_s", "load_s", "forward_s", "tokens_per_s", "peak_host_bytes", "trace_sha256", "provenance"):
        assert side[key] is not None, key
    assert side["chunk"] == 16 and side["peak_gpu_bytes"] == 0
    assert side["ties_set_rows"] >= 0 and side["ties_order_rows"] >= side["ties_set_rows"]
    assert side["provenance"]["precision"] == "fp32" and side["provenance"]["qsa"] == "sparse"
    assert side["trace_sha256"] == tr.sha256_file(traced[0])

    seen = []
    real = os.replace

    def replace(src, dst):
        seen.append((os.path.basename(src), os.path.basename(dst), os.path.exists(dst)))
        real(src, dst)

    monkeypatch.setattr(tr.os, "replace", replace)
    tr.run(teacher_tie, tmp_path / "0002.trace", [Document(0, make_ids(5), [])], layers=2)
    assert seen == [("0002.json.tmp", "0002.json", False), ("0002.trace.tmp", "0002.trace", False)]
    assert traces.read_header(tmp_path / "0002.trace")["layers"] == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0002.json", "0002.trace"]


def test_a_router_without_norm_topk_prob_is_refused(teacher_tie):
    gate = tr.routers(teacher_tie.model)[1]
    gate.norm_topk_prob = False
    try:
        with pytest.raises(ValueError, match="norm_topk_prob is false at layers \\[1\\]"):
            tr.Recorder(teacher_tie.model, LAYERS)
    finally:
        gate.norm_topk_prob = True


def _batch(path, docs, layers=None):
    obj = {"batch": 4, "documents": [{"session": s, "ids": ids, "decode": d} for s, ids, d in docs]}
    path.write_text(json.dumps(obj | ({"layers": layers} if layers else {})))
    return path


def test_cli_writes_a_trace_and_refuses_an_existing_out_and_other_layers(tiny_tie, tmp_path, make_ids, monkeypatch):
    monkeypatch.setenv(cli.DEVICE_ENV, "cpu")
    batch = _batch(tmp_path / "b.json", [(5, make_ids(9), [[3, 5]])], layers=LAYERS)
    out = tmp_path / "0004.trace"
    argv = ["trace", "--batch", str(batch), "--out", str(out), "--checkpoint", str(tiny_tie), "--chunk", "4"]
    assert cli.main(argv) == 0
    assert json.loads(out.with_suffix(".json").read_text())["batch"] == 4
    assert cli.main(argv) == 2  # exists
    assert cli.main([*argv[:4], str(tmp_path / "x.bin"), *argv[5:]]) == 2  # not .trace
    assert cli.main([*argv, "--layers", "2"]) == 2  # the batch file says 4
    bad = _batch(tmp_path / "bad.json", [(5, [999], [])])
    assert (
        cli.main(["trace", "--batch", str(bad), "--out", str(tmp_path / "b.trace"), "--checkpoint", str(tiny_tie)]) == 2
    )
