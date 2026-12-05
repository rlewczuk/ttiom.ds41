# SPDX-License-Identifier: Apache-2.0
"""`rows` and `batch` through the CLI on the tiny checkpoint, on the CPU: the rows files, --last, the manifest."""

import json

import pytest

from ttiom_qwen4_teacher import cli
from ttiom_qwen4_teacher.teacher import EOS, Teacher

from ttiom.quality.rows import read_rows  # isort: skip

MANIFEST = {"tool", "checkpoint", "ids_sha256", "precision", "qsa", "chunk", "last", "eos", "transform", "quant",
            "versions",
            "peak_gpu_bytes", "peak_host_bytes", "wall_seconds", "load"}  # fmt: skip
VERSIONS = {"torch", "transformers", "cuda", "python", "uv_lock_sha256", "ttiom_commit", "gpu"}


@pytest.fixture
def ids_file(tmp_path, make_ids, monkeypatch):
    monkeypatch.setenv(cli.DEVICE_ENV, "cpu")
    path = tmp_path / "set.ids.json"
    segments = [{"name": "a", "ids": make_ids(40, seed=1)}, {"name": "b", "ids": make_ids(27, seed=2)}]
    path.write_text(json.dumps({"segments": segments}))
    return path


def _rows(tiny, ids_file, out, *options):
    argv = ["rows", "--ids", str(ids_file), "--out", str(out), "--checkpoint", str(tiny), "--chunk", "16", *options]
    assert cli.main(argv) == 0
    return read_rows(out / "teacher.tsv")


def test_rows_of_two_segments_read_back_with_the_manifest(tiny, ids_file, tmp_path):
    rows = _rows(tiny, ids_file, tmp_path / "full")
    ids = {s["name"]: s["ids"] for s in json.loads(ids_file.read_text())["segments"]}
    assert {k: sorted(v) for k, v in rows.items()} == {k: list(range(len(v) - 1)) for k, v in ids.items()}
    assert all(r.target == ids[k][p + 1] and r.logp_eos is None for k, seg in rows.items() for p, r in seg.items())
    m = json.loads((tmp_path / "full" / "manifest.json").read_text())
    assert MANIFEST <= set(m) and VERSIONS <= set(m["versions"])
    assert m["eos"] == EOS == 248046
    assert (m["precision"], m["qsa"], m["chunk"], m["last"], m["transform"]) == ("fp32", "sparse", 16, None, None)
    assert m["checkpoint"]["dir"] == str(tiny) and len(m["checkpoint"]["config_sha256"]) == 64
    assert len(m["checkpoint"]["index_sha256"]) == 64 and len(m["ids_sha256"]) == 64
    assert m["peak_host_bytes"] > 0 and m["peak_gpu_bytes"] == 0 and {"seconds", "peak_host_bytes"} == set(m["load"])


def test_last_8_gives_each_segments_last_8_rows_of_the_full_run(tiny, ids_file, tmp_path):
    full = _rows(tiny, ids_file, tmp_path / "full")
    last = _rows(tiny, ids_file, tmp_path / "last", "--last", "8")
    for name, seg in full.items():
        tail = sorted(seg)[-8:]
        assert sorted(last[name]) == tail
        assert all(last[name][p] == seg[p] for p in tail)
    assert json.loads((tmp_path / "last" / "manifest.json").read_text())["last"] == 8


def test_bf16_options_reach_the_manifest(tiny, ids_file, tmp_path):
    _rows(tiny, ids_file, tmp_path / "o", "--compute", "bf16", "--fp32", "hc,head", "--qsa", "hf")
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert (m["precision"], m["qsa"]) == ("bf16+fp32:hc,head", "hf")


def test_batch_loads_once_writes_both_and_skips_them_on_a_rerun(tiny, ids_file, tmp_path, monkeypatch):
    loads = []
    real = Teacher.load.__func__

    def counted(cls, *args, **kwargs):
        loads.append(args)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(Teacher, "load", classmethod(counted))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"ids": ids_file.name, "runs": [{"out": "r1"}, {"out": "r2", "compute": "bf16"}]}))
    assert cli.main(["batch", str(plan), "--checkpoint", str(tiny)]) == 0
    assert len(loads) == 1
    for run in ("r1", "r2"):
        assert (tmp_path / run / "manifest.json").exists()
    stamps = [(tmp_path / r / "teacher.tsv").stat().st_mtime_ns for r in ("r1", "r2")]
    assert cli.main(["batch", str(plan), "--checkpoint", str(tiny)]) == 0
    assert len(loads) == 1
    assert [(tmp_path / r / "teacher.tsv").stat().st_mtime_ns for r in ("r1", "r2")] == stamps


@pytest.mark.parametrize(
    "plan",
    [
        {"ids": "x", "runs": [{"out": "r", "quant": "mxfp4"}]},
        {"ids": "x", "runs": [{"out": "r", "quant": "dense=bfp4"}]},
        {"ids": "x", "runs": [{"out": "r", "quant": ["kv=bfp8"]}]},
        {"ids": "x", "runs": [{"chunk": 4}]},
        {"ids": "x", "runs": [{"out": "r", "chunk": 0}]},
        {"ids": "x", "runs": [{"out": "r", "fp32": "nope"}]},
        {"runs": []},
    ],
)
def test_a_bad_plan_exits_2_before_loading(tmp_path, plan, monkeypatch):
    monkeypatch.setattr(Teacher, "load", classmethod(lambda cls, *a, **k: pytest.fail("loaded")))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    assert cli.main(["batch", str(path)]) == 2


def test_quant_reaches_the_rows_and_the_manifest_in_rows_and_batch(tiny_q, ids_file, tmp_path):
    spec = "experts=mxfp4s,dense=bfp8,kv=bfp8tc,index_keys=bfp8tc,engram=e4m3"
    plain = _rows(tiny_q, ids_file, tmp_path / "plain")
    quantized = _rows(tiny_q, ids_file, tmp_path / "q", "--quant", spec)
    assert quantized != plain
    m = json.loads((tmp_path / "q" / "manifest.json").read_text())
    assert m["quant"]["expert_up"] == "mxfp4s" and m["quant"]["kv"] == "bfp8tc" and m["quant"]["router"] == "bf16"
    assert json.loads((tmp_path / "plain" / "manifest.json").read_text())["quant"] is None
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"ids": ids_file.name, "runs": [{"out": "b", "chunk": 16, "quant": spec}]}))
    assert cli.main(["batch", str(plan), "--checkpoint", str(tiny_q)]) == 0
    assert (tmp_path / "b" / "teacher.tsv").read_bytes() == (tmp_path / "q" / "teacher.tsv").read_bytes()
