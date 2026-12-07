# SPDX-License-Identifier: Apache-2.0
"""The project, its lock, the runner and the CLI's parsing: no model."""

import hashlib
import importlib
import json
import pkgutil
import subprocess
import tomllib

import pytest

import ttiom_qwen4_teacher
from ttiom_qwen4_teacher import REPO, cli

LOCK = REPO / "tools" / "qwen4-teacher" / "uv.lock"


def _locked() -> dict[str, str]:
    return {p["name"]: p["version"] for p in tomllib.loads(LOCK.read_text())["package"]}


def test_lock_pins_torch_cu130_and_transformers_without_fla():
    lock = _locked()
    assert lock["torch"] == "2.11.0+cu130"
    assert lock["transformers"] == "5.26.0"
    assert not {"flash-linear-attention", "fla-core", "causal-conv1d"} & set(lock)


def test_every_tool_module_and_the_ttiom_modules_it_uses_import():
    for m in pkgutil.iter_modules(ttiom_qwen4_teacher.__path__):
        importlib.import_module(f"ttiom_qwen4_teacher.{m.name}")
    for name in (
        "ttiom.quality.rows",
        "ttiom.quality.ids",
        "ttiom.quality.manifest",
        "ttiom.ref.dump",
        "ttiom.ref.resources",
    ):
        importlib.import_module(name)


def test_env_prints_the_provenance(capsys):
    assert cli.main(["env"]) == 0
    env = json.loads(capsys.readouterr().out)
    assert {"torch", "transformers", "cuda", "python", "uv_lock_sha256", "ttiom_commit"} <= set(env)
    assert env["transformers"] == "5.26.0" and len(env["uv_lock_sha256"]) == 64


def test_the_runner_runs_env():
    proc = subprocess.run([REPO / "scripts" / "qwen4-teacher", "env"], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["torch"].startswith("2.11.0")


@pytest.mark.parametrize(
    "command, options",
    [
        ("rows", ["--ids", "--out", "--last", "--chunk", "--compute", "--fp32", "--qsa", "--quant", "--checkpoint"]),
        ("batch", ["PLAN.json", "--checkpoint"]),
        ("expert-stats", ["--out", "--calibration", "--tokens", "--checkpoint"]),
    ],
)
def test_help_lists_the_options(command, options, capsys):
    assert cli.main([command, "--help"]) == 0
    text = capsys.readouterr().out
    assert all(o in text for o in options)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["rows", "--out", "o"],
        ["rows", "--ids", "i", "--out", "o", "--compute", "fp16"],
        ["rows", "--ids", "i", "--out", "o", "--fp32", "hc,nope"],
        ["rows", "--ids", "i", "--out", "o", "--qsa", "dense"],
        ["rows", "--ids", "i", "--out", "o", "--last", "0"],
        ["expert-stats", "--tokens", "0"],
        ["expert-stats", "--min-rows", "1"],
    ],
)
def test_usage_errors_exit_2(argv, capsys):
    assert cli.main(argv) == 2


@pytest.mark.parametrize(
    "spec, named", [("dense=bfp8,expert=mxfp4", "'expert'"), ("kv=fp8", "'fp8'"), ("kv", "CLASS=FORMAT")]
)
def test_a_bad_quant_exits_2_naming_it(spec, named, capsys):
    assert cli.main(["rows", "--ids", "i", "--out", "o", "--quant", spec]) == 2
    assert named in capsys.readouterr().err


def test_a_missing_checkpoint_exits_2_naming_the_variable(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TTIOM_QWEN4_CHECKPOINT_DIR", raising=False)
    (tmp_path / "ids.json").write_text(json.dumps({"segments": [{"name": "a", "ids": [1, 2, 3]}]}))
    assert cli.main(["rows", "--ids", str(tmp_path / "ids.json"), "--out", str(tmp_path / "out")]) == 2
    assert "TTIOM_QWEN4_CHECKPOINT_DIR" in capsys.readouterr().err


def test_expert_stats_without_a_checkpoint_exits_2_naming_the_variable(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TTIOM_QWEN4_CHECKPOINT_DIR", raising=False)
    assert cli.main(["expert-stats", "--out", str(tmp_path / "out")]) == 2
    assert "TTIOM_QWEN4_CHECKPOINT_DIR" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "content", ['{"ids": [1, 2]}', '{"segments": [{"ids": [1, 2]}]}', "[1, 2]", '{"segments": []}']
)
def test_a_malformed_ids_file_is_a_clean_error(tmp_path, content, capsys):
    (tmp_path / "ids.json").write_text(content)
    argv = ["rows", "--ids", str(tmp_path / "ids.json"), "--out", str(tmp_path / "o"), "--checkpoint", str(tmp_path)]
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("ttiom-qwen4-teacher: error: ") and "ids.json" in err


def test_the_checkpoint_comes_from_the_environment(tmp_path, monkeypatch):
    from ttiom_qwen4_teacher import load

    monkeypatch.setenv("TTIOM_QWEN4_CHECKPOINT_DIR", str(tmp_path))
    assert load.checkpoint_dir(None) == tmp_path
    assert load.checkpoint_dir(tmp_path / "x") == tmp_path / "x"


def test_fla_is_hidden():
    with pytest.raises(ImportError):
        importlib.import_module("fla")


def test_the_opt_in_tests_read_their_text_at_a_fixed_revision(opt_in_text):
    """The QSA and chunking bounds' input: docs/ and src/ at conftest.TEXT_REVISION, unchanged by later commits."""
    sha = hashlib.sha256(opt_in_text.encode()).hexdigest()
    assert sha == "4778b7ada00e73e7aa118688fb63a6dd31364d044369eb7f4352d264d4a4b778"


def _tree(d) -> dict[str, bytes]:
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file()}


def test_the_tiny_builder_writes_the_same_bytes_every_time(tiny, tmp_path):
    from ttiom_qwen4_teacher import tiny as builder

    first = _tree(tiny)  # the session's `tiny` fixture
    assert "config.json" in first and "model.safetensors.index.json" in first
    builder.main([str(tmp_path / "cli")])
    assert _tree(builder.build(tmp_path / "again")) == first == _tree(tmp_path / "cli")
