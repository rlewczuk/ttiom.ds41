# SPDX-License-Identifier: Apache-2.0
"""The project, its lock, the runner and the CLI's parsing: no model."""

import hashlib
import importlib
import json
import os
import pkgutil
import subprocess
import tomllib
from pathlib import Path
from urllib.parse import unquote, urlparse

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


def _outside_main(site: Path, main: Path) -> list[str]:
    """The editable paths of site-packages (`*.pth` path lines, `file://` URLs of `direct_url.json`) that are not under
    main, or are under main/.cswd (Worktrees live in main/.cswd/work). Lexical: a dead path still counts."""
    root = os.path.normpath(main)

    def outside(path: str) -> bool:
        p = os.path.normpath(path)
        inside = p == root or p.startswith(root + os.sep)
        return not inside or p == os.path.join(root, ".cswd") or p.startswith(os.path.join(root, ".cswd") + os.sep)

    found = []
    for pth in sorted(site.glob("*.pth")):
        for line in pth.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "import")) and outside(line):
                found.append(f"{pth.name}: {line}")
    for direct in sorted(site.glob("*.dist-info/direct_url.json")):
        url = json.loads(direct.read_text()).get("url", "")
        if url.startswith("file://") and outside(unquote(urlparse(url).path)):
            found.append(f"{direct.parent.name}/{direct.name}: {url}")
    return found


def test_editable_paths_outside_the_main_checkout_are_found(tmp_path):
    main = tmp_path / "main"
    site = tmp_path / "site-packages"
    (site / "ttiom-0.0.1.dist-info").mkdir(parents=True)
    (site / "gguf-0.19.0.dist-info").mkdir()
    (site / "ok-0.0.1.dist-info").mkdir()
    (site / "ttiom.pth").write_text(f"{main}/.cswd/work/X/python/src\n")
    (site / "ttiom-0.0.1.dist-info" / "direct_url.json").write_text(
        json.dumps({"url": f"file://{main}/.cswd/work/X/python", "dir_info": {"editable": True}})
    )
    (site / "other.pth").write_text(f"# a comment\n\nimport os; os\n{tmp_path}/elsewhere\n{main}/../main-not\n")
    (site / "ok.pth").write_text(f"{main}/tools/qwen4-teacher/src\n{main}/python\n")
    (site / "ok-0.0.1.dist-info" / "direct_url.json").write_text(
        json.dumps({"url": f"file://{main}/tools/qwen4-teacher"})
    )
    (site / "gguf-0.19.0.dist-info" / "direct_url.json").write_text(json.dumps({"url": "https://github.com/x/y"}))
    assert _outside_main(site, main) == [
        f"other.pth: {tmp_path}/elsewhere",
        f"other.pth: {main}/../main-not",
        f"ttiom.pth: {main}/.cswd/work/X/python/src",
        f"ttiom-0.0.1.dist-info/direct_url.json: file://{main}/.cswd/work/X/python",
    ]


def test_the_shared_venv_points_only_at_the_main_checkout():
    """After test_the_runner_runs_env, so that a re-point by it in this session shows."""
    common = subprocess.run(
        ["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    main = Path(common).parent
    venv = main / ".cswd" / "venv" / "qwen4-teacher"
    if not venv.is_dir():
        pytest.skip(f"no shared venv {venv}")
    found = [f"{site}/{f}" for site in venv.glob("lib/python3*/site-packages") for f in _outside_main(site, main)]
    assert not found, "editable paths outside the main checkout:\n" + "\n".join(found)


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
