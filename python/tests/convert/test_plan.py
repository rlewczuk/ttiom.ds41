# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.plan on the mini sources and, as `model` tests, on the real headers. Expected values are written
here from docs/formats.md (§ Device Pack, § Engram File), never taken from plan.py."""

import importlib.metadata
import re
import shutil
import subprocess
from pathlib import Path

import gguf
import pytest

from ttiom.convert import plan as plan_mod

Q = gguf.GGMLQuantizationType
V = gguf.GGUFValueType


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_converter_string():
    got = plan_mod.converter()
    version = importlib.metadata.version("ttiom")
    if (plan_mod._REPO / ".git").exists():
        m = re.fullmatch(r"ttiom-convert (\S+)\+g([0-9a-f]{7,40})", got)
        assert m, got
        assert m.group(1) == version
        head = _git(plan_mod._REPO, "rev-parse", "HEAD")
        assert head.startswith(m.group(2))
    else:
        assert got == f"ttiom-convert {version}+unknown"


def test_converter_in_git_repo_and_gitless_mirror(tmp_path, monkeypatch):
    version = importlib.metadata.version("ttiom")
    # Enclosing git repo at tmp_path must never hijack a git-less Mirror inside it.
    _git(tmp_path, "init", "-q")
    (tmp_path / "outer.txt").write_text("outer\n")
    _git(tmp_path, "add", "outer.txt")
    _git(tmp_path, "commit", "-qm", "outer")

    mirror = tmp_path / "mirror"
    mirror.mkdir()
    monkeypatch.setattr(plan_mod, "_REPO", mirror)
    assert plan_mod.converter() == f"ttiom-convert {version}+unknown"

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "f.txt").write_text("x\n")
    _git(repo, "add", "f.txt")
    _git(repo, "commit", "-qm", "init")
    head = _git(repo, "rev-parse", "--short=7", "HEAD")
    monkeypatch.setattr(plan_mod, "_REPO", repo)
    assert plan_mod.converter() == f"ttiom-convert {version}+g{head}"


def test_converter_without_git(monkeypatch, tmp_path):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(plan_mod, "_REPO", tmp_path)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(plan_mod.subprocess, "run", no_git)
    try:
        plan_mod.converter()
    except plan_mod.PlanError as e:
        assert "git" in str(e)
    else:
        raise AssertionError("converter() without git did not raise PlanError")


# --- the mini plan (`host`)

MIB = 1 << 20  # the manifest's and journal's allowance (spec § Space)


def _disk_usage(monkeypatch, free: int) -> list:
    """shutil.disk_usage in plan's namespace, reporting `free`; returns the paths it was asked about."""
    asked = []

    def disk_usage(path):
        asked.append(Path(path))
        return shutil._ntuple_diskusage(10 * free + 1, 0, free)

    monkeypatch.setattr(plan_mod.shutil, "disk_usage", disk_usage)
    return asked


def test_free_space_limit(mini_plan, tmp_path, monkeypatch):
    needed = mini_plan.total_bytes + MIB
    asked = _disk_usage(monkeypatch, needed - 1)
    with pytest.raises(plan_mod.PlanError, match=rf"{needed} B .*{needed - 1} B"):
        plan_mod.check_free_space(mini_plan, tmp_path)
    _disk_usage(monkeypatch, needed)
    plan_mod.check_free_space(mini_plan, tmp_path)
    assert asked == [tmp_path]


def test_free_space_counts_outputs_present(mini_plan, tmp_path, monkeypatch):
    (tmp_path / "engram.gguf").write_bytes(b"\1" * 8192)
    (tmp_path / "unrelated.bin").write_bytes(b"\1" * 8192)
    allocated = (tmp_path / "engram.gguf").stat().st_blocks * 512
    assert 0 < allocated <= mini_plan.engram_bytes
    needed = mini_plan.total_bytes + MIB - allocated
    _disk_usage(monkeypatch, needed - 1)
    with pytest.raises(plan_mod.PlanError, match=rf"{needed} B"):
        plan_mod.check_free_space(mini_plan, tmp_path)
    _disk_usage(monkeypatch, needed)
    plan_mod.check_free_space(mini_plan, tmp_path)


def test_free_space_of_a_new_directory(mini_plan, tmp_path, monkeypatch):
    model_dir = tmp_path / "not" / "yet"
    asked = _disk_usage(monkeypatch, mini_plan.total_bytes + MIB)
    plan_mod.check_free_space(mini_plan, model_dir)
    assert asked == [tmp_path]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fmt", sorted(plan_mod.ROW_FORMATS))
def test_every_row_format_is_an_rtn_encoder_of_its_bytes(fmt):
    import torch

    from ttiom.convert import rtn

    rows = getattr(rtn, fmt)(torch.ones(2, 64, dtype=torch.bfloat16))
    assert rows.dtype == torch.uint8 and tuple(rows.shape) == (2, 2 * plan_mod.ROW_FORMATS[fmt])
