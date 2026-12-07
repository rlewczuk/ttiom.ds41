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


def test_converter_string():
    got = plan_mod.converter()
    m = re.fullmatch(r"ttiom-convert (\S+)\+g([0-9a-f]{7,40})", got)
    assert m, got
    assert m.group(1) == importlib.metadata.version("ttiom")
    head = subprocess.run(
        ["git", "-C", str(Path(plan_mod.__file__).parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head.startswith(m.group(2))


def test_converter_without_git(monkeypatch):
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
