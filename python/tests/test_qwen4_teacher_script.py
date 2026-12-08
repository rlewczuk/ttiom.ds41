# SPDX-License-Identifier: Apache-2.0
"""scripts/qwen4-teacher's choice of venv: the uv command lines and environment it hands to a fake uv.

The main checkout syncs the shared venv, <main>/.cswd/venv/qwen4-teacher. A Worktree never syncs it: when
`uv sync --check` finds this tree's locked packages there, the Worktree runs in it unsynced with its own src first on
PYTHONPATH; otherwise it syncs a venv of its own under $TTIOM_TMP_DIR/<tree>/. `run CMD...` runs CMD in place of
ttiom-qwen4-teacher. Real uv's behaviour (--check, --no-sync touching nothing) is not covered here."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHARED = ".cswd/venv/qwen4-teacher"

# The fake uv logs one line per call, its environment and arguments; a `sync` exits $FAKE_UV_CHECK.
FAKE_UV = """#!/bin/sh
printf '%s|%s|%s|%s\\n' "$UV_PROJECT_ENVIRONMENT" "${PYTHONPATH-unset}" "$TTIOM_QWEN4_TEACHER_TREE" "$*" \\
    >> "$FAKE_UV_LOG"
[ "$1" = sync ] && exit "${FAKE_UV_CHECK:-0}"
exit 0
"""


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """A git repo holding the script and machine.sh, and a Worktree of it: (main, worktree)."""
    base = tmp_path_factory.mktemp("trees")
    main = base / "main"
    for f in ("scripts/qwen4-teacher", "scripts/lib/machine.sh"):
        (main / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, main / f)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(main)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"], ["worktree", "add", "-q", str(base / "wt")]):
        subprocess.run(git + args, check=True, capture_output=True)
    return main, base / "wt"


def call(tmp_path, tree, *args, check=0, shared=True):
    """Runs tree's scripts/qwen4-teacher with the fake uv first on PATH; returns (result, [(env, pythonpath, tree,
    args)] of each uv call)."""
    main = tree.parent / "main"
    venv = main / SHARED
    if shared:
        venv.mkdir(parents=True, exist_ok=True)
    elif venv.exists():
        venv.rmdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    (bin_dir / "uv").chmod(0o755)
    env_file = tmp_path / "machine.env"
    env_file.write_text(f"TTIOM_TMP_DIR={tmp_path / 'tmp'}\n")
    log = tmp_path / "uv.log"
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("TTIOM_") and k not in ("UV_PROJECT_ENVIRONMENT", "PYTHONPATH", "VIRTUAL_ENV", "TMPDIR")
    }
    env |= {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "TTIOM_ENV": str(env_file),
        "FAKE_UV_LOG": str(log),
        "FAKE_UV_CHECK": str(check),
    }
    result = subprocess.run(
        [tree / "scripts" / "qwen4-teacher", *args], cwd=tree, env=env, capture_output=True, text=True, timeout=45
    )
    calls = [tuple(line.split("|")) for line in log.read_text().splitlines()] if log.exists() else []
    return result, calls


def test_main_syncs_the_shared_venv_to_its_lock(tmp_path, trees):
    main, _ = trees
    result, calls = call(tmp_path, main, "env")
    assert result.returncode == 0, result.stderr
    assert calls == [
        (
            str(main / SHARED),
            "unset",
            str(main),
            f"run --project {main}/tools/qwen4-teacher --locked ttiom-qwen4-teacher env",
        )
    ]


def test_a_worktree_runs_in_the_shared_venv_unsynced_with_its_src_first(tmp_path, trees):
    main, wt = trees
    result, calls = call(tmp_path, wt, "env")
    assert result.returncode == 0, result.stderr
    project = f"{wt}/tools/qwen4-teacher"
    assert calls == [
        (
            str(main / SHARED),
            "unset",
            str(wt),
            f"sync --project {project} --locked --inexact --no-install-project --check --quiet",
        ),
        (str(main / SHARED), f"{project}/src", str(wt), f"run --project {project} --no-sync ttiom-qwen4-teacher env"),
    ]


@pytest.mark.parametrize("shared", [True, False], ids=["out-of-step", "missing"])
def test_a_worktree_without_a_shared_venv_in_step_syncs_its_own(tmp_path, trees, shared):
    main, wt = trees
    result, calls = call(tmp_path, wt, "env", check=1, shared=shared)
    assert result.returncode == 0, result.stderr
    own = tmp_path / "tmp" / wt.name / "qwen4-teacher-venv"
    assert calls[-1] == (
        str(own),
        "unset",
        str(wt),
        f"run --project {wt}/tools/qwen4-teacher --locked ttiom-qwen4-teacher env",
    )
    assert str(own) in result.stderr


@pytest.mark.parametrize("check", [0, 1])
def test_a_worktree_never_syncs_the_shared_venv(tmp_path, trees, check):
    """The regression: a Worktree's run re-pointed the shared venv's editable install at the Worktree."""
    main, wt = trees
    _, calls = call(tmp_path, wt, "env", check=check)
    shared_calls = [args for env, _, _, args in calls if env == str(main / SHARED)]
    assert shared_calls and all("--check" in a.split() or "--no-sync" in a.split() for a in shared_calls)


@pytest.mark.parametrize("tree", ["main", "wt"])
def test_run_passes_a_command_through_in_place_of_the_teacher(tmp_path, trees, tree):
    main, wt = trees
    root = main if tree == "main" else wt
    result, calls = call(tmp_path, root, "run", "python", "-c", "x")
    assert result.returncode == 0, result.stderr
    assert calls[-1][3].endswith(" python -c x") and "ttiom-qwen4-teacher" not in calls[-1][3]
