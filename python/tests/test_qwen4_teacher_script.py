# SPDX-License-Identifier: Apache-2.0
"""scripts/qwen4-teacher's and scripts/golden's choice of venv (`tool_run` in scripts/lib/machine.sh): the uv command
lines and environment each hands to a fake uv. Real uv's behaviour (--check, --no-sync touching nothing) is not
covered here."""

import os
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[2]

# The fake uv logs one line per call, its environment and arguments; a `sync` exits $FAKE_UV_CHECK and, when that
# fails, says why on stderr as uv does.
FAKE_UV = """#!/bin/sh
printf '%s|%s|%s|%s|%s|%s\\n' "$UV_PROJECT_ENVIRONMENT" "${PYTHONPATH-unset}" "${TTIOM_QWEN4_TEACHER_TREE-unset}" \\
    "${TTIOM_GOLDEN_TREE-unset}" "${TILELANG_CACHE_DIR-unset}" "$*" >> "$FAKE_UV_LOG"
if [ "$1" = sync ]; then
    [ "${FAKE_UV_CHECK:-0}" = 0 ] || echo "fake uv: the environment is outdated" >&2
    exit "${FAKE_UV_CHECK:-0}"
fi
exit 0
"""


class Tool(NamedTuple):
    name: str  # tools/<name>, .cswd/venv/<name>, scripts/<name>, <name>-venv
    entry: str
    tree_var: int  # index in a logged call of the tree variable the script sets


TOOLS = [Tool("qwen4-teacher", "ttiom-qwen4-teacher", 2), Tool("golden", "ttiom-golden", 3)]


class Call(NamedTuple):
    env: str
    pythonpath: str
    tree: str  # the tool's tree variable
    other_tree: str  # the other tool's tree variable, unset
    args: str
    tilelang_cache: str = "unset"


@pytest.fixture(params=TOOLS, ids=lambda t: t.name)
def tool(request):
    return request.param


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """A git repo holding the scripts and machine.sh, and a Worktree of it: (main, worktree)."""
    base = tmp_path_factory.mktemp("trees")
    main = base / "main"
    for f in ("scripts/qwen4-teacher", "scripts/golden", "scripts/lib/machine.sh"):
        (main / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, main / f)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(main)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"], ["worktree", "add", "-q", str(base / "wt")]):
        subprocess.run(git + args, check=True, capture_output=True)
    return main, base / "wt"


def shared(main, tool):
    return main / ".cswd" / "venv" / tool.name


def call(tmp_path, tree, tool, *args, check=0, has_shared=True):
    """Runs tree's scripts/<tool> with the fake uv first on PATH; returns (result, [Call] of each uv call)."""
    venv = shared(tree.parent / "main", tool)
    if has_shared:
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
        [tree / "scripts" / tool.name, *args], cwd=tree, env=env, capture_output=True, text=True, timeout=45
    )
    calls = []
    for line in log.read_text().splitlines() if log.exists() else []:
        f = line.split("|")
        calls.append(Call(f[0], f[1], f[tool.tree_var], f[5 - tool.tree_var], f[5], f[4]))
    return result, calls


def test_main_syncs_the_shared_venv_to_its_lock(tmp_path, trees, tool):
    main, _ = trees
    result, calls = call(tmp_path, main, tool, "env")
    assert result.returncode == 0, result.stderr
    expected_cache = str(shared(main, tool).parent / "golden-cache") if tool.name == "golden" else "unset"
    assert calls == [
        Call(
            str(shared(main, tool)),
            "unset",
            str(main),
            "unset",
            f"run --project {main}/tools/{tool.name} --locked {tool.entry} env",
            expected_cache,
        )
    ]


def test_a_worktree_runs_in_the_shared_venv_unsynced_with_its_src_first(tmp_path, trees, tool):
    main, wt = trees
    result, calls = call(tmp_path, wt, tool, "env")
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    project = f"{wt}/tools/{tool.name}"
    venv = str(shared(main, tool))
    expected_cache = str(shared(main, tool).parent / "golden-cache") if tool.name == "golden" else "unset"
    assert calls == [
        Call(
            venv,
            "unset",
            str(wt),
            "unset",
            f"sync --project {project} --locked --inexact --no-install-project --check",
            expected_cache,
        ),
        Call(
            venv,
            f"{project}/src",
            str(wt),
            "unset",
            f"run --project {project} --no-sync {tool.entry} env",
            expected_cache,
        ),
    ]


@pytest.mark.parametrize("has_shared", [True, False], ids=["out-of-step", "missing"])
def test_a_worktree_without_a_shared_venv_in_step_syncs_its_own(tmp_path, trees, tool, has_shared):
    main, wt = trees
    result, calls = call(tmp_path, wt, tool, "env", check=1, has_shared=has_shared)
    assert result.returncode == 0, result.stderr
    own = tmp_path / "tmp" / wt.name / f"{tool.name}-venv"
    expected_cache = str(shared(main, tool).parent / "golden-cache") if tool.name == "golden" else "unset"
    assert calls[-1] == Call(
        str(own),
        "unset",
        str(wt),
        "unset",
        f"run --project {wt}/tools/{tool.name} --locked {tool.entry} env",
        expected_cache,
    )
    assert str(own) in result.stderr


def test_gitless_mirror_uses_per_mirror_venv_and_cache_even_with_enclosing_git(tmp_path, tool):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    mirror = tmp_path / ".cswtmp" / "ttiom" / "REMOTE-RUN-SCRIPTS" / "ttiom.qw4"
    for f in ("scripts/qwen4-teacher", "scripts/golden", "scripts/lib/machine.sh"):
        (mirror / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, mirror / f)
    # Even if a stale .cswd/venv/<tool> existed in the mirror, a git-less tree must never sync it.
    (mirror / ".cswd" / "venv" / tool.name).mkdir(parents=True)
    result, calls = call(tmp_path, mirror, tool, "env", has_shared=False)
    assert result.returncode == 0, result.stderr
    own = tmp_path / "tmp" / "REMOTE-RUN-SCRIPTS--ttiom.qw4" / f"{tool.name}-venv"
    expected_cache = (
        str(tmp_path / "tmp" / "REMOTE-RUN-SCRIPTS--ttiom.qw4" / "golden-cache") if tool.name == "golden" else "unset"
    )
    assert calls == [
        Call(
            str(own),
            "unset",
            str(mirror),
            "unset",
            f"run --project {mirror}/tools/{tool.name} --locked {tool.entry} env",
            expected_cache,
        )
    ]
    assert not any(c.env == str(mirror / ".cswd" / "venv" / tool.name) for c in calls)


def test_csw_worktree_fallback_venv_uses_per_worktree_name(tmp_path, tool):
    main = tmp_path / "src" / "ttiom.qw4"
    for f in ("scripts/qwen4-teacher", "scripts/golden", "scripts/lib/machine.sh"):
        (main / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, main / f)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(main)]
    wt = tmp_path / ".cswd" / "work" / "REMOTE-RUN-SCRIPTS" / "ttiom.qw4"
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"], ["worktree", "add", "-q", str(wt)]):
        subprocess.run(git + args, check=True, capture_output=True)
    result, calls = call(tmp_path, wt, tool, "env", has_shared=False)
    assert result.returncode == 0, result.stderr
    own = tmp_path / "tmp" / "REMOTE-RUN-SCRIPTS--ttiom.qw4" / f"{tool.name}-venv"
    expected_cache = str(main / ".cswd" / "venv" / "golden-cache") if tool.name == "golden" else "unset"
    assert calls[-1] == Call(
        str(own),
        "unset",
        str(wt),
        "unset",
        f"run --project {wt}/tools/{tool.name} --locked {tool.entry} env",
        expected_cache,
    )


def test_the_fallback_says_why_the_shared_venv_failed_the_check(tmp_path, trees, tool):
    """R1-1: uv's own output of the failed check, not only "lacks this tree's locked packages"."""
    _, wt = trees
    result, _ = call(tmp_path, wt, tool, "env", check=1)
    assert result.returncode == 0, result.stderr
    assert "fake uv: the environment is outdated" in result.stderr


@pytest.mark.parametrize("check", [0, 1])
def test_a_worktree_never_syncs_the_shared_venv(tmp_path, trees, tool, check):
    """The regression: a Worktree's run re-pointed the shared venv's editable install at the Worktree."""
    main, wt = trees
    _, calls = call(tmp_path, wt, tool, "env", check=check)
    shared_calls = [c.args for c in calls if c.env == str(shared(main, tool))]
    assert shared_calls and all("--check" in a.split() or "--no-sync" in a.split() for a in shared_calls)


@pytest.mark.parametrize("tree", ["main", "wt"])
def test_run_passes_a_command_through_in_place_of_the_tool(tmp_path, trees, tool, tree):
    main, wt = trees
    root = main if tree == "main" else wt
    result, calls = call(tmp_path, root, tool, "run", "python", "-c", "x")
    assert result.returncode == 0, result.stderr
    assert calls[-1].args.endswith(" python -c x") and tool.entry not in calls[-1].args


def test_run_needs_a_command(tmp_path, trees, tool):
    main, _ = trees
    result, calls = call(tmp_path, main, tool, "run")
    assert result.returncode != 0 and "run needs a command" in result.stderr
    assert calls == []
