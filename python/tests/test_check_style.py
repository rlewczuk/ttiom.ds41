# SPDX-License-Identifier: Apache-2.0
"""scripts/check-style in both a git checkout and a git-less Mirror (including with an enclosing .git), with a fake uv
recording the clang-format and ruff calls."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check-style"

FAKE_UV = """#!/bin/sh
printf '%s\\n' "$*" >> "$FAKE_UV_LOG"
case "$*" in
    *"$FAIL_ON"*) exit 1 ;;
esac
exit 0
"""

PRUNED_DIRS = (
    "third_party",
    "build",
    "build-fullcheck",
    "cmake-build-debug",
    ".cswd",
    ".cache",
    "generated",
    "python/.venv",
    "tools/golden/.venv",
    "src/__pycache__",
)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def _populate_tree(root: Path) -> None:
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT, root / "scripts" / "check-style")
    (root / "scripts" / "check-style").chmod(0o755)
    for rel in (
        "src/a.cpp",
        "src/engine/build_info.hpp",
        "include/b.h",
        "test/c.cc",
        "test/d.hpp",
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("// ok\n")
    for d in PRUNED_DIRS:
        p = root / d / "ignored.cpp"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("// pruned\n")


def _run_check_style(tmp_path: Path, tree: Path, *args: str, fail_on: str = "__never__"):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    uv = bin_dir / "uv"
    uv.write_text(FAKE_UV)
    uv.chmod(0o755)
    log = tmp_path / "uv.log"
    log.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "FAKE_UV_LOG": str(log),
        "FAIL_ON": fail_on,
    }
    res = subprocess.run(
        [str(tree / "scripts" / "check-style"), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return res, calls


def _clang_files(calls: list[str], mode_flag: str) -> list[str]:
    prefix = f"run --project python --frozen clang-format {mode_flag} -- "
    [line] = [c for c in calls if "clang-format" in c]
    assert line.startswith(prefix), line
    return line.removeprefix(prefix).split()


def test_git_checkout_uses_git_ls_files_and_skips_untracked_and_deleted(tmp_path):
    repo = tmp_path / "repo"
    _populate_tree(repo)
    _git(repo, "init", "-q")
    _git(repo, "add", "src/a.cpp", "src/engine/build_info.hpp", "include/b.h", "third_party/ignored.cpp", "test/c.cc")
    _git(repo, "commit", "-qm", "init")
    (repo / "test/c.cc").unlink()  # tracked but deleted in the working tree
    (repo / "src/untracked.cpp").write_text("// untracked\n")

    res, calls = _run_check_style(tmp_path, repo)
    assert res.returncode == 0, res.stderr
    assert _clang_files(calls, "--dry-run --Werror") == [
        "include/b.h",
        "src/a.cpp",
        "src/engine/build_info.hpp",
    ]
    assert any("ruff check python " in c for c in calls)
    assert any("ruff format --check python " in c for c in calls)


@pytest.mark.parametrize(
    ("args", "clang_flag", "ruff_check", "ruff_format"),
    [
        ((), "--dry-run --Werror", "ruff check python ", "ruff format --check python "),
        (("--fix",), "-i", "ruff check --fix python ", "ruff format python "),
    ],
)
def test_gitless_mirror_scans_and_prunes_even_with_enclosing_git(tmp_path, args, clang_flag, ruff_check, ruff_format):
    _git(tmp_path, "init", "-q")  # enclosing outer .git (like ~/.git) must never hijack the Mirror
    mirror = tmp_path / ".cswtmp" / "ttiom" / "REMOTE-RUN-SCRIPTS" / "ttiom.ds41"
    _populate_tree(mirror)

    res, calls = _run_check_style(tmp_path, mirror, *args)
    assert res.returncode == 0, res.stderr
    assert _clang_files(calls, clang_flag) == [
        "include/b.h",
        "src/a.cpp",
        "src/engine/build_info.hpp",
        "test/c.cc",
        "test/d.hpp",
    ]
    assert any(ruff_check in c for c in calls)
    assert any(ruff_format in c for c in calls)


def test_check_style_runs_all_checks_and_reports_failing_tool(tmp_path):
    mirror = tmp_path / "mirror"
    _populate_tree(mirror)

    res, calls = _run_check_style(tmp_path, mirror, fail_on="clang-format")
    assert res.returncode == 1
    assert "check-style: FAIL clang-format" in res.stderr
    assert len(calls) == 3
