# SPDX-License-Identifier: Apache-2.0
"""No tracked file outside the docs and third_party/ names the local checkouts of upstream repos (docs/TESTING_MANUAL.md
§ Running tests): a test or tool that read them would change with every pull there. Upstream files that tests need are
copied to third_party/<Repo>/ instead."""

import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# the checkout directory's name followed or preceded by a path separator; split so this file does not match itself
PATTERN = r"ttiom\.ref" + "/|/" + r"ttiom\.ref\b"
_REGEX = re.compile(PATTERN)
_PRUNED = {
    "third_party",
    ".git",
    ".cswd",
    ".cache",
    "generated",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
}


def _git_hits(repo: Path) -> list[str]:
    grep = ["git", "-C", str(repo), "grep", "-nE", PATTERN, "--", ":!*.md", ":!third_party/"]
    p = subprocess.run(grep, capture_output=True, text=True)
    assert p.returncode in (0, 1), p.stderr
    return p.stdout.splitlines() if p.returncode == 0 else []


def _scan_hits(repo: Path) -> list[str]:
    hits = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d not in _PRUNED and not d.startswith(("build", "cmake-build-")))
        for name in sorted(files):
            path = Path(root) / name
            if path.suffix == ".md":
                continue
            raw = path.read_bytes()
            if b"\0" in raw[:8192]:
                continue
            rel = path.relative_to(repo).as_posix()
            for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                if _REGEX.search(line):
                    hits.append(f"{rel}:{lineno}:{line}")
    return hits


def _hits(repo: Path) -> list[str]:
    return _git_hits(repo) if (repo / ".git").exists() else _scan_hits(repo)


def test_no_tracked_file_names_the_upstream_checkouts():
    hits = _hits(REPO)
    assert not hits, "files name the upstream checkouts; copy what they read to third_party/:\n" + "\n".join(hits)


def test_scan_hits_finds_match_and_skips_markdown_and_ignored_dirs(tmp_path):
    mirror = tmp_path / "mirror"
    (mirror / "src").mkdir(parents=True)
    (mirror / "docs").mkdir()
    (mirror / "third_party").mkdir()
    (mirror / "build").mkdir()
    (mirror / "docs" / "note.md").write_text("ttiom" + ".ref/ok\n")
    (mirror / "third_party" / "ext.py").write_text("ttiom" + ".ref/ok\n")
    (mirror / "build" / "gen.txt").write_text("ttiom" + ".ref/ok\n")
    (mirror / "src" / "bin.dat").write_bytes(b"\x00ttiom" + b".ref/bin")
    (mirror / "src" / "bad.py").write_text("p = '/x/ttiom" + ".ref/foo'\n")
    assert _hits(mirror) == ["src/bad.py:1:p = '/x/ttiom" + ".ref/foo'"]

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "bad.py").write_text("p = '/x/ttiom" + ".ref/bar'\n")
    for args in (["init", "-q"], ["add", "src/bad.py"], ["commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True)
    assert _hits(repo) == ["src/bad.py:1:p = '/x/ttiom" + ".ref/bar'"]
