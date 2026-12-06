# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's part of the store; the store itself is tested in python/tests/test_refdata.py."""

import os
import subprocess
import sys

import pytest

from ttiom_golden import store


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    return tmp_path / "refdata"


def test_verify_passes_on_written_sets_and_readme(root):
    store.write_set("kernels/demo", {}, {"cases": []}, root=root, source="golden")
    store.write_readme("# refdata\n")
    store.write_readme("# refdata, again\n")

    assert store.verify(root) == 2
    assert (root / "README.md").read_text() == "# refdata, again\n"
    assert sum("README.md" in line for line in (root / "SHA256SUMS").read_text().splitlines()) == 1


def test_commit_marks_a_dirty_tree(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "f").write_text("1")
    git("add", "f")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True, text=True).stdout

    assert store.commit(tmp_path) == head.strip()
    (tmp_path / "f").write_text("2")
    assert store.commit(tmp_path) == head.strip() + "-dirty"


def test_the_capture_sources_are_tools_golden_and_python_src_ttiom(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    files = [tmp_path / "tools/golden/a.py", tmp_path / "python/src/ttiom/ref/b.py", tmp_path / "docs/c.md"]
    for f in files:
        f.parent.mkdir(parents=True)
        f.write_text("1")
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")

    assert not store.golden_tree_dirty(tmp_path)
    files[2].write_text("2")
    assert not store.golden_tree_dirty(tmp_path)
    files[1].write_text("2")
    assert store.golden_tree_dirty(tmp_path)
    git("checkout", "--", ".")
    (tmp_path / "tools/golden/new.py").write_text("")
    assert store.golden_tree_dirty(tmp_path)


def test_importing_from_another_tree_than_ttiom_golden_tree_raises(tmp_path):
    src = str(store.REPO / "tools" / "golden" / "src")
    code = f"import sys; sys.path.insert(0, {src!r}); import ttiom_golden; print(ttiom_golden.REPO)"
    env = {k: v for k, v in os.environ.items() if k != "TTIOM_GOLDEN_TREE"}

    ok = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env=env | {"TTIOM_GOLDEN_TREE": str(store.REPO)},
        capture_output=True,
        text=True,
    )
    bad = subprocess.run(
        [sys.executable, "-I", "-c", code],
        env=env | {"TTIOM_GOLDEN_TREE": str(tmp_path)},
        capture_output=True,
        text=True,
    )
    unset = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)

    assert ok.returncode == 0 and ok.stdout.strip() == str(store.REPO), ok.stderr
    assert bad.returncode != 0 and f"TTIOM_GOLDEN_TREE={tmp_path}" in bad.stderr
    assert unset.returncode == 0, unset.stderr
