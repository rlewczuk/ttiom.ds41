# SPDX-License-Identifier: Apache-2.0
"""scripts/clean-tmp, copied into a scratch repository (a main checkout and a Worktree) and run with a scratch env
file, from outside both checkouts."""

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "clean-tmp"


@dataclass
class Repo:
    tmp: Path  # TTIOM_TMP_DIR
    main: Path
    worktree: Path
    env: dict[str, str]

    def run(self, checkout, *args, env=None):
        return subprocess.run(
            [str(checkout / "scripts" / "clean-tmp"), *args],
            cwd=self.tmp.parent,
            env=self.env if env is None else env,
            capture_output=True,
            text=True,
            timeout=45,
        )


def git(*args, cwd):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path):
    main, worktree, tmp = tmp_path / "main", tmp_path / "wt-a", tmp_path / "tmp"
    main.mkdir()
    git("init", "-q", "-b", "main", cwd=main)
    git("commit", "-q", "--allow-empty", "-m", "start", cwd=main)
    git("worktree", "add", "-q", "--detach", str(worktree), cwd=main)
    for checkout in (main, worktree):
        (checkout / "scripts").mkdir()
        (checkout / "scripts" / "clean-tmp").write_bytes(SCRIPT.read_bytes())
        (checkout / "scripts" / "clean-tmp").chmod(0o755)
    for name in ("main", "wt-a", "gone"):
        (tmp / name / "pytest-of-u" / "pytest-0").mkdir(parents=True)
    env_file = tmp_path / "machine.env"
    env_file.write_text(f"TTIOM_TMP_DIR={tmp}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TTIOM_", "GIT_"))}
    env["TTIOM_ENV"] = str(env_file)
    return Repo(tmp, main, worktree, env)


def left(repo):
    return sorted(p.name for p in repo.tmp.iterdir())


def test_removes_its_own_checkouts_directory_only(repo):
    result = repo.run(repo.worktree)
    assert result.returncode == 0, result.stderr
    assert left(repo) == ["gone", "main"]


def test_nothing_to_remove_exits_0(repo):
    assert repo.run(repo.worktree).returncode == 0
    assert repo.run(repo.worktree).returncode == 0


def test_refuses_the_main_checkouts_directory(repo):
    result = repo.run(repo.main)
    assert result.returncode == 64
    assert result.stderr.startswith("clean-tmp: ")
    assert left(repo) == ["gone", "main", "wt-a"]


def test_refuses_a_checkout_named_like_the_main_checkout(repo, tmp_path):
    twin = tmp_path / "elsewhere" / "main"
    git("worktree", "add", "-q", "--detach", str(twin), cwd=repo.main)
    (twin / "scripts").mkdir()
    (twin / "scripts" / "clean-tmp").write_bytes(SCRIPT.read_bytes())
    (twin / "scripts" / "clean-tmp").chmod(0o755)
    result = repo.run(twin)
    assert result.returncode == 64
    assert left(repo) == ["gone", "main", "wt-a"]


@pytest.mark.parametrize("arg", ["gone", "pytest-of-u", "main", ".."])
def test_refuses_any_argument_but_help(repo, arg):
    """No form names another directory: TTIOM_TMP_DIR's other entries may be the user's."""
    (repo.tmp / "pytest-of-u").mkdir()
    result = repo.run(repo.worktree, arg)
    assert result.returncode == 64
    assert result.stderr.startswith("clean-tmp: ")
    assert left(repo) == ["gone", "main", "pytest-of-u", "wt-a"]


def test_a_working_directory_inside_keeps_it_and_exits_75_naming_the_process(repo):
    inside = repo.tmp / "wt-a" / "pytest-of-u" / "pytest-0"
    with subprocess.Popen(["sleep", "30"], cwd=inside) as sleeper:
        try:
            result = repo.run(repo.worktree)
        finally:
            sleeper.kill()
    assert result.returncode == 75
    assert f"{sleeper.pid} sleep 30" in result.stderr
    assert inside.is_dir()


@pytest.mark.parametrize("spelling", ["trailing slash", "symlink"])
def test_a_user_is_found_whatever_the_spelling_of_tmp_dir(repo, spelling):
    """/proc shows canonical paths; TTIOM_TMP_DIR may be any spelling of the directory."""
    if spelling == "symlink":
        (repo.tmp.parent / "tmp-link").symlink_to(repo.tmp)
        tmp_dir = str(repo.tmp.parent / "tmp-link")
    else:
        tmp_dir = f"{repo.tmp}/"
    inside = repo.tmp / "wt-a" / "pytest-of-u"
    with subprocess.Popen(["sleep", "30"], cwd=inside) as sleeper:
        try:
            result = repo.run(repo.worktree, env=repo.env | {"TTIOM_TMP_DIR": tmp_dir})
        finally:
            sleeper.kill()
    assert result.returncode == 75, result.stderr
    assert inside.is_dir()


def test_an_open_file_inside_keeps_it_and_exits_75(repo):
    with open(repo.tmp / "wt-a" / "log", "w"):
        result = repo.run(repo.worktree)
    assert result.returncode == 75
    assert f"{os.getpid()} " in result.stderr
    assert left(repo) == ["gone", "main", "wt-a"]


def test_tmp_dir_unset_removes_nothing_and_exits_0(repo):
    result = repo.run(repo.worktree, env=repo.env | {"TTIOM_ENV": str(repo.tmp.parent / "none.env")})
    assert result.returncode == 0
    assert "TTIOM_TMP_DIR" in result.stderr
    assert left(repo) == ["gone", "main", "wt-a"]


# TTIOM_TEST_TMP_DIR (tmpfs, the ctest pytest entries' base): the checkout's directory there goes too, under the
# same rules, and nothing else under that base.
@pytest.fixture
def fast(repo):
    fast = repo.tmp.parent / "shm" / "ttiom-tests"
    for name in ("main", "wt-a", "gone"):
        (fast / name / "pytest-of-u" / "pytest-0").mkdir(parents=True)
    env_file = repo.tmp.parent / "fast.env"
    env_file.write_text(f"TTIOM_TMP_DIR={repo.tmp}\nTTIOM_TEST_TMP_DIR={fast}\n")
    repo.env["TTIOM_ENV"] = str(env_file)
    return fast


def test_removes_its_own_directory_under_the_test_tmp_dir_too(repo, fast):
    result = repo.run(repo.worktree)
    assert result.returncode == 0, result.stderr
    assert left(repo) == ["gone", "main"]
    assert sorted(p.name for p in fast.iterdir()) == ["gone", "main"]
    assert sorted(p.name for p in fast.parent.iterdir()) == ["ttiom-tests"]


def test_a_user_under_the_test_tmp_dir_keeps_both_and_exits_75(repo, fast):
    inside = fast / "wt-a" / "pytest-of-u"
    with subprocess.Popen(["sleep", "30"], cwd=inside) as sleeper:
        try:
            result = repo.run(repo.worktree)
        finally:
            sleeper.kill()
    assert result.returncode == 75, result.stderr
    assert f"{sleeper.pid} sleep 30" in result.stderr
    assert inside.is_dir()
    assert left(repo) == ["gone", "main", "wt-a"]


def test_only_the_test_tmp_dir_set_removes_that_one(repo, fast):
    env_file = repo.tmp.parent / "only-fast.env"
    env_file.write_text(f"TTIOM_TEST_TMP_DIR={fast}\n")
    result = repo.run(repo.worktree, env=repo.env | {"TTIOM_ENV": str(env_file)})
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in fast.iterdir()) == ["gone", "main"]
    assert left(repo) == ["gone", "main", "wt-a"]


def test_refuses_the_main_checkout_under_the_test_tmp_dir_too(repo, fast):
    assert repo.run(repo.main).returncode == 64
    assert sorted(p.name for p in fast.iterdir()) == ["gone", "main", "wt-a"]


# Write-once refdata sets (ttiom.refdata: files 0444, directories 0555) in test temp dirs: rm -rf alone cannot
# unlink inside a 0555 directory. clean-tmp gives the owner write permission back on its own directories, never
# through a symlink.
def test_removes_write_once_refdata_sets(repo, fast):
    import torch

    from ttiom.refdata import write_set

    for base in (repo.tmp, fast):
        root = base / "wt-a" / "pytest-of-u" / "pytest-0" / "golden0" / "refdata"
        write_set(
            "model/tiny/s", {"a": ({"x": torch.zeros(2)}, {}), "d/b": ({"x": torch.ones(2)}, {})},
            {"set": "model/tiny/s"}, root=root, source="test",
        )  # fmt: skip
        assert not os.access(root / "model" / "tiny" / "s" / "d", os.W_OK)
    result = repo.run(repo.worktree)
    assert result.returncode == 0, result.stderr
    assert left(repo) == ["gone", "main"]
    assert sorted(p.name for p in fast.iterdir()) == ["gone", "main"]


def read_only_tree(path):
    path.mkdir()
    (path / "f").write_text("x")
    (path / "f").chmod(0o444)
    path.chmod(0o555)


@pytest.fixture
def outside(tmp_path):
    """A read-only directory outside the temp dirs (as real refdata is); writable again at teardown so
    tmp_path's cleanup works."""
    outside = tmp_path / "outside"
    read_only_tree(outside)
    yield outside
    outside.chmod(0o755)


def assert_untouched(outside):
    assert outside.stat().st_mode & 0o777 == 0o555
    assert (outside / "f").stat().st_mode & 0o777 == 0o444


def test_never_chmods_through_a_symlink_inside(repo, outside):
    inside = repo.tmp / "wt-a" / "pytest-of-u" / "pytest-0"
    (inside / "link").symlink_to(outside)
    read_only_tree(inside / "own")  # forces the chmod pass to run in this tree
    result = repo.run(repo.worktree)
    assert result.returncode == 0, result.stderr
    assert left(repo) == ["gone", "main"]
    assert_untouched(outside)


def test_never_chmods_through_a_symlinked_checkout_entry(repo, outside):
    shutil.rmtree(repo.tmp / "wt-a")
    (repo.tmp / "wt-a").symlink_to(outside)
    result = repo.run(repo.worktree)
    assert result.returncode == 0, result.stderr
    assert left(repo) == ["gone", "main"]
    assert_untouched(outside)


def _install_clean_tmp(checkout: Path) -> None:
    dst = checkout / "scripts" / "clean-tmp"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(SCRIPT.read_bytes())
    dst.chmod(0o755)


@pytest.mark.parametrize(
    ("rel", "expected"),
    [
        (".cswtmp/ttiom/REMOTE-RUN-SCRIPTS/ttiom.ds41", "REMOTE-RUN-SCRIPTS--ttiom.ds41"),
        (".cswtmp/ttiom/009-ISSUE/SUB/ttiom.ds41", "009-ISSUE--SUB--ttiom.ds41"),
    ],
)
def test_cleans_gitless_mirror_only_and_ignores_enclosing_git(tmp_path, rel, expected):
    git("init", "-q", cwd=tmp_path)  # enclosing outer git repo must never hijack a Mirror
    mirror = tmp_path / rel
    _install_clean_tmp(mirror)
    tmp = tmp_path / "tmp"
    fast = tmp_path / "shm" / "ttiom-tests"
    for base in (tmp, fast):
        for name in (expected, "OTHER--ttiom.ds41", "ttiom.ds41"):
            (base / name / "pytest-of-u").mkdir(parents=True)
    env_file = tmp_path / "machine.env"
    env_file.write_text(f"TTIOM_TMP_DIR={tmp}\nTTIOM_TEST_TMP_DIR={fast}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TTIOM_", "GIT_"))}
    env["TTIOM_ENV"] = str(env_file)
    result = subprocess.run(
        [str(mirror / "scripts" / "clean-tmp")], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in tmp.iterdir()) == ["OTHER--ttiom.ds41", "ttiom.ds41"]
    assert sorted(p.name for p in fast.iterdir()) == ["OTHER--ttiom.ds41", "ttiom.ds41"]


def test_cleans_csw_worktree_even_when_basename_matches_main_checkout(tmp_path):
    main = tmp_path / "src" / "ttiom.ds41"
    main.mkdir(parents=True)
    git("init", "-q", "-b", "main", cwd=main)
    git("commit", "-q", "--allow-empty", "-m", "start", cwd=main)
    wt = tmp_path / ".cswd" / "work" / "REMOTE-RUN-SCRIPTS" / "ttiom.ds41"
    git("worktree", "add", "-q", "--detach", str(wt), cwd=main)
    _install_clean_tmp(main)
    _install_clean_tmp(wt)

    tmp = tmp_path / "tmp"
    fast = tmp_path / "shm" / "ttiom-tests"
    for base in (tmp, fast):
        for name in ("REMOTE-RUN-SCRIPTS--ttiom.ds41", "OTHER--ttiom.ds41", "ttiom.ds41"):
            (base / name).mkdir(parents=True)
    env_file = tmp_path / "machine.env"
    env_file.write_text(f"TTIOM_TMP_DIR={tmp}\nTTIOM_TEST_TMP_DIR={fast}\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TTIOM_", "GIT_"))}
    env["TTIOM_ENV"] = str(env_file)

    main_res = subprocess.run([str(main / "scripts" / "clean-tmp")], cwd=tmp_path, env=env, capture_output=True)
    assert main_res.returncode == 64
    result = subprocess.run([str(wt / "scripts" / "clean-tmp")], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in tmp.iterdir()) == ["OTHER--ttiom.ds41", "ttiom.ds41"]
    assert sorted(p.name for p in fast.iterdir()) == ["OTHER--ttiom.ds41", "ttiom.ds41"]
