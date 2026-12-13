# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance/agent_task.py's no-harness-left check: a harness process running before the run is
named as pre-existing and not counted; one started during the run and left running fails the check. The
"harness" is a symlinked `sleep`; no harness CLI runs."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "server-acceptance"))

import agent_task  # noqa: E402
import serverrun  # noqa: E402
from serverrun import Report  # noqa: E402

from ttiom import paths  # noqa: E402


@pytest.fixture
def harness(tmp_path):
    exe = tmp_path / "fake-harness"
    exe.symlink_to(shutil.which("sleep"))
    procs: list[subprocess.Popen] = []

    def start() -> subprocess.Popen:
        p = subprocess.Popen([str(exe), "60"])
        procs.append(p)
        return p

    yield str(exe), start
    for p in procs:
        p.kill()
        p.wait()


def check(exe: str, before: set[int]) -> tuple[bool, dict]:
    report = Report(say=lambda _: None)
    ok = agent_task.harness_left_check(report, exe, before)
    return ok, report.results[0]


def test_pre_existing_harness_is_not_counted(harness):
    exe, start = harness
    p1 = start()
    before = agent_task.harness_pids(exe)
    assert p1.pid in before
    ok, r = check(exe, before)
    assert ok and r["check"] == "no-harness-left" and r["result"] == "PASS"
    assert r["detail"].startswith("none; pre-existing, not counted: ")
    assert f'"pid": {p1.pid}' in r["detail"]


def test_harness_left_by_the_run_fails(harness):
    exe, start = harness
    p1 = start()
    before = agent_task.harness_pids(exe)
    p2 = start()
    ok, r = check(exe, before)
    assert not ok and r["result"] == "FAIL"
    left, pre = r["detail"].split("; pre-existing, not counted: ")
    assert left == f'["{exe} 60"]'
    assert f'"pid": {p1.pid}' in pre and f'"pid": {p2.pid}' not in pre


def test_no_harness_running(harness):
    exe, _ = harness
    ok, r = check(exe, agent_task.harness_pids(exe))
    assert ok and r["detail"] == "none"


def test_only_processes_in_the_clone_count(harness, tmp_path):
    exe, start = harness
    before = agent_task.harness_pids(exe)
    start()  # works in the test's cwd, not in the clone
    report = Report(say=lambda _: None)
    clone = tmp_path / "clone"
    clone.mkdir()
    assert agent_task.harness_left_check(report, exe, before, clone)
    assert not agent_task.harness_left_check(report, exe, before, Path.cwd())


def test_omp_config_compacts_without_speculative_summaries():
    harness = agent_task.make_harness("omp", "local", "http://127.0.0.1:1/v1", "deepseek-v4.1-flash")
    config = harness.home_files[".omp/agent/config.yml"]
    assert config.count("\ncompaction:\n") == 1
    assert "\ncompaction:\n  asyncEnabled: false\n" in config
    assert any("compaction.asyncEnabled: false" in s for s in harness.settings)


def test_opencode_config_compacts_without_background_summaries():
    harness = agent_task.make_harness("opencode", "local", "http://127.0.0.1:1/v1", "deepseek-v4.1-flash")
    config = json.loads(harness.home_files[".config/opencode/opencode.json"])
    assert config["compaction"] == {"background": False}
    assert any("compaction.background: false" in s for s in harness.settings)


def test_a_fake_run_skips_failed_content_checks_only():
    main = Report(say=lambda _: None)
    sub = agent_task.PartReport(main, "task", fake=True)
    sub.check("result-sum", False)
    sub.check("access-200", False)
    sub.check("tool-read", True)
    assert [(r["check"], r["result"]) for r in main.results] == [
        ("task/result-sum", "SKIP (fake)"),
        ("task/access-200", "FAIL"),
        ("task/tool-read", "PASS"),
    ]
    device = agent_task.PartReport(Report(say=lambda _: None), "task")
    device.check("result-sum", False)
    assert device.main.results[0]["result"] == "FAIL"


def test_opencode_long_prefill_attaches_the_file():
    # opencode 2.3.2 ignores stdin when the message is an argument (run 5: a 9,358-token prompt, the model grepped
    # the file instead), so the file goes in by --file, as 003-SERVER/ACCEPTANCE/HARNESSES spec § Long-prefill input
    h = agent_task.Harness("opencode", Path("/x/opencode"), "m", {}, [])
    argv, stdin = h.argv("long-prefill", "docs/formats.md")
    assert stdin is None
    assert argv[argv.index("--file") + 1] == "docs/formats.md"
    assert argv[-1] == agent_task.prompt("long-prefill", "docs/formats.md")
    argv, stdin = h.argv("task", "docs/architecture.md")
    assert stdin is None and "--file" not in argv


def test_the_long_prefill_question_names_its_file():
    # plan.md Decision 9: docs/architecture.md (139,611 Qwen tokens) is past Qwen's context; docs/formats.md is the
    # default, and the question asks for its fifth `##` section, whatever the file
    q = agent_task.prompt("long-prefill", "docs/formats.md")
    assert "docs/formats.md" in q and "fifth `##` section" in q
    assert agent_task.DEFAULT_PREFILL_FILE == "docs/formats.md"


def prefill_log(tmp_path, data, prompt_tokens=52000, prefill_ms=55000.0, sends=1):
    """A server log of one streamed Chat Completions Request (sent `sends` times on one connection), its SSE pieces
    `data` as (t, piece), and its access line."""
    lines = []
    for _ in range(sends):
        lines.append(
            {
                "type": "traffic",
                "conn": 1,
                "t": 0.0,
                "dir": "in",
                "method": "POST",
                "path": "/v1/chat/completions",
                "body": '{"stream": true}',
            }
        )
        lines.append({"type": "traffic", "conn": 1, "t": 0.1, "dir": "out", "status": 200})
        lines += [{"type": "traffic", "conn": 1, "t": t, "dir": "out", "data": piece} for t, piece in data]
        lines.append(
            {
                "type": "access",
                "conn": 1,
                "method": "POST",
                "path": "/v1/chat/completions",
                "status": 200,
                "prompt_tokens": prompt_tokens,
                "prefill_ms": prefill_ms,
                "finish_reason": "stop",
                "id": "x",
            }
        )
    log = tmp_path / "server.log"
    log.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return log


OUTPUT = 'data: {"choices": [{"index": 0, "delta": {"content": "Coded Pack"}}]}\n\n'


def prefill_results(log):
    report = Report(say=lambda _: None)
    agent_task.check_long_prefill(log, 0, None, report)
    return {r["check"]: r for r in report.results}


def test_long_prefill_passes_with_a_keepalive_before_the_first_output(tmp_path):
    # plan.md Decision 9: no prefill_ms bound; a keep-alive (stream.keepalive_s 15) before the first output shows
    # the harness waited silently past it, and prefill_ms is reported
    r = prefill_results(prefill_log(tmp_path, [(15.0, ": keep-alive\n\n"), (55.0, OUTPUT)]))
    assert r["prefill-request"]["result"] == "PASS"
    assert '"prefill_ms": 55000.0' in r["prefill-request"]["detail"]
    assert r["prefill-keepalive"]["result"] == "PASS"
    assert r["no-retry"]["result"] == "PASS"


def test_long_prefill_fails_without_a_keepalive_before_the_first_output(tmp_path):
    r = prefill_results(prefill_log(tmp_path, [(5.0, OUTPUT), (20.0, ": keep-alive\n\n")]))
    assert r["prefill-keepalive"]["result"] == "FAIL"


def test_long_prefill_fails_on_a_short_prompt_or_a_retry(tmp_path):
    r = prefill_results(prefill_log(tmp_path, [(15.0, ": keep-alive\n\n"), (16.0, OUTPUT)], prompt_tokens=9358))
    assert r["prefill-request"]["result"] == "FAIL"
    r = prefill_results(prefill_log(tmp_path, [(15.0, ": keep-alive\n\n"), (16.0, OUTPUT)], sends=2))
    assert r["no-retry"]["result"] == "FAIL"


# -- scratch_root() checkout naming ----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rel_parts", "expected"),
    [
        (
            (".cswtmp", "ttiom", "SERVER-ACCEPTANCE-CHECKOUT-NAME", "ttiom.qw4"),
            "SERVER-ACCEPTANCE-CHECKOUT-NAME--ttiom.qw4",
        ),
        ((".cswtmp", "ttiom", "007-QWEN4-35B", "SUB", "ttiom.ds41"), "007-QWEN4-35B--SUB--ttiom.ds41"),
        (
            (".cswd", "work", "SERVER-ACCEPTANCE-CHECKOUT-NAME", "ttiom.qw4"),
            "SERVER-ACCEPTANCE-CHECKOUT-NAME--ttiom.qw4",
        ),
        ((".cswd", "work", "007-QWEN4-35B", "SUB", "ttiom.ds41"), "007-QWEN4-35B--SUB--ttiom.ds41"),
        (("src", "ttiom.qw4"), "ttiom.qw4"),
    ],
)
def test_scratch_root_flattens_csw_worktrees_and_mirrors(tmp_path, monkeypatch, rel_parts, expected):
    checkout = tmp_path.joinpath(*rel_parts)
    checkout.mkdir(parents=True)
    monkeypatch.setattr(serverrun, "REPO", checkout)
    monkeypatch.setenv("TTIOM_TMP_DIR", str(tmp_path / "tmp"))
    assert agent_task.scratch_root() == tmp_path / "tmp" / expected / "server-acceptance"


def test_scratch_root_handles_unset_empty_and_tilde_tmp_dir(tmp_path, monkeypatch):
    checkout = tmp_path / "src" / "ttiom.qw4"
    checkout.mkdir(parents=True)
    monkeypatch.setattr(serverrun, "REPO", checkout)
    monkeypatch.delenv("TTIOM_TMP_DIR", raising=False)
    assert agent_task.scratch_root() == Path("/tmp") / "ttiom.qw4" / "server-acceptance"

    monkeypatch.setenv("TTIOM_TMP_DIR", "")
    assert agent_task.scratch_root() == Path("/tmp") / "ttiom.qw4" / "server-acceptance"

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TTIOM_TMP_DIR", "~/tmp-root")
    assert agent_task.scratch_root() == tmp_path / "home" / "tmp-root" / "ttiom.qw4" / "server-acceptance"


def test_scratch_root_matches_paths_checkout_name_and_clean_tmp(tmp_path, monkeypatch):
    live_tmp = tmp_path / "live-tmp"
    monkeypatch.setenv("TTIOM_TMP_DIR", str(live_tmp))
    assert agent_task.scratch_root() == live_tmp / paths.checkout_name(ROOT) / "server-acceptance"

    env_file = tmp_path / "empty.env"
    env_file.write_text("")
    sh_env = {k: v for k, v in os.environ.items() if not k.startswith(("TTIOM_", "GIT_"))}
    sh_env["TTIOM_ENV"] = str(env_file)
    sh_res = subprocess.run(
        ["bash", "-c", '. scripts/lib/machine.sh; printf %s "$checkout_name"'],
        cwd=ROOT,
        env=sh_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert agent_task.scratch_root().parent.name == sh_res.stdout

    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISSUE" / "ttiom.qw4"
    (mirror / "scripts").mkdir(parents=True)
    clean_tmp = mirror / "scripts" / "clean-tmp"
    clean_tmp.write_bytes((ROOT / "scripts" / "clean-tmp").read_bytes())
    clean_tmp.chmod(0o755)
    monkeypatch.setattr(serverrun, "REPO", mirror)
    tmp_base = tmp_path / "clean-tmp"
    monkeypatch.setenv("TTIOM_TMP_DIR", str(tmp_base))
    scratch = agent_task.scratch_root()
    scratch.mkdir(parents=True)
    (scratch / "marker.txt").write_text("x\n")
    clean_env = dict(sh_env, TTIOM_TMP_DIR=str(tmp_base))
    res = subprocess.run([str(clean_tmp)], cwd=tmp_path, env=clean_env, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    assert not scratch.parent.exists()


# -- make_clone() in Mirrors and git repos ---------------------------------------------------------------------------
def _git_run(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _init_git_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git_run(repo, "init")
    _git_run(repo, "config", "user.email", "test@example.com")
    _git_run(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("v1\n")
    _git_run(repo, "add", "tracked.txt")
    _git_run(repo, "commit", "-m", "v1")
    return _git_run(repo, "rev-parse", "HEAD")


def test_make_clone_in_gitless_mirror_copies_tree_without_enclosing_git(tmp_path, monkeypatch):
    _init_git_repo(tmp_path)
    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISS" / "ttiom.qw4"
    files = {
        "docs/formats.md": "formats\n",
        "src/engine/build_info.hpp": "// info\n",
        "python/src/ttiom/convert/build.py": "# build\n",
        "third_party/openresponses/src/generated/schema.ts": "// schema\n",
        "build/ttiom": "bin",
        "build-fullcheck/log.txt": "log",
        "cmake-build-debug/x": "x",
        "python/.venv/lib/x": "venv",
        "generated/tt_log.txt": "root gen",
        "acceptance-task/old.txt": "old",
        "node_modules/pkg/x": "nm",
        "CMakeUserPresets.json": "{}",
        ".cache/x": "c",
        ".pytest_cache/x": "p",
        ".ruff_cache/x": "r",
        "__pycache__/x.pyc": "py",
    }
    for rel, content in files.items():
        p = mirror / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    (mirror / "docs" / "link.md").symlink_to("formats.md")

    monkeypatch.setattr(serverrun, "REPO", mirror)
    dest = tmp_path / "clone"
    agent_task.make_clone(dest, "unknown")

    assert (dest / "docs" / "formats.md").read_text() == "formats\n"
    assert (dest / "docs" / "link.md").is_symlink()
    assert (dest / "src" / "engine" / "build_info.hpp").is_file()
    assert (dest / "python" / "src" / "ttiom" / "convert" / "build.py").is_file()
    assert (dest / "third_party" / "openresponses" / "src" / "generated" / "schema.ts").is_file()
    assert not (dest / "tracked.txt").exists()
    for pruned in (
        "build",
        "build-fullcheck",
        "cmake-build-debug",
        "python/.venv",
        "generated",
        "acceptance-task",
        "node_modules",
        "CMakeUserPresets.json",
        ".cache",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
    ):
        assert not (dest / pruned).exists(), f"{pruned} should be pruned"

    for commit in ("HEAD", ""):
        agent_task.make_clone(dest, commit)
        assert (dest / "docs" / "formats.md").is_file()

    nested_dest = mirror / "scratch-dest"
    agent_task.make_clone(nested_dest, "unknown")
    assert (nested_dest / "docs" / "formats.md").is_file()
    assert not (nested_dest / "scratch-dest").exists()


def test_make_clone_in_gitless_mirror_refuses_explicit_sha(tmp_path, monkeypatch):
    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISS" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    monkeypatch.setattr(serverrun, "REPO", mirror)
    dest = tmp_path / "clone"
    dest.mkdir()
    marker = dest / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(serverrun.RunError):
        agent_task.make_clone(dest, "deadbeef")
    assert marker.read_text() == "keep"


def test_make_clone_in_git_repo_checks_out_detached_head(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    sha1 = _init_git_repo(repo)
    (repo / "tracked.txt").write_text("v2\n")
    _git_run(repo, "add", "tracked.txt")
    _git_run(repo, "commit", "-m", "v2")
    monkeypatch.setattr(serverrun, "REPO", repo)

    dest = tmp_path / "clone"
    agent_task.make_clone(dest, sha1)
    assert (dest / ".git").exists()
    assert agent_task.git("rev-parse", "HEAD", cwd=dest) == sha1
    assert (dest / "tracked.txt").read_text() == "v1\n"
