# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance/agent_task.py's no-harness-left check: a harness process running before the run is
named as pre-existing and not counted; one started during the run and left running fails the check. The
"harness" is a symlinked `sleep`; no harness CLI runs."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "server-acceptance"))

import agent_task  # noqa: E402
from serverrun import Report  # noqa: E402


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
