# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance's Model-neutral seams: the served name from `/v1/models`, the per-Model tables and client
entries of the real docs/SERVER.md, the harness configs built for one served name, the effort-line and penalty
checks on hand-made `engine_traffic` lines, and cache_report's `post-side` class and Tier summary. No server runs."""

import argparse
import http.server
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "server-acceptance"
sys.path.insert(0, str(TOOLS))

import agent_task  # noqa: E402
import cache_e2e  # noqa: E402
import cache_report as cr  # noqa: E402
import penalty_check  # noqa: E402
import serverrun  # noqa: E402

DEEPSEEK = "deepseek-v4.1-flash"
EFFORT_ROWS = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "none given"]


# -- the served name -------------------------------------------------------------------------------------------------
def test_served_model_reads_the_first_models_id():
    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            body = json.dumps({"object": "list", "data": [{"id": DEEPSEEK, "object": "model"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        assert serverrun.served_model(base, "k1") == DEEPSEEK
    finally:
        server.shutdown()
    assert seen == {"path": "/v1/models", "auth": "Bearer k1"}


def test_set_is_repeatable_and_appended_to_the_engine_set(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    serverrun.add_run_args(parser)
    args = parser.parse_args(["--set", "fake.eos_after=8", "--set", "sessions=1"])
    assert args.engine_set == ["fake.eos_after=8", "sessions=1"]
    assert parser.parse_args([]).engine_set == []
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    run = serverrun.Run("set-test", fake=True, fake_keys={"step_ms": 20}, engine_set=args.engine_set)
    assert run.build_config()["engine"]["set"] == ["fake.step_ms=20", "fake.eos_after=8", "sessions=1"]


def test_no_served_name_in_the_tools():
    for path in sorted(TOOLS.glob("*.py")):
        assert DEEPSEEK not in path.read_text(), f"{path.name} names {DEEPSEEK}"


def test_the_tool_project_does_not_depend_on_ttiom():
    deps = re.search(r"dependencies = \[(.*?)\]", (TOOLS / "pyproject.toml").read_text(), re.S).group(1)
    assert "ttiom" not in deps


# -- docs/SERVER.md's tables and entries -----------------------------------------------------------------------------
def test_effort_table_has_every_row():
    table = serverrun.effort_table()
    assert list(table) == EFFORT_ROWS
    for cells in table.values():
        assert DEEPSEEK in cells
    assert table["none"][DEEPSEEK] == (None, False)
    assert table["low"][DEEPSEEK] == ("Reasoning Effort: 50", True)
    assert table["none given"][DEEPSEEK] == ("Reasoning Effort: 75", True)


def test_sampling_table_has_both_modes():
    table = serverrun.sampling_table()
    assert DEEPSEEK in table
    assert set(table[DEEPSEEK]) == {"chat", "thinking"}
    assert table[DEEPSEEK]["chat"]["top_k"] is None


def test_client_entries():
    opencode = json.loads(serverrun.client_entry("### opencode", DEEPSEEK))
    assert opencode["limit"] == {"context": 131072, "output": 32768}
    omp = serverrun.client_entry("### omp", DEEPSEEK)
    assert omp.lstrip().startswith(f"- id: {DEEPSEEK}\n")
    assert omp.count("- id:") == 1
    assert "interleaved" not in opencode
    assert "thinkingFormat: openai" not in omp


# -- harness configs per served name ------------------------------------------------------------------------------
def test_opencode_config_holds_only_the_served_entry():
    harness = agent_task.make_harness("opencode", "local", "http://127.0.0.1:1/v1", DEEPSEEK)
    config = json.loads(harness.home_files[".config/opencode/opencode.json"])
    assert list(config["provider"]["ttiom"]["models"]) == [DEEPSEEK]
    assert config["model"] == config["small_model"] == f"ttiom/{DEEPSEEK}"
    argv, _ = harness.argv("task", "x")
    assert argv[1:3] == ["--standalone", "run"] and f"ttiom/{DEEPSEEK}" in argv
    assert harness.env == [agent_task.OPENCODE_NO_FETCH]


@pytest.mark.parametrize("case", ["local", "responses"])
def test_omp_models_yml_holds_only_the_served_entry(case):
    text = agent_task.omp_models_yml("http://127.0.0.1:1/v1", case, DEEPSEEK)
    assert re.findall(r"- id: (\S+)", text) == [DEEPSEEK]
    assert "baseUrl: http://127.0.0.1:1/v1" in text
    compat = re.findall(r"^ *compat: \{(.*)\}$", text, re.M)
    want = ["streamFirstEventTimeoutMs: 1800000", "streamIdleTimeoutMs: 1800000"] if case != "local" else []
    assert [k.strip() for c in compat for k in c.split(",")] == want
    assert len(compat) == (1 if want else 0)


def test_omp_config_and_flags_name_the_served_model():
    harness = agent_task.make_harness("omp", "local", "http://127.0.0.1:1/v1", DEEPSEEK)
    assert f"default: ttiom/{DEEPSEEK}\n" in harness.home_files[".omp/agent/config.yml"]
    assert (
        "disabledProviders: [llama.cpp, lm-studio, ollama, factory-droid,"
        in harness.home_files[".omp/agent/config.yml"]
    )
    assert agent_task.OMP_CODEX_VERSION_FILE in harness.home_files
    argv, _ = harness.argv("task", "x")
    assert argv[argv.index("--model") + 1] == DEEPSEEK


def test_cache_e2e_merges_its_compat_into_the_entry(tmp_path):
    _, files, _ = cache_e2e.harness_setup("omp-chat", "http://127.0.0.1:1/v1", tmp_path, False, DEEPSEEK)
    compat = re.findall(r"^ *compat: \{(.*)\}$", files[".omp/agent/models.yml"], re.M)
    assert len(compat) == 1
    assert "supportsPromptCacheKey: true" in compat[0]
    assert "thinkingFormat: openai" not in compat[0]


# -- effort lines on the engine's generate line ----------------------------------------------------------------------
def traffic(direction, event):
    return {"type": "engine_traffic", "dir": direction, "line": json.dumps(event)}


DEEPSEEK_LOW_GENERATE = {
    "type": "generate",
    "id": "b-7",
    "parts": [
        {"special": "<｜begin▁of▁sentence｜>"},
        {"special": "<｜System｜>"},
        "Reasoning Effort: 50 (range 1-100, default 75)",
        {"special": "<｜User｜>"},
        "What is 17 * 23?",
    ],
    "temperature": 1.0,
    "top_p": 1.0,
}
DEEPSEEK_CHAT_GENERATE = {
    "type": "generate",
    "id": "b-8",
    "parts": [{"special": "<｜begin▁of▁sentence｜>"}, {"special": "<｜User｜>"}, "What is 17 * 23?"],
    "temperature": 1.0,
    "top_p": 1.0,
}


def test_generate_line_and_effort_line_check():
    lines = [traffic("in", {"type": "count", "id": "b-7", "parts": []}), traffic("in", DEEPSEEK_LOW_GENERATE)]
    lines += [traffic("in", DEEPSEEK_CHAT_GENERATE), {"type": "access", "id": "b-7"}]
    table = serverrun.effort_table()
    ds_prefix = serverrun.effort_prefix([c[DEEPSEEK][0] for c in table.values() if c[DEEPSEEK][0]])
    assert ds_prefix == "Reasoning Effort: "
    ds_low = serverrun.prompt_text(serverrun.generate_line(lines, "b-7"))
    assert serverrun.effort_line_check(ds_low, table["low"][DEEPSEEK][0], ds_prefix)
    assert not serverrun.effort_line_check(ds_low, table["medium"][DEEPSEEK][0], ds_prefix)
    deepseek = serverrun.prompt_text(serverrun.generate_line(lines, "b-8"))
    assert serverrun.effort_line_check(deepseek, table["none"][DEEPSEEK][0], ds_prefix)
    assert not serverrun.effort_line_check(deepseek + "Reasoning Effort: 75 (range", None, ds_prefix)
    assert serverrun.generate_line(lines, "b-9") is None


# -- penalty_check's helpers -------------------------------------------------------------------------------------
def test_repeats_from_token_events():
    lines = [traffic("out", {"type": "token", "id": "b-1", "token": t, "text": "x"}) for t in (5, 6, 5, 5, 7)]
    lines += [traffic("out", {"type": "token", "id": "b-2", "token": 5, "text": "x"})]
    lines += [traffic("out", {"type": "final", "id": "b-1", "finish_reason": "length"})]
    ids = penalty_check.completion_ids(lines, "b-1")
    assert ids == [5, 6, 5, 5, 7]
    assert penalty_check.repeats(ids) == 2
    assert penalty_check.repeats([]) == 0


def test_repetition_prompt_only_when_the_story_misses_the_precondition():
    m = penalty_check.MIN_REPEATS
    assert not penalty_check.use_repetition_prompt(False, m)
    assert penalty_check.use_repetition_prompt(False, m - 1)
    assert penalty_check.use_repetition_prompt(True, m + 10)


def test_penalty_fields_present_only_when_nonzero():
    assert penalty_check.penalty_fields_ok({"temperature": 0}, 0, 0)
    assert penalty_check.penalty_fields_ok({"frequency_penalty": 2}, 2, 0)
    assert not penalty_check.penalty_fields_ok({"frequency_penalty": 2, "presence_penalty": 0}, 2, 0)
    assert not penalty_check.penalty_fields_ok({}, 0, 2)


def test_defaults_against_the_sampling_table():
    table = serverrun.sampling_table()
    assert penalty_check.defaults_diff({"temperature": 1.0, "top_p": 1.0}, table[DEEPSEEK]["chat"]) == []
    assert penalty_check.defaults_diff({"temperature": 1.0, "top_p": 1.0, "top_k": 20}, table[DEEPSEEK]["chat"]) == [
        "top_k 20 (table –)"
    ]


def test_overridden_ids_from_the_engine_warnings():
    warn = {"type": "warning", "code": "sampling_overridden", "message": "b-3: Reproducible Mode samples greedily"}
    lines = [traffic("err", warn), traffic("err", {"type": "diag", "id": "b-4"})]
    assert penalty_check.overridden_ids(lines) == {"b-3"}


# -- cache_report: the side Request and the Tiers ------------------------------------------------------------------
def access(conn, t, rid, system, prompt, cached, tier, restore_ms):
    body = json.dumps({"messages": [{"role": "system", "content": system}, {"role": "user", "content": "x"}]})
    return [
        {"t": t, "type": "traffic", "conn": conn, "dir": "in", "method": "POST", "path": "/v1/chat/completions",
         "body": body},
        {"t": t + 1, "type": "access", "conn": conn, "id": rid, "method": "POST", "path": "/v1/chat/completions",
         "status": 200, "prompt_tokens": prompt, "completion_tokens": 10, "cached_tokens": cached,
         "cache_tier": tier, "restore_ms": restore_ms},
    ]  # fmt: skip


def test_post_side_is_counted_and_tiers_are_summarized():
    lines = access(1, 10, "b-1", "agent", 1000, 0, None, None)
    lines += access(2, 20, "b-2", "agent", 1100, 1000, "device", 1.0)
    lines += access(3, 30, "b-3", "You summarize text.", 2000, 0, None, None)
    lines += access(4, 40, "b-4", "agent", 1200, 1100, "host", 50.0)
    lines += access(5, 60, "b-5", "agent", 1300, 1200, "ssd", 300.0)
    lines += access(6, 70, "b-6", "agent", 1400, 1300, "device", 3.0)
    events = [
        {"t": 29, "event": "side_start"},
        {"t": 35, "event": "side_end"},
        {"t": 50, "event": "restart_start"},
        {"t": 55, "event": "restart_end"},
    ]
    result = cr.analyze(lines, events, [], [])
    assert [r["cls"] for r in result["requests"]] == ["main", "main", "side", "post-side", "post-restart", "main"]
    assert result["hit_ratio"]["requests"] == 4  # the first main is not counted, the side Request never
    assert result["tiers"] == {
        "device": {"requests": 2, "counted": 2, "cached": 2300, "restore_ms_median": 2.0},
        "host": {"requests": 1, "counted": 1, "cached": 1100, "restore_ms_median": 50.0},
        "miss": {"requests": 2, "counted": 0, "cached": 0, "restore_ms_median": None},
        "ssd": {"requests": 1, "counted": 1, "cached": 1200, "restore_ms_median": 300.0},
    }
    assert result["tier_checks"] == [
        {"check": "post-side", "n": 4, "id": "b-4", "tier": "host", "cached_tokens": 1100},
        {"check": "post-restart", "n": 5, "id": "b-5", "tier": "ssd", "cached_tokens": 1200},
    ]
    report = cr.render_report(result, {"name": "x"})
    assert "| host | 1 | 1 | 1100 | 50 |" in report
    assert "- post-side: #4 `b-4` tier host, cached 1100" in report


# -- checkout_name() and git_state() ---------------------------------------------------------------------------------
def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("v1\n")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-m", "init")
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (
            "/home/u/.cswtmp/ttiom/SERVER-ACCEPTANCE-CHECKOUT-NAME/ttiom.qw4",
            "SERVER-ACCEPTANCE-CHECKOUT-NAME--ttiom.qw4",
        ),
        ("/home/u/.cswtmp/ttiom/007-QWEN4-35B/SUB/ttiom.ds41", "007-QWEN4-35B--SUB--ttiom.ds41"),
        (
            "/home/u/proj/.cswd/work/SERVER-ACCEPTANCE-CHECKOUT-NAME/ttiom.qw4",
            "SERVER-ACCEPTANCE-CHECKOUT-NAME--ttiom.qw4",
        ),
        ("/home/u/proj/.cswd/work/007-QWEN4-35B/SUB/ttiom.ds41", "007-QWEN4-35B--SUB--ttiom.ds41"),
        ("/home/u/proj/src/ttiom.qw4", "ttiom.qw4"),
        ("/home/u/.cswtmp/ttiom", "ttiom"),
        ("/home/u/.cswd/work", "work"),
    ],
)
def test_checkout_name_flattens_csw_mirrors_and_worktrees(path, expected):
    assert serverrun.checkout_name(path) == expected


def test_checkout_name_defaults_to_serverrun_repo(tmp_path, monkeypatch):
    mirror = tmp_path / ".cswtmp" / "ttiom" / "007-QWEN4-35B" / "SUB" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    monkeypatch.setattr(serverrun, "REPO", mirror)
    assert serverrun.checkout_name() == "007-QWEN4-35B--SUB--ttiom.qw4"


def test_git_state_in_gitless_mirror_ignores_enclosing_git(tmp_path, monkeypatch):
    _init_repo(tmp_path)
    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISSUE" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    (mirror / "README.md").write_text("mirror\n")
    monkeypatch.setattr(serverrun, "REPO", mirror)
    assert serverrun.git_state() == {"commit": "unknown", "dirty": False}


def test_git_state_tracks_clean_dirty_and_linked_worktree(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    sha = _init_repo(repo)
    monkeypatch.setattr(serverrun, "REPO", repo)
    assert serverrun.git_state() == {"commit": sha, "dirty": False}

    (repo / "untracked.txt").write_text("u\n")
    assert serverrun.git_state() == {"commit": sha, "dirty": False}

    (repo / "tracked.txt").write_text("v2\n")
    assert serverrun.git_state() == {"commit": sha, "dirty": True}
    (repo / "tracked.txt").write_text("v1\n")

    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "--detach", str(wt))
    assert (wt / ".git").is_file()
    monkeypatch.setattr(serverrun, "REPO", wt)
    assert serverrun.git_state() == {"commit": sha, "dirty": False}
    (wt / "tracked.txt").write_text("v3\n")
    assert serverrun.git_state() == {"commit": sha, "dirty": True}


def test_git_state_on_live_repo():
    state = serverrun.git_state()
    if (serverrun.REPO / ".git").exists():
        assert re.fullmatch(r"[0-9a-f]{40}", state["commit"])
        assert isinstance(state["dirty"], bool)
    else:
        assert state == {"commit": "unknown", "dirty": False}


@pytest.mark.parametrize("fake", [False, True])
def test_cache_e2e_run_main_fails_cleanly_in_gitless_mirror(tmp_path, monkeypatch, fake):
    _init_repo(tmp_path)
    mirror = tmp_path / ".cswtmp" / "ttiom" / "ISS" / "ttiom.qw4"
    mirror.mkdir(parents=True)
    monkeypatch.setattr(serverrun, "REPO", mirror)
    data_dir = tmp_path / "data"
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("TTIOM_TMP_DIR", str(tmp_path / "tmp"))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("must not be called outside git")

    monkeypatch.setattr(cache_e2e, "quiet_gate", fail_if_called)
    monkeypatch.setattr(cache_e2e, "Run", fail_if_called)

    args = argparse.Namespace(run="omp-chat", parts=None, fake=fake, gate_wait=1, no_pruning=False, engine_set=[])
    with pytest.raises(SystemExit, match="git"):
        cache_e2e.run_main(args)
    assert not data_dir.exists()
