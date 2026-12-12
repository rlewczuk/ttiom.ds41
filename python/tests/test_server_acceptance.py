# SPDX-License-Identifier: Apache-2.0
"""tools/server-acceptance's Model-neutral seams: the served name from `/v1/models`, the per-Model tables and client
entries of the real docs/SERVER.md, the harness configs built for one served name, the effort-line and penalty
checks on hand-made `engine_traffic` lines, and cache_report's `post-side` class and Tier summary. No server runs."""

import argparse
import http.server
import json
import re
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
QWEN = "qwen4-35b-a3b"
SERVED = (DEEPSEEK, QWEN)
EFFORT_ROWS = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "none given"]


# -- the served name -------------------------------------------------------------------------------------------------
def test_served_model_reads_the_first_models_id():
    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server's name
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            body = json.dumps({"object": "list", "data": [{"id": QWEN, "object": "model"}]}).encode()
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
        assert serverrun.served_model(base, "k1") == QWEN
    finally:
        server.shutdown()
    assert seen == {"path": "/v1/models", "auth": "Bearer k1"}


def test_set_is_repeatable_and_appended_to_the_engine_set(tmp_path, monkeypatch):
    parser = argparse.ArgumentParser()
    serverrun.add_run_args(parser)
    args = parser.parse_args(["--set", "fake.model=qwen4", "--set", "sessions=1"])
    assert args.engine_set == ["fake.model=qwen4", "sessions=1"]
    assert parser.parse_args([]).engine_set == []
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path))
    run = serverrun.Run("set-test", fake=True, fake_keys={"step_ms": 20}, engine_set=args.engine_set)
    assert run.build_config()["engine"]["set"] == ["fake.step_ms=20", "fake.model=qwen4", "sessions=1"]


def test_no_served_name_in_the_tools():
    for path in sorted(TOOLS.glob("*.py")):
        text = path.read_text()
        for name in SERVED:
            assert name not in text, f"{path.name} names {name}"


def test_the_tool_project_does_not_depend_on_ttiom():
    deps = re.search(r"dependencies = \[(.*?)\]", (TOOLS / "pyproject.toml").read_text(), re.S).group(1)
    assert "ttiom" not in deps


# -- docs/SERVER.md's tables and entries -----------------------------------------------------------------------------
def test_effort_table_has_every_row_for_both_models():
    table = serverrun.effort_table()
    assert list(table) == EFFORT_ROWS
    for cells in table.values():
        assert set(cells) == set(SERVED)
    assert table["none"][DEEPSEEK] == (None, False)
    assert table["low"][DEEPSEEK] == ("Reasoning Effort: 50", True)
    assert table["none given"][DEEPSEEK] == ("Reasoning Effort: 75", True)
    qwen = {row: cells[QWEN] for row, cells in table.items()}
    assert qwen["none"] == qwen["minimal"] == ("Reasoning effort is set to off.", False)
    assert qwen["low"] == ("Reasoning effort is set to low.", True)
    assert qwen["medium"] == ("Reasoning effort is set to high.", True)
    for row in ("high", "xhigh", "max", "ultra", "none given"):
        assert qwen[row] == ("Reasoning effort is set to xhigh.", True)


def test_sampling_table_has_both_modes_for_both_models():
    table = serverrun.sampling_table()
    assert set(table) == set(SERVED)
    for modes in table.values():
        assert set(modes) == {"chat", "thinking"}
    assert table[QWEN]["chat"] == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    assert table[QWEN]["thinking"] == {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": None}
    assert table[DEEPSEEK]["chat"]["top_k"] is None


@pytest.mark.parametrize("served", SERVED)
def test_client_entries_for_both_models(served):
    opencode = json.loads(serverrun.client_entry("### opencode", served))
    assert opencode["limit"] == {"context": 131072, "output": 32768}
    omp = serverrun.client_entry("### omp", served)
    assert omp.lstrip().startswith(f"- id: {served}\n")
    assert omp.count("- id:") == 1
    assert ("interleaved" in opencode) == (served == QWEN)
    assert ("thinkingFormat: openai" in omp) == (served == QWEN)


# -- harness configs per served name ------------------------------------------------------------------------------
@pytest.mark.parametrize("served", SERVED)
def test_opencode_config_holds_only_the_served_entry(served):
    harness = agent_task.make_harness("opencode", "local", "http://127.0.0.1:1/v1", served)
    config = json.loads(harness.home_files[".config/opencode/opencode.json"])
    assert list(config["provider"]["ttiom"]["models"]) == [served]
    assert config["model"] == config["small_model"] == f"ttiom/{served}"
    if served == QWEN:
        assert config["provider"]["ttiom"]["models"][QWEN]["interleaved"] == {"field": "reasoning_content"}
    argv, _ = harness.argv("task", "x")
    assert argv[1:3] == ["--standalone", "run"] and f"ttiom/{served}" in argv
    assert harness.env == [agent_task.OPENCODE_NO_FETCH]


@pytest.mark.parametrize("served", SERVED)
@pytest.mark.parametrize("case", ["local", "responses"])
def test_omp_models_yml_holds_only_the_served_entry(served, case):
    text = agent_task.omp_models_yml("http://127.0.0.1:1/v1", case, served)
    assert re.findall(r"- id: (\S+)", text) == [served]
    assert "baseUrl: http://127.0.0.1:1/v1" in text
    compat = re.findall(r"^ *compat: \{(.*)\}$", text, re.M)
    want = (["thinkingFormat: openai"] if served == QWEN else []) + (
        ["streamFirstEventTimeoutMs: 1800000", "streamIdleTimeoutMs: 1800000"] if case != "local" else []
    )
    assert [k.strip() for c in compat for k in c.split(",")] == want
    assert len(compat) == (1 if want else 0)


@pytest.mark.parametrize("served", SERVED)
def test_omp_config_and_flags_name_the_served_model(served):
    harness = agent_task.make_harness("omp", "local", "http://127.0.0.1:1/v1", served)
    assert f"default: ttiom/{served}\n" in harness.home_files[".omp/agent/config.yml"]
    assert (
        "disabledProviders: [llama.cpp, lm-studio, ollama, factory-droid,"
        in harness.home_files[".omp/agent/config.yml"]
    )
    assert agent_task.OMP_CODEX_VERSION_FILE in harness.home_files
    argv, _ = harness.argv("task", "x")
    assert argv[argv.index("--model") + 1] == served


@pytest.mark.parametrize("served", SERVED)
def test_cache_e2e_merges_its_compat_into_the_entry(tmp_path, served):
    _, files, _ = cache_e2e.harness_setup("omp-chat", "http://127.0.0.1:1/v1", tmp_path, False, served)
    compat = re.findall(r"^ *compat: \{(.*)\}$", files[".omp/agent/models.yml"], re.M)
    assert len(compat) == 1
    assert "supportsPromptCacheKey: true" in compat[0]
    assert ("thinkingFormat: openai" in compat[0]) == (served == QWEN)


# -- effort lines on the engine's generate line ----------------------------------------------------------------------
def traffic(direction, event):
    return {"type": "engine_traffic", "dir": direction, "line": json.dumps(event)}


QWEN_GENERATE = {
    "type": "generate",
    "id": "b-7",
    "parts": [
        {"special": "<|im_start|>"},
        "system\nReasoning effort is set to low.",
        {"special": "<|im_end|>"},
        "\n",
        {"special": "<|im_start|>"},
        "user\nWhat is 17 * 23?",
    ],
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
}
DEEPSEEK_CHAT_GENERATE = {
    "type": "generate",
    "id": "b-8",
    "parts": [{"special": "<｜begin▁of▁sentence｜>"}, {"special": "<｜User｜>"}, "What is 17 * 23?"],
    "temperature": 1.0,
    "top_p": 1.0,
}


def test_generate_line_and_effort_line_check_per_model():
    lines = [traffic("in", {"type": "count", "id": "b-7", "parts": []}), traffic("in", QWEN_GENERATE)]
    lines += [traffic("in", DEEPSEEK_CHAT_GENERATE), {"type": "access", "id": "b-7"}]
    table = serverrun.effort_table()
    qwen = serverrun.prompt_text(serverrun.generate_line(lines, "b-7"))
    qwen_prefix = serverrun.effort_prefix([c[QWEN][0] for c in table.values()])
    assert qwen_prefix == "Reasoning effort is set to "
    assert serverrun.effort_line_check(qwen, table["low"][QWEN][0], qwen_prefix)
    assert not serverrun.effort_line_check(qwen, table["medium"][QWEN][0], qwen_prefix)
    deepseek = serverrun.prompt_text(serverrun.generate_line(lines, "b-8"))
    ds_prefix = serverrun.effort_prefix([c[DEEPSEEK][0] for c in table.values() if c[DEEPSEEK][0]])
    assert ds_prefix == "Reasoning Effort: "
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
    qwen_chat = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    assert penalty_check.defaults_diff(qwen_chat, table[QWEN]["chat"]) == []
    assert penalty_check.defaults_diff({"temperature": 1.0, "top_p": 0.95, "top_k": 20}, table[QWEN]["thinking"]) == []
    assert penalty_check.defaults_diff(qwen_chat, table[QWEN]["thinking"]) != []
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
