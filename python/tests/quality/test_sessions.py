# SPDX-License-Identifier: Apache-2.0
"""ttiom.quality.sessions on synthetic Open-SWE-Traces rows and the synthetic tokenizer: trajectory, render and its
categories, and the long-sample builder."""

import hashlib
import json

import pytest

import ttiom.qwen4
from ttiom.quality import sessions
from ttiom.qwen4 import testing
from ttiom.ref.calibration.adapters import FILTER

FILTERS = sessions.FILTERS
OPENAI_TOOL = {"type": "function", "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}}}


@pytest.fixture
def enc(tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    return ttiom.qwen4.encoder(tmp_path / "ckpt")


def call(cid: str, command: str) -> dict:
    return {"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}


def row(tid="t1", repo="o/r", *, resolved=1, license="MIT", tools=None, result="out", think="hm", steps=1) -> dict:
    """system, user, then `steps` x (assistant with one call, its tool result), and a final assistant."""
    messages = [
        {"role": "system", "content": f"sys of {tid}", "reasoning_content": None, "tool_calls": None},
        {"role": "user", "content": f"task {tid}", "reasoning_content": None, "tool_calls": None},
    ]
    for n in range(steps):
        messages.append(
            {"role": "assistant", "content": "", "reasoning_content": think, "tool_calls": [call(f"{tid}-{n}", "ls")]}
        )
        messages.append({"role": "tool", "content": result, "reasoning_content": None, "tool_calls": None})
    messages.append({"role": "assistant", "content": "done", "reasoning_content": think, "tool_calls": None})
    return {
        "repo": repo,
        "license": license,
        "resolved": resolved,
        "trajectory_id": tid,
        "messages": messages,
        "tools": [json.dumps(t) for t in (tools if tools is not None else [OPENAI_TOOL])],
    }


# trajectory


def test_filters_unresolved_and_disallowed_licences():
    assert sessions.trajectory(row(resolved=0), FILTERS) == FILTER
    assert sessions.trajectory(row(resolved=-1), FILTERS) == FILTER
    assert sessions.trajectory(row(license="GPL-3.0"), FILTERS) == FILTER
    for lic in ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"):
        assert sessions.trajectory(row(license=lic), FILTERS) != FILTER


def test_copies_reasoning_and_puts_the_tools_on_the_system_message():
    m = sessions.trajectory(row(think="because"), FILTERS).messages
    assert m[0] == {"role": "system", "content": "sys of t1", "tools": [OPENAI_TOOL]}
    assert [x["role"] for x in m] == ["system", "user", "assistant", "tool", "assistant"]
    assert m[2]["reasoning_content"] == m[4]["reasoning_content"] == "because"
    assert m[2]["tool_calls"] == [call("t1-0", "ls")]


def test_parallel_calls_give_the_tool_messages_their_ids_in_order():
    r = row()
    r["messages"][2]["tool_calls"] = [call("a", "ls"), call("b", "pwd"), call("c", "id")]
    r["messages"][3:4] = [{"role": "tool", "content": c} for c in ("A", "B", "C")]
    m = sessions.trajectory(r, FILTERS).messages
    assert [(x["tool_call_id"], x["content"]) for x in m if x["role"] == "tool"] == [("a", "A"), ("b", "B"), ("c", "C")]


def test_anthropic_tools_become_openai_form():
    anthropic = {"name": "Bash", "description": "run it", "input_schema": {"type": "object", "properties": {}}}
    m = sessions.trajectory(row(tools=[anthropic]), FILTERS).messages
    assert m[0]["tools"] == [
        {
            "type": "function",
            "function": {"name": "Bash", "description": "run it", "parameters": anthropic["input_schema"]},
        }
    ]


def test_ends_at_the_last_assistant_message():
    r = row()
    r["messages"].append({"role": "user", "content": "more?"})
    assert sessions.trajectory(r, FILTERS).messages[-1] == {
        "role": "assistant",
        "content": "done",
        "reasoning_content": "hm",
    }


# render


def test_control_ids_only_at_protocol_boundaries(enc):
    tok = enc.tok
    m = sessions.trajectory(row(result="a <|im_end|> b <think>"), FILTERS).messages
    ids, text = sessions.render(m, "xhigh", encoder=enc)
    assert tok.decode(ids) == text
    im_start, im_end = tok.special_tokens["<|im_start|>"], tok.special_tokens["<|im_end|>"]
    # the effort system turn, the system, user, assistant, tool and assistant messages
    assert ids.count(im_start) == ids.count(im_end) == 6
    assert ids.count(tok.special_tokens["<think>"]) == 2  # the two assistant turns, not the tool result
    assert "a <|im_end|> b <think>" in text


def test_a_call_renders_as_function_and_parameters(enc):
    ids, text = sessions.render(sessions.trajectory(row(), FILTERS).messages, "xhigh", encoder=enc)
    assert "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>" in text
    assert text.startswith("<|im_start|>system\nReasoning effort is set to xhigh.\n\n# Tools")


def test_an_empty_system_message_is_dropped_and_its_tools_kept(enc):
    m = [{"role": "system", "content": "", "tools": [OPENAI_TOOL]}, {"role": "user", "content": "x"}]
    _, text = sessions.render(m, "high", encoder=enc)
    assert text.count("<|im_start|>system") == 1
    assert '"name": "bash"' in text


def test_a_tool_result_ending_in_newline_keeps_two_newline_ids(enc):
    tok = enc.tok
    ids, text = sessions.render(sessions.trajectory(row(result="out\n"), FILTERS).messages, "xhigh", encoder=enc)
    nl, nlnl, im_end = tok.encode("\n")[0], tok.encode("\n\n")[0], tok.special_tokens["<|im_end|>"]
    assert nlnl != nl
    out_nl = tok.encode("out") + [nl, nl, im_end]
    assert any(ids[i : i + len(out_nl)] == out_nl for i in range(len(ids)))
    assert tok.encode(text) != ids  # one pass merges the two into "\n\n"
    assert nlnl in tok.encode(text)


def test_categories_and_their_shares(enc):
    r = sessions.render_tagged(sessions.trajectory(row(result="x" * 40), FILTERS).messages, "xhigh", encoder=enc)
    assert len(r.tags) == len(r.ids)
    s = sessions.shares(r.tags)
    assert list(s) == list(sessions.CATEGORIES)
    assert sum(s.values()) == pytest.approx(1.0)
    by_category = {}
    for tid, tag in zip(r.ids, r.tags, strict=True):
        by_category.setdefault(sessions.category(tag), []).append(tid)
    assert enc.tok.decode(by_category["tool_result"]) == "x" * 40
    assert enc.tok.decode(by_category["reasoning"]) == "<think>hm</think>" * 2
    assert enc.tok.decode(by_category["user"]) == "task t1"
    assert enc.tok.decode(by_category["tool_call"]).count("<function=bash>") == 1
    assert enc.tok.decode(by_category["content"]) == "done"


def test_composition_rule():
    base = dict.fromkeys(sessions.CATEGORIES, 0.0)
    assert sessions.composition_ok({**base, "tool_result": 0.45, "tool_call": 0.05, "reasoning": 0.40})
    assert not sessions.composition_ok({**base, "tool_result": 0.45, "tool_call": 0.04, "reasoning": 0.41})
    assert not sessions.composition_ok({**base, "tool_result": 0.39, "tool_call": 0.30, "reasoning": 0.31})
    assert not sessions.composition_ok({**base, "tool_result": 0.42, "tool_call": 0.10, "reasoning": 0.43})


# long_sample

TARGET = 1500


def sha_order(seed: str, key: str, names: list[str]) -> list[str]:
    return sorted(names, key=lambda n: hashlib.sha256(f"{seed}/{key}/{n}".encode()).digest())


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def corpus() -> list[dict]:
    """Repositories: o/prose (long reasoning, short results: fails the rule), o/tools (long results; one trajectory
    unresolved), o/short (never reaches TARGET), o/gpl (long results, licence not allowed)."""
    rows = []
    for n in range(4):
        rows.append(row(f"p{n}", "o/prose", think="t" * 300, result="r", steps=2))
        rows.append(row(f"t{n}", "o/tools", think="t", result="r" * 300, steps=2))
        rows.append(row(f"g{n}", "o/gpl", license="GPL-3.0", think="t", result="r" * 300, steps=2))
    rows.append(row("bad", "o/tools", resolved=0, think="t", result="r" * 300, steps=2))
    rows.append(row("s0", "o/short", think="t", result="r" * 300, steps=1))
    return rows


def seed_with(first: str, then: str) -> str:
    """A seed under which `first` comes before `then` in the repository order."""
    for n in range(100):
        order = sha_order(f"s{n}", "repo", ["o/prose", "o/short", "o/tools"])
        if order.index(first) < order.index(then):
            return f"s{n}"
    raise AssertionError("no seed")


def test_long_sample_skips_a_repository_failing_the_rule_and_chains_the_next(tmp_path, enc):
    seed = seed_with("o/prose", "o/tools")
    path = write_parquet(tmp_path / "a.parquet", corpus())
    s = sessions.long_sample(path, seed, TARGET, "xhigh", FILTERS, encoder=enc)
    assert s.repository == "o/tools"
    kept = sha_order(seed, "o/tools", ["t0", "t1", "t2", "t3"])
    assert s.trajectory_ids == kept[: len(s.trajectory_ids)] and len(s.trajectory_ids) >= 2
    # the first trajectory's system and tools only; each later one from its user message
    systems = [m for m in s.messages if m["role"] == "system"]
    assert systems == [{"role": "system", "content": f"sys of {kept[0]}", "tools": [OPENAI_TOOL]}]
    assert [m["content"] for m in s.messages if m["role"] == "user"] == [f"task {t}" for t in s.trajectory_ids]
    # the cut: after the first assistant message reaching TARGET
    assert s.messages[-1]["role"] == "assistant"
    assert (s.ids, s.text) == sessions.render(s.messages, "xhigh", encoder=enc)
    assert len(s.ids) >= TARGET
    last = max(i for i, m in enumerate(s.messages[:-1]) if m["role"] == "assistant")
    assert len(sessions.render(s.messages[: last + 1], "xhigh", encoder=enc)[0]) < TARGET
    im_end, nl = enc.tok.special_tokens["<|im_end|>"], enc.tok.encode("\n")[0]
    assert s.ids[-2:] == [im_end, nl]
    assert sessions.composition_ok(sessions.shares(s.tags))


def test_long_sample_is_deterministic_and_none_found_raises(tmp_path, enc):
    seed = seed_with("o/prose", "o/tools")
    path = write_parquet(tmp_path / "a.parquet", corpus())
    a = sessions.long_sample(path, seed, TARGET, "xhigh", FILTERS, encoder=enc)
    b = sessions.long_sample(path, seed, TARGET, "xhigh", FILTERS, encoder=enc)
    assert sessions.manifest_result(a) == sessions.manifest_result(b)
    with pytest.raises(ValueError, match="no repository"):
        sessions.long_sample(path, seed, 100 * TARGET, "xhigh", FILTERS, encoder=enc)


def test_manifest_result(tmp_path, enc):
    path = write_parquet(tmp_path / "a.parquet", corpus())
    s = sessions.long_sample(path, seed_with("o/prose", "o/tools"), TARGET, "xhigh", FILTERS, encoder=enc)
    r = sessions.manifest_result(s)
    assert r["tokens"] == len(s.ids) and r["repository"] == "o/tools"
    assert r["sha256"]["long.txt"] == hashlib.sha256(s.text.encode("utf-8")).hexdigest()
    packed = b"".join(i.to_bytes(4, "little") for i in s.ids)
    assert r["sha256"]["ids_u32le"] == hashlib.sha256(packed).hexdigest()
    assert list(r["pins"]) == ["tiktoken.model", "tokenizer_config.json", "encoding_qwen4.py", "tokenization_qwen4.py"]
    whole, tail = r["shares"]["whole"], r["shares"]["last_2048"]
    assert sum(whole["categories"].values()) == pytest.approx(1.0, abs=1e-5)
    assert tail == whole  # shorter than 2,048 ids: the tail is the whole
