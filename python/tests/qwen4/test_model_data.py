# SPDX-License-Identifier: Apache-2.0
"""Qwen's ChatEncoder (ttiom.qwen4.model_data) on scripted Tokens, no engine and no tokenizer: prompt parts from the
vendored encoder, its effort checks, and parse with markers from special tokens only."""

import json
from pathlib import Path

import pytest

import ttiom.qwen4
from ttiom.client import Token
from ttiom.models import ROOT, model_data

HISTORY = [{"role": "user", "content": "Hi"}]
# The specials a prompt without tools or media may hold.
PROMPT_SPECIALS = {"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}
CALL_BODY = (
    "\n<function=get>\n<parameter=n>\n3\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n"
    "<parameter=city>\nParis\n</parameter>\n</function>\n"
)
CALL = {"type": "function", "function": {"name": "get", "arguments": '{"n": 3, "flag": true, "city": "Paris"}'}}
SPEED_PROMPT_FILES = sorted(
    [
        "batch-prompts.json",
        "speed-prompt.txt",
        "speed-prompt.ids.json",
        "speed-prompt-32k.txt",
        "speed-prompt-32k.ids.json",
    ]
)
CALL2 = {"type": "function", "function": {"name": "ping", "arguments": "{}"}}


@pytest.fixture
def encoder():
    return model_data("qwen4-35b-a3b").encoder()


def S(text: str) -> Token:  # noqa: N802 -- a special token
    return Token(0, text, 0.0, True)


def P(text: str) -> Token:  # noqa: N802 -- a plain (non-special) token
    return Token(300, text, 0.0, False)


def joined(parts) -> str:
    return "".join(p if isinstance(p, str) else p["special"] for p in parts)


def render(messages, **kw) -> str:
    return ttiom.qwen4.encoding().Qwen4ChatEncoder(None).render_string(messages, add_generation_prompt=True, **kw)


def test_ends(encoder):
    assert encoder.ends == ("<|im_end|>", "<|endoftext|>")


def test_chat_prompt_parts(encoder):
    parts = encoder.prompt(HISTORY, thinking=False)["parts"]
    assert joined(parts) == render(HISTORY, enable_thinking=False)
    assert parts[-4:] == [{"special": "<|im_start|>"}, "assistant\n", {"special": "<think>"}, {"special": "</think>"}]
    assert "Reasoning effort is set to off." in parts
    assert {p["special"] for p in parts if isinstance(p, dict)} <= PROMPT_SPECIALS


def test_thinking_prompt_parts(encoder):
    parts = encoder.prompt(HISTORY, thinking=True, effort="xhigh")["parts"]
    assert joined(parts) == render(HISTORY, enable_thinking=True, reasoning_effort="xhigh")
    assert parts[-3:] == [{"special": "<|im_start|>"}, "assistant\n", {"special": "<think>"}]
    assert "Reasoning effort is set to xhigh." in parts
    assert {p["special"] for p in parts if isinstance(p, dict)} <= PROMPT_SPECIALS
    # The encoder's own default: high in thinking mode.
    assert "Reasoning effort is set to high." in encoder.prompt(HISTORY, thinking=True)["parts"]


@pytest.mark.parametrize(
    ("thinking", "effort", "messages"),
    [
        (True, "off", HISTORY),
        (False, "low", HISTORY),
        (False, "high", HISTORY),
        (False, "xhigh", HISTORY),
        (True, "max", HISTORY),
        (True, 50, HISTORY),
        (False, None, [{"role": "bogus", "content": "Hi"}]),
    ],
)
def test_refusals_are_value_errors(encoder, thinking, effort, messages):
    with pytest.raises(ValueError):
        encoder.prompt(messages, thinking=thinking, effort=effort)


def reply(**fields) -> dict:
    return {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [], **fields}


def test_parse_reasoning_content_and_two_calls(encoder):
    tokens = [P("Let me "), P("look."), S("</think>"), P("Checking."), S("<tool_call>"), P(CALL_BODY[:20])]
    tokens += [P(CALL_BODY[20:]), S("</tool_call>"), P("\n"), S("<tool_call>"), P("\n<function=ping>\n</function>\n")]
    tokens += [S("</tool_call>"), S("<|im_end|>")]
    parsed = encoder.parse(tokens, thinking=True)
    assert parsed == reply(content="Checking.", reasoning_content="Let me look.", tool_calls=[CALL, CALL2])
    assert json.loads(parsed["tool_calls"][0]["function"]["arguments"]) == {"n": 3, "flag": True, "city": "Paris"}


def test_parse_chat_reply(encoder):
    assert encoder.parse([P("Hel"), P("lo"), S("<|im_end|>")], thinking=False) == reply(content="Hello")


def test_parse_endoftext_ends(encoder):
    assert encoder.parse([P("Hello"), S("<|endoftext|>")], thinking=False) == reply(content="Hello")


def test_parse_end_after_incomplete_bytes(encoder):
    # ByteCodec flushes incomplete bytes as U+FFFD into the end piece: the text before the marker is content.
    assert encoder.parse([P("ab"), S("�<|im_end|>")], thinking=False) == reply(content="ab�")


def test_marker_text_in_a_plain_token_is_text(encoder):
    parsed = encoder.parse([P("a</think>b<tool_call>"), S("<|im_end|>")], thinking=False)
    assert parsed == reply(content="a</think>b<tool_call>")


def test_tokens_after_the_end_are_ignored(encoder):
    assert encoder.parse([P("Hi"), S("<|im_end|>"), S("<think>")], thinking=False) == reply(content="Hi")


@pytest.mark.parametrize(
    ("thinking", "tokens"),
    [
        (True, [P("Hmm"), S("<|im_end|>")]),  # thinking without </think>
        (False, [P("Hello")]),  # no end
        (True, [P("Hmm"), S("</think>"), P("Hi")]),  # no end after reasoning
        (False, [S("<think>"), P("Hi"), S("<|im_end|>")]),
        (False, [P("Hi"), S("<|im_start|>"), S("<|im_end|>")]),
        (True, [P("a"), S("</think>"), P("b"), S("</think>"), S("<|im_end|>")]),  # a second </think>
        (False, [P("Hi"), S("</tool_call>"), S("<|im_end|>")]),  # an unopened </tool_call>
        (False, [S("<tool_call>"), P(CALL_BODY), S("<|im_end|>")]),  # a call left open
        (False, [S("<tool_call>"), P("\nnot a call\n"), S("</tool_call>"), S("<|im_end|>")]),  # a block with no call
        (False, [P("Hi"), S("<unknown>")]),  # a special with no marker
    ],
)
def test_parse_refusals_are_none(encoder, thinking, tokens):
    assert encoder.parse(tokens, thinking=thinking) is None


def test_parsed_reply_renders_as_history(encoder):
    tokens = [P("Hmm"), S("</think>"), P("Checking."), S("<tool_call>"), P(CALL_BODY), S("</tool_call>")]
    parsed = encoder.parse([*tokens, S("<|im_end|>")], thinking=True)
    messages = [*HISTORY, parsed, {"role": "tool", "content": "sunny"}, {"role": "user", "content": "And?"}]
    text = joined(encoder.prompt(messages, thinking=True)["parts"])
    assert "<think>Hmm</think>Checking.<tool_call>" + CALL_BODY + "</tool_call><|im_end|>" in text


# --- ttiom-eval's fields

TURN = [
    {"role": "user", "content": "What is the weather?"},
    {
        "role": "assistant",
        "reasoning_content": "I should call the tool.",
        "content": "",
        "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "get", "arguments": '{"city": "Paris"}'}}],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
]


def test_eval_fields():
    d = model_data("qwen4-35b-a3b")
    assert d.id == "qwen4"
    assert d.ids == ROOT / "data" / "teacher" / "qwen4.ids.json" and d.ids.is_file()
    assert d.teacher_rows == {"set": Path("teacher-qwen4/set"), "long": Path("teacher-qwen4/long")}
    assert d.speed_prompts == ROOT / "python" / "src" / "ttiom" / "eval" / "data" / "qwen4"
    assert sorted(p.name for p in d.speed_prompts.iterdir()) == SPEED_PROMPT_FILES
    assert (d.think_end, d.call_markers, d.bos, d.eos) == ("</think>", ("<tool_call>",), None, 248046)


def test_markers_are_specials_of_a_rendered_reasoning_turn_and_tool_call(encoder):
    parts = encoder.prompt(TURN, thinking=True)["parts"]
    d = model_data("qwen4-35b-a3b")
    at = parts.index({"special": d.think_end})
    assert parts[at - 1] == "I should call the tool."
    assert all({"special": m} in parts[at:] for m in d.call_markers)
