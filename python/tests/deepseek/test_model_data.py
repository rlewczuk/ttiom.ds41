# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's ChatEncoder (ttiom.deepseek.model_data): prompts are encode_messages' text, efforts in the encoding's
names are checked before it, and parse is parse_message_from_completion_text's dict or None."""

from pathlib import Path

import pytest

from ttiom.client import Token
from ttiom.client.encoding import encode_messages, eos_token, parse_message_from_completion_text
from ttiom.models import ROOT, model_data

SPEED_PROMPT_FILES = sorted(
    [
        "batch-prompts.json",
        "speed-prompt.txt",
        "speed-prompt.ids.json",
        "speed-prompt-32k.txt",
        "speed-prompt-32k.ids.json",
    ]
)

HISTORY = [{"role": "user", "content": "Hi"}]


@pytest.fixture
def encoder():
    return model_data("deepseek-v4.1-flash").encoder()


def tokens(*pieces: str) -> list[Token]:
    return [Token(i, piece, 0.0, piece == eos_token) for i, piece in enumerate(pieces)]


def test_ends_are_the_eos(encoder):
    assert encoder.ends == (eos_token,)


def test_chat_and_thinking_prompts(encoder):
    assert encoder.prompt(HISTORY, thinking=False) == {"text": encode_messages(HISTORY, thinking_mode="chat")}
    assert encoder.prompt(HISTORY, thinking=True) == {"text": encode_messages(HISTORY, thinking_mode="thinking")}


@pytest.mark.parametrize(("effort", "expected"), [(50, 50), ("50", 50), ("max", "max")])
def test_effort(encoder, effort, expected):
    text = encode_messages(HISTORY, thinking_mode="thinking", reasoning_effort=expected)
    assert encoder.prompt(HISTORY, thinking=True, effort=effort) == {"text": text}


@pytest.mark.parametrize("effort", [0, "101", "xhigh"])
def test_bad_effort_is_a_value_error(encoder, effort):
    with pytest.raises(ValueError, match=str(effort)):
        encoder.prompt(HISTORY, thinking=True, effort=effort)


def test_parse_thinking_reply(encoder):
    reply = tokens("Hmm", "</think>", "Hello", eos_token)
    assert encoder.parse(reply, thinking=True) == parse_message_from_completion_text(
        f"Hmm</think>Hello{eos_token}", "thinking"
    )
    assert encoder.parse(reply, thinking=True)["content"] == "Hello"


def test_parse_without_think_end_is_none(encoder):
    assert encoder.parse(tokens("Hmm", "Hello", eos_token), thinking=True) is None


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
    d = model_data("deepseek-v4.1-flash")
    assert d.id == "deepseek"
    assert d.ids == ROOT / "data" / "teacher" / "set.ids.json" and d.ids.is_file()
    assert d.teacher_rows == {"set": Path("teacher")}
    assert d.speed_prompts == ROOT / "python" / "src" / "ttiom" / "eval" / "data" / "deepseek"
    assert sorted(p.name for p in d.speed_prompts.iterdir()) == SPEED_PROMPT_FILES
    assert (d.think_end, d.call_markers, d.bos, d.eos) == ("</think>", ("｜DSML｜",), 0, 1)


def test_markers_are_in_a_rendered_reasoning_turn_and_tool_call(encoder):
    text = encoder.prompt(TURN, thinking=True)["text"]
    d = model_data("deepseek-v4.1-flash")
    assert f"I should call the tool.{d.think_end}" in text
    assert all(m in text for m in d.call_markers)
