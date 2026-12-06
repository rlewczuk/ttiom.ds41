# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's ChatEncoder (ttiom.deepseek.model_data): prompts are encode_messages' text, efforts in the encoding's
names are checked before it, and parse is parse_message_from_completion_text's dict or None."""

import pytest

from ttiom.client import Token
from ttiom.client.encoding import encode_messages, eos_token, parse_message_from_completion_text
from ttiom.models import model_data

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
