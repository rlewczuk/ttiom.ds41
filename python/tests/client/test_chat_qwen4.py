# SPDX-License-Identifier: Apache-2.0
"""The chat CLI on the fake Qwen (build/ttiom --fake-backend, fake.model=qwen4, fake.eos_after=8: 8 byte pieces, then
<|im_end|>): prompts go as parts from Qwen's ChatEncoder, replies parse with it, and --effort takes Qwen's names."""

import io

import pytest

from ttiom.client import Engine
from ttiom.client.chat import main, run_session
from ttiom.models import model_data

from .conftest import T

SETS = ["fake.model=qwen4", "fake.eos_after=8"]
END = "<|im_end|>"


def user(content: str) -> dict:
    return {"role": "user", "content": content}


@pytest.fixture(scope="module")
def engine(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=SETS) as engine:
        engine.wait_ready(timeout=T)
        yield engine
        assert engine.close(timeout=T) == 0


@pytest.fixture
def sent(engine, monkeypatch):
    """(text, parts, Generation) of each generate request."""
    requests = []
    generate = engine.generate

    def recording(text=None, parts=None, **kwargs):
        generation = generate(text, parts=parts, timeout=T, **kwargs)
        requests.append((text, parts, generation))
        return generation

    monkeypatch.setattr(engine, "generate", recording)
    return requests


@pytest.fixture
def encoder():
    return model_data("qwen4-35b-a3b").encoder()


def joined(generation) -> str:
    return "".join(t.text for t in generation.tokens)


def test_chat_turns_send_parts_and_keep_replies(engine, sent, encoder):
    out, err = io.StringIO(), io.StringIO()
    history = run_session(engine, ["Hi", "again"], out, err=err)
    (text1, parts1, gen1), (text2, parts2, gen2) = sent
    assert text1 is None and text2 is None
    reply1 = encoder.parse(gen1.tokens, thinking=False)
    reply2 = encoder.parse(gen2.tokens, thinking=False)
    assert reply1 is not None and reply2 is not None
    assert history == [user("Hi"), reply1, user("again"), reply2]
    assert parts1 == encoder.prompt([user("Hi")], thinking=False)["parts"]
    assert parts2 == encoder.prompt([user("Hi"), reply1, user("again")], thinking=False)["parts"]
    for parts in (parts1, parts2):
        assert parts[-2:] == [{"special": "<think>"}, {"special": "</think>"}]
    for gen in (gen1, gen2):
        assert gen.final["finish_reason"] == "stop"
        assert len(gen.tokens) == 9 and gen.tokens[-1].special and gen.tokens[-1].text.endswith(END)
    assert out.getvalue() == joined(gen1).removesuffix(END) + "\n" + joined(gen2).removesuffix(END) + "\n"
    assert END not in out.getvalue()
    assert err.getvalue() == ""


def test_thinking_turn_with_effort_is_not_kept(engine, sent):
    err = io.StringIO()
    history = run_session(engine, ["Hi"], io.StringIO(), thinking=True, effort="xhigh", err=err)
    [(_, parts, _)] = sent
    assert "Reasoning effort is set to xhigh." in parts and parts[-1] == {"special": "<think>"}
    # The fake never emits </think>, so the reply does not parse.
    assert history == [] and err.getvalue().startswith("[reply not kept: parse")


def test_effort_qwen_refuses_is_a_usage_error(engine_bin, capsys):
    argv = ["--fake", "--engine", str(engine_bin), "--set", "fake.model=qwen4", "--thinking", "--effort", "max"]
    with pytest.raises(SystemExit) as exit_:
        main(argv)
    assert exit_.value.code == 2
    assert "--effort" in capsys.readouterr().err
