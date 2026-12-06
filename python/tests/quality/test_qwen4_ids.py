# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality ids --model qwen4 and the committed data/teacher/qwen4.ids.json."""

import json
import shutil

import pytest

import ttiom.qwen4
from ttiom.quality import SEGMENTS, TEXTS_DIR, cli, ids
from ttiom.qwen4.tokenizer import PINS, VOCAB_SIZE

COMMITTED = TEXTS_DIR / "qwen4.ids.json"
IM_START, IM_END, TOOL_CALL = 248045, 248046, 248058
FIRST_SPECIAL = 248_044


def test_committed_file_layout():
    data = json.loads(COMMITTED.read_text())
    assert list(data) == ["version", "seg_tokens", "tokenizer", "segments"]
    assert (data["version"], data["seg_tokens"], data["tokenizer"]) == ("v1", 1000, PINS["tiktoken.model"])
    assert [s["name"] for s in data["segments"]] == list(SEGMENTS)
    for s in data["segments"]:
        assert list(s) == ["name", "ids"] and len(s["ids"]) == 1000, s["name"]
        assert all(0 <= i < VOCAB_SIZE for i in s["ids"]), s["name"]
        if s["name"] == "agent":
            assert {IM_START, IM_END, TOOL_CALL} <= set(s["ids"])
        else:
            assert max(s["ids"]) < FIRST_SPECIAL, s["name"]


def test_make_ids_takes_the_first_ids_of_each_text_from_encode(tmp_path):
    for name in SEGMENTS:
        (tmp_path / f"{name}.txt").write_text(name * 3)
    data = ids.make_ids(lambda text: [ord(c) for c in text], "sha", tmp_path, seg_tokens=4)
    assert data == {
        "version": "v1",
        "seg_tokens": 4,
        "tokenizer": "sha",
        "segments": [{"name": n, "ids": [ord(c) for c in (n * 3)[:4]]} for n in SEGMENTS],
    }


def test_make_ids_names_a_short_text(tmp_path):
    for name in SEGMENTS:
        (tmp_path / f"{name}.txt").write_text("x" * 10 if name == "docs" else "x" * 100)
    with pytest.raises(ValueError, match="docs"):
        ids.make_ids(lambda text: list(range(len(text))), "sha", tmp_path, seg_tokens=50)


def test_tokenizer_with_qwen4_is_a_usage_error(tmp_path):
    assert cli.main(["ids", "--model", "qwen4", "--tokenizer", str(tmp_path / "t.json")]) == 2


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_regenerates_the_committed_file_byte_identical(tmp_path):
    for name in SEGMENTS:
        shutil.copy(TEXTS_DIR / f"{name}.txt", tmp_path)
    assert cli.main(["ids", "--model", "qwen4", "--set", str(tmp_path)]) == 0
    assert (tmp_path / "qwen4.ids.json").read_bytes() == COMMITTED.read_bytes()


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_agent_specials_are_single_ids_wherever_their_text_is():
    tok = ttiom.qwen4.tokenizer()
    agent = ids.read_ids(COMMITTED)["agent"]
    text = tok.decode(agent)
    for token_id, special in ((IM_START, "<|im_start|>"), (IM_END, "<|im_end|>"), (TOOL_CALL, "<tool_call>")):
        assert tok.special_tokens[special] == token_id
        assert agent.count(token_id) == text.count(special) > 0, special
