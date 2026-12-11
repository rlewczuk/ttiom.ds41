# SPDX-License-Identifier: Apache-2.0
"""Each Model's committed speed prompts (ttiom-quality speed-ids writes the ids files; tests/quality/test_speed_ids.py
regenerates them): their format, lead id, batch prompt set and Teacher-set check; DeepSeek's moved unchanged."""

import hashlib
import json

import pytest

from ttiom.eval import batch, cli, prompt, speed
from ttiom.models import MODELS, by_id
from ttiom.quality.speed_ids import overlaps, teacher_sets

# The sha256 of DeepSeek's files when they were python/src/ttiom/eval/data/<name> (19a5977f).
DEEPSEEK_SHA256 = {
    "speed-prompt.txt": "ab0ac2641b3d7ffd48b3a4eff0622877e160151e2b90749877cb60618dfc0928",
    "speed-prompt.ids.json": "a4e2ac2fc6426245e2b7c63477a1ceb075cc40f7f66b46914bf92123fc71700a",
    "speed-prompt-32k.txt": "c93edf0b2c460311618e53ede14d50e295bdc1da7efc033a9b9147482a39b33d",
    "speed-prompt-32k.ids.json": "2ee0d90937e66c079a090ae225a07036c80918e4e584927bf52ded718e511286",
    "batch-prompts.json": "2aa4f1fe495a52b6db7f69d85f794f845f59687c25490d9286c7fb04711e47a4",
}
QWEN_VOCAB = 248_320
PAIRS = pytest.mark.parametrize("tokens", sorted(prompt.NAMES))
EACH = pytest.mark.parametrize("model", MODELS)


def _committed(model: str, tokens: int) -> dict:
    return json.loads(prompt.pairs(by_id(model).speed_prompts)[tokens][1].read_text())


def test_deepseek_files_are_the_former_ones():
    d = by_id("deepseek").speed_prompts
    assert {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in DEEPSEEK_SHA256} == DEEPSEEK_SHA256


@EACH
@PAIRS
def test_committed_ids_file(model, tokens):
    data = by_id(model)
    text, ids = prompt.pairs(data.speed_prompts)[tokens]
    d = _committed(model, tokens)
    assert list(d) == ["version", "tokens", "tokenizer", "text_sha256", "calibration_ids_sha256", "ids"]
    assert (d["version"], d["tokens"], len(d["ids"])) == ("v1", tokens, tokens)
    assert d["text_sha256"] == hashlib.sha256(text.read_bytes()).hexdigest()
    assert prompt.read_prompt(ids) == d["ids"]
    if data.bos is not None:
        assert d["ids"][0] == data.bos


@PAIRS
def test_qwen_ids_have_no_lead_and_are_in_its_vocabulary(tokens):
    d = _committed("qwen4", tokens)
    assert all(0 <= i < QWEN_VOCAB for i in d["ids"]) and d["ids"][0] != 0
    assert _committed("deepseek", tokens)["text_sha256"] == d["text_sha256"]  # the same texts


@EACH
@PAIRS
def test_committed_prompt_shares_no_window_with_the_teacher_set(model, tokens, tmp_path):
    data = by_id(model)
    lead = 0 if data.bos is None else 1
    assert overlaps(_committed(model, tokens)["ids"][lead:], teacher_sets(data, tmp_path)) == []


@EACH
def test_batch_prompts_are_the_formula_over_the_8k_ids(model):
    data = by_id(model)
    ids_path = prompt.pairs(data.speed_prompts)[prompt.TOKENS][1]
    assert (data.speed_prompts / prompt.BATCH).read_text() == batch.prompts_json(ids_path)
    ps = batch.read_prompts(data.speed_prompts, data.bos)
    assert [len(p) for p in ps] == [e["tokens"] for e in batch.entries()]
    all_ids = prompt.read_prompt(ids_path)
    lead = [] if data.bos is None else [data.bos]
    e = batch.entries()[5]
    assert ps[5] == [*lead, *all_ids[len(lead) + e["offset"] : e["offset"] + e["tokens"]]]


@EACH
@PAIRS
def test_committed_text_has_no_added_token_strings(model, tokens):
    raw = prompt.pairs(by_id(model).speed_prompts)[tokens][0].read_text(encoding="utf-8")
    assert "<think>" not in raw and "<｜" not in raw and "<|" not in raw


def test_prompt_tokens_picks_the_models_pair_unless_a_file_is_given(tmp_path):
    def file(model, *argv):
        return speed.prompt_file(cli.parser().parse_args(["speed", *argv]), by_id(model))

    for model in MODELS:
        pairs = prompt.pairs(by_id(model).speed_prompts)
        assert file(model) == pairs[8192][1]
        assert file(model, "--prompt-tokens", "32768") == pairs[32768][1]
    mine = tmp_path / "mine.ids.json"
    assert file("qwen4", "--prompt-tokens", "32768", "--ids", str(mine)) == mine


def test_prompt_tokens_other_than_the_pairs_is_a_usage_error(capsys):
    assert cli.main(["speed", "--prompt-tokens", "4096", "--fake"]) == 2
    assert "invalid choice" in capsys.readouterr().err
