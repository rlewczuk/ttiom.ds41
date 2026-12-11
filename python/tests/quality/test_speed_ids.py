# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality speed-ids: the 32-id overlap check, make_ids on crafted inputs, and each Model's committed speed
prompts regenerated from its tokenizer."""

import hashlib
import json

import numpy as np
import pytest

from ttiom.models import by_id
from ttiom.quality import cli, ids, speed_ids
from ttiom.ref.calibration.overlap import GRAM, Grams

WORDS = 9000
WORDS_32K = 33_000


def _ids(n: int, start: int) -> np.ndarray:
    return np.arange(start, start + n, dtype=np.uint32)


# --- overlap


def test_overlap_finds_a_planted_32_window_at_its_position():
    text = _ids(100, 1_000_000)
    other = _ids(500, 2_000_000)
    other[300:332] = text[40:72]
    assert speed_ids.overlaps(text, {"a": other, "b": _ids(500, 3_000_000)}) == [("a", 300, 40)]
    assert Grams([text], gram=32).positions(other) == [300]


def test_overlap_ignores_a_shared_31_window():
    text = _ids(100, 1_000_000)
    other = _ids(500, 2_000_000)
    other[300:331] = text[40:71]
    assert speed_ids.overlaps(text, {"a": other}) == []


def test_grams_default_is_13_and_shared_matches_positions():
    text = _ids(50, 10)
    other = _ids(60, 5000)
    other[7:20] = text[3:16]
    g = Grams([text])
    assert (g.gram, GRAM) == (13, 13)
    assert g.positions(other) == [7]
    assert g.shared(other) == {text[3:16].tobytes()}
    other[7] = 1
    assert g.positions(other) == [] and g.shared(other) == set()


# --- make_ids on crafted inputs: a word-level "tokenizer" over w0..w{words-1}, a text of each word once


def encode(text: str) -> list[int]:
    return [10_000 + int(w[1:]) for w in text.split()]


def _text(tmp_path, words: int):
    text = tmp_path / "text.txt"
    text.write_text(" ".join(f"w{i}" for i in range(words)) + "\n")
    return text


def _make(text, tokens=8192, bos=0, sets=None):
    return speed_ids.make_ids(encode, "tok-sha", text, sets or {}, "cal-sha", bos, tokens)


def test_make_ids(tmp_path):
    text = _text(tmp_path, WORDS)
    d = _make(text)
    assert list(d) == ["version", "tokens", "tokenizer", "text_sha256", "calibration_ids_sha256", "ids"]
    assert (d["version"], d["tokens"], d["tokenizer"], d["calibration_ids_sha256"]) == (
        "v1",
        8192,
        "tok-sha",
        "cal-sha",
    )
    assert d["ids"] == [0, *range(10_000, 10_000 + 8191)]
    assert d["text_sha256"] == hashlib.sha256(text.read_bytes()).hexdigest()


def test_make_ids_without_a_lead_id_takes_all_from_the_text(tmp_path):
    d = _make(_text(tmp_path, WORDS), bos=None)
    assert d["ids"] == list(range(10_000, 10_000 + 8192))


def test_make_ids_32k(tmp_path):
    d = _make(_text(tmp_path, WORDS_32K), tokens=32768)
    assert d["tokens"] == 32768 and d["ids"] == [0, *range(10_000, 10_000 + 32767)]


def test_make_ids_refuses_a_short_text(tmp_path):
    text = _text(tmp_path, WORDS)
    with pytest.raises(ValueError, match=r"only 9000 ids \(< 32767\)"):
        _make(text, tokens=32768)
    with pytest.raises(ValueError, match=r"only 9000 ids \(< 32768\)"):
        _make(text, tokens=32768, bos=None)


def test_make_ids_overlap_names_set_and_position(tmp_path):
    cal = _ids(1000, 900_000)
    cal[500:532] = np.arange(10_000 + 70, 10_000 + 102)
    with pytest.raises(ValueError, match=r"calibration at 500 \(prompt text id 70\)"):
        _make(_text(tmp_path, WORDS), sets={"other": _ids(100, 5), "calibration": cal})


def _calibration(cal_dir, values: np.ndarray, sha: str | None = None) -> None:
    cal_dir.mkdir(parents=True, exist_ok=True)
    raw = values.astype("<u4").tobytes()
    (cal_dir / "ids.u32").write_bytes(raw)
    (cal_dir / "calibration.json").write_text(json.dumps({"ids_sha256": sha or hashlib.sha256(raw).hexdigest()}))


def test_calibration_checks_its_sha(tmp_path):
    _calibration(tmp_path / "c", _ids(10, 1))
    values, sha = speed_ids.calibration(tmp_path / "c")
    assert list(values) == list(range(1, 11)) and len(sha) == 64
    _calibration(tmp_path / "c", _ids(10, 1), "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        speed_ids.calibration(tmp_path / "c")


def test_teacher_sets_are_the_ids_file_and_each_rows_dir_ids_file(tmp_path):
    model = by_id("qwen4")
    (tmp_path / "teacher-qwen4" / "long").mkdir(parents=True)
    ids.write_ids(tmp_path / "teacher-qwen4/long/long.ids.json", {"segments": [{"name": "long", "ids": [1, 2]}]})
    sets = speed_ids.teacher_sets(model, tmp_path)
    assert list(sets) == [f"qwen4.ids.json:{s}" for s in ids.SEGMENTS] + ["long.ids.json:long"]
    assert list(sets["long.ids.json:long"]) == [1, 2]


# --- the committed files, regenerated (each run takes ~1.5 s with its tokenizer and Calibration Set)


@pytest.mark.parametrize(
    "model",
    [
        pytest.param("deepseek", marks=pytest.mark.needs("TTIOM_CHECKPOINT_DIR", "TTIOM_DATA_DIR")),
        pytest.param("qwen4", marks=pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR", "TTIOM_DATA_DIR")),
    ],
)
@pytest.mark.parametrize("tokens", [8192, 32768])
def test_speed_ids_rewrites_the_committed_file(model, tokens, tmp_path):
    out = tmp_path / "ids.json"
    argv = ["speed-ids", "--model", model, "--prompt-tokens", str(tokens), "--out", str(out)]
    assert cli.main(argv) == 0
    assert out.read_bytes() == speed_ids.pairs(by_id(model).speed_prompts)[tokens][1].read_bytes()


def test_speed_ids_takes_a_model_id(capsys):
    assert cli.main(["speed-ids", "--model", "llama"]) == 2
    assert "invalid choice" in capsys.readouterr().err
