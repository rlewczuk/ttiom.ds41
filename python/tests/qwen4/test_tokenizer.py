# SPDX-License-Identifier: Apache-2.0
"""ttiom.qwen4.tokenizer(): Qwen4's shipped tokenizer, on synthetic checkpoint files and on the real ones."""

import hashlib
import importlib
import os
from pathlib import Path

import pytest

import ttiom.qwen4
from ttiom.qwen4 import testing

module = importlib.import_module("ttiom.qwen4.tokenizer")  # ttiom.qwen4.tokenizer is the function

BASE = testing.BASE
RESERVED = testing.RESERVED
ORACLE = testing.oracle_source()


def write_checkpoint(directory: Path, monkeypatch, **kwargs) -> Path:
    """Synthetic tokenizer files with PINS and VOCAB_SIZE patched to match them."""
    pins, size = testing.write_checkpoint(directory, **kwargs)
    monkeypatch.setattr(module, "PINS", pins)
    monkeypatch.setattr(module, "VOCAB_SIZE", size)
    return directory


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    return ttiom.qwen4.tokenizer(write_checkpoint(tmp_path / "ckpt", monkeypatch))


def test_reads_the_oracle_constants_by_ast():
    pat_str, reserved = module.oracle_constants(ORACLE.encode())
    assert pat_str == module.PAT_STR
    assert reserved == RESERVED


def test_specials_become_ids_only_with_allow_special(synthetic):
    n = len(BASE)
    text = "x<think>ab"
    with_specials = synthetic.tokenize_segment(text, allow_special=True)
    assert with_specials == [255 - ord("x"), n, n - 2]
    assert synthetic.encode(text) == with_specials
    plain = synthetic.tokenize_segment(text, allow_special=False)
    assert n not in plain
    assert synthetic.decode(plain) == text


def test_decode_round_trips_and_replaces_partial_utf8(synthetic):
    text = "Zażółć ab 12\n\n"
    assert synthetic.decode(synthetic.encode(text)) == text
    assert synthetic.decode([255 - 0xC3]) == "�"


def test_the_slots_without_an_added_token_are_reserved_names(synthetic):
    n = len(BASE)
    assert synthetic.special_tokens == {
        "<think>": n,
        "<|fim_prefix|>": n + 1,
        f"<|reserved_token_{n + 2}|>": n + 2,
        f"<|reserved_token_{n + 3}|>": n + 3,
    }
    assert synthetic.encode(f"<|reserved_token_{n + 3}|>") == [n + 3]


def test_cached_per_directory(tmp_path, monkeypatch):
    directory = write_checkpoint(tmp_path / "ckpt", monkeypatch)
    assert ttiom.qwen4.tokenizer(directory) is ttiom.qwen4.tokenizer(str(directory))


@pytest.mark.parametrize("name", ["tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py"])
def test_a_changed_byte_in_a_pinned_file_fails_naming_it(tmp_path, monkeypatch, name):
    directory = write_checkpoint(tmp_path / "ckpt", monkeypatch)
    data = bytearray((directory / name).read_bytes())
    data[0] ^= 1
    (directory / name).write_bytes(bytes(data))
    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        ttiom.qwen4.tokenizer(directory)


def test_a_pretokenize_regex_other_than_pat_str_fails(tmp_path, monkeypatch):
    directory = write_checkpoint(tmp_path / "ckpt", monkeypatch, regex=r"\s+")
    with pytest.raises(ValueError, match="pretokenize_regex"):
        ttiom.qwen4.tokenizer(directory)


def test_another_vocabulary_size_fails(tmp_path, monkeypatch):
    directory = write_checkpoint(tmp_path / "ckpt", monkeypatch)
    monkeypatch.setattr(module, "VOCAB_SIZE", 248_320)
    with pytest.raises(ValueError, match="248320"):
        ttiom.qwen4.tokenizer(directory)


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_real_checkpoint():
    tok = ttiom.qwen4.tokenizer()
    assert tok.config["pretokenize_regex"] == tok.pat_str == module.PAT_STR
    assert tok.encoding.n_vocab == 248_320
    assert len(tok.ranks) == 248_044
    assert tok.special_tokens["<|im_end|>"] == 248_046
    root = Path(os.environ["TTIOM_QWEN4_CHECKPOINT_DIR"])
    for name, pin in module.PINS.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == pin
