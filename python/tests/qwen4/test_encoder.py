# SPDX-License-Identifier: Apache-2.0
"""ttiom.qwen4.encoder(): the vendored shipped chat encoder, checked against its pin, on TOKENIZER's tokenizer."""

import hashlib
import importlib
import os
from pathlib import Path

import pytest

import ttiom.qwen4
from ttiom.qwen4 import testing

module = importlib.import_module("ttiom.qwen4.encoder")  # ttiom.qwen4.encoder is the function


def test_the_vendored_body_has_the_pin():
    assert hashlib.sha256(module.body(module.PATH)).hexdigest() == module.PIN
    assert module.PIN == "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"


def test_a_changed_byte_in_the_vendored_copy_fails_naming_it(tmp_path, monkeypatch):
    copy = tmp_path / "encoding_qwen4.py"
    data = bytearray(module.PATH.read_bytes())
    data[-2] ^= 1
    copy.write_bytes(bytes(data))
    monkeypatch.setattr(module, "PATH", copy)
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    with pytest.raises(ValueError, match=r"encoding_qwen4\.py"):
        ttiom.qwen4.encoder(tmp_path / "ckpt")


def test_renders_a_chat_on_the_tokenizer(tmp_path, monkeypatch):
    tok = testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = ttiom.qwen4.encoder(tmp_path / "ckpt")
    assert enc.tok is tok
    assert ttiom.qwen4.encoder(str(tmp_path / "ckpt")) is enc
    messages = [{"role": "user", "content": "ab"}, {"role": "assistant", "content": "x", "reasoning_content": "y"}]
    ids = enc.render_tokens(messages)
    assert tok.decode(ids) == (
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\n<think>y</think>x<|im_end|>\n"
    )
    assert ids[0] == tok.special_tokens["<|im_start|>"]


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_checkpoint_copy_equals_the_vendored_body():
    shipped = (Path(os.environ["TTIOM_QWEN4_CHECKPOINT_DIR"]) / "encoding_qwen4.py").read_bytes()
    assert hashlib.sha256(shipped).hexdigest() == module.PIN
    assert shipped == module.body(module.PATH)


def test_body_skips_only_the_leading_comment_lines(tmp_path):
    path = tmp_path / "f.py"
    path.write_bytes(b"# a\n# b\n'''doc'''\n# c\n")
    assert module.body(path) == b"'''doc'''\n# c\n"
