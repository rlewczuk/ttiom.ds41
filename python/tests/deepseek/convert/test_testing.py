# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek-V4.1 mini checkpoint and profile test helpers."""

import json

import pytest

from ttiom.deepseek.convert import testing
from ttiom.ref import usage_profile


def test_write_mini_checkpoint_creates_expected_files(mini_checkpoint):
    assert (mini_checkpoint / "model.safetensors.index.json").is_file()
    assert (mini_checkpoint / "config.json").is_file()
    assert (mini_checkpoint / "inference" / "config.json").is_file()
    assert (mini_checkpoint / "tokenizer.json").is_file()
    assert (mini_checkpoint / "tokenizer_config.json").is_file()
    tok_cfg = json.loads((mini_checkpoint / "tokenizer_config.json").read_text())
    assert tok_cfg["bos_token"] == testing.SPECIAL_TOKENS[0]
    assert tok_cfg["eos_token"] == testing.SPECIAL_TOKENS[1]
    assert tok_cfg["pad_token"] == testing.SPECIAL_TOKENS[2]


def test_mini_shape_validation():
    with pytest.raises(ValueError):
        testing.MiniShape(layers=3)
    with pytest.raises(ValueError):
        testing.MiniShape(hidden=100)


def test_write_mini_profile(tmp_path):
    path = testing.write_mini_profile(tmp_path / "usage-profile.shipped")
    usage_profile.check(path, testing.DEFAULT_SHAPE.layers, testing.DEFAULT_SHAPE.experts)
