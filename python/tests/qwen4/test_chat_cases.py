# SPDX-License-Identifier: Apache-2.0
"""Qwen's chat-format oracles (test/chat/qwen4/*_oracle.py) and what they build on: ttiom.qwen4.encoding(),
SPECIALS and segment_parts(). The committed case files are current with the vendored encoder and detector."""

import importlib
import importlib.util
from pathlib import Path

import pytest

import ttiom.qwen4

encoder_module = importlib.import_module("ttiom.qwen4.encoder")  # ttiom.qwen4.encoder is the function
ORACLES = Path(__file__).resolve().parents[3] / "test" / "chat" / "qwen4"


def test_encoding_is_the_pinned_module():
    module = ttiom.qwen4.encoding()
    assert module is ttiom.qwen4.encoding()
    assert module.__name__ == "ttiom.qwen4.encoding_qwen4"
    assert module.IM_START == "<|im_start|>"


def test_renders_without_a_tokenizer():
    encoding = ttiom.qwen4.encoding()
    segments = encoding.Qwen4ChatEncoder(None).encode(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True, reasoning_effort="off"
    )
    assert "".join(s.text for s in segments) == (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )


def test_specials_are_the_vendored_control_texts_and_endoftext():
    encoding = ttiom.qwen4.encoding()
    names = ("IM_START", "IM_END", "TOOL_CALL_O", "TOOL_CALL_C", "TOOL_RESP_O", "TOOL_RESP_C", "THINK_O", "THINK_C")
    names += ("VISION_START", "VISION_END", "IMAGE_PAD", "VIDEO_PAD", "AUDIO_START", "AUDIO_END", "AUDIO_PAD")
    assert ttiom.qwen4.SPECIALS == ("<|endoftext|>", *(getattr(encoding, name) for name in names))
    assert len(set(ttiom.qwen4.SPECIALS)) == 16


def test_segment_parts_splits_special_segments_only():
    Segment = ttiom.qwen4.encoding().EncodeSegment
    segments = [
        Segment("<|im_start|>user\n", True),
        Segment("a<|im_end|>b<think>", False),
        Segment("", False),
        Segment("x", False),
        Segment("\n<|im_end|>\n<tool_call><|endoftext|>", True),
        Segment("<think></think>", True),
    ]
    assert ttiom.qwen4.segment_parts(segments) == [
        {"special": "<|im_start|>"},
        "user\n",
        "a<|im_end|>b<think>",
        "x",
        "\n",
        {"special": "<|im_end|>"},
        "\n",
        {"special": "<tool_call>"},
        {"special": "<|endoftext|>"},
        {"special": "<think>"},
        {"special": "</think>"},
    ]


def load_oracle(name):
    spec = importlib.util.spec_from_file_location(f"qwen4_{name}", ORACLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["encoding_oracle", "parser_oracle", "grammar_oracle"])
def test_committed_cases_are_current(name):
    assert load_oracle(name).main(["--check"]) == 0
