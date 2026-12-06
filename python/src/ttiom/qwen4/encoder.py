# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's shipped chat encoder (`encoding_qwen4.Qwen4ChatEncoder`, vendored next to this file) on
`ttiom.qwen4.tokenizer()`, and its segments as protocol parts. The vendored copy runs only after the bytes below its
header match PIN."""

import functools
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

from ttiom.qwen4.tokenizer import tokenizer

PATH = Path(__file__).resolve().parent / "encoding_qwen4.py"
# sha256 of the checkpoint's encoding_qwen4.py: the vendored copy's bytes after its leading `#` lines.
PIN = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
# The special texts: <|endoftext|> and encoding_qwen4.py's control-text constants, IM_START ... AUDIO_PAD.
SPECIALS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
)
_SPECIAL_RE = re.compile("(" + "|".join(re.escape(s) for s in sorted(SPECIALS, key=len, reverse=True)) + ")")


def body(path: Path) -> bytes:
    """The bytes of `path` after its leading `#` lines (the header ttiom adds to a vendored file)."""
    lines = Path(path).read_bytes().splitlines(keepends=True)
    start = 0
    while start < len(lines) and lines[start].startswith(b"#"):
        start += 1
    return b"".join(lines[start:])


@functools.cache
def _module(path: Path):
    digest = hashlib.sha256(body(path)).hexdigest()
    if digest != PIN:
        raise ValueError(f"{path}: encoding_qwen4.py's body has sha256 {digest}, expected {PIN}")
    name = "ttiom.qwen4.encoding_qwen4"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve the module's annotations through sys.modules
    spec.loader.exec_module(module)
    return module


@functools.cache
def _encoder(path: Path, tok):
    return _module(path).Qwen4ChatEncoder(tok)


def encoding():
    """The vendored encoding_qwen4 module, loaded once; ValueError naming encoding_qwen4.py when it does not match
    PIN. `encoding().Qwen4ChatEncoder(None).encode(...)` renders segments without a tokenizer."""
    return _module(PATH)


def segment_parts(segments) -> list[str | dict]:
    """The encoder's segments as protocol parts: an allow_special segment split at SPECIALS into {"special": text}
    items and the strings between, any other segment one string; empty strings dropped, nothing merged across
    segments."""
    parts: list[str | dict] = []
    for segment in segments:
        pieces = _SPECIAL_RE.split(segment.text) if segment.allow_special else [segment.text]
        for i, piece in enumerate(pieces):
            if i % 2:
                parts.append({"special": piece})
            elif piece:
                parts.append(piece)
    return parts


def encoder(checkpoint_dir: Path | str | None = None):
    """A Qwen4ChatEncoder on the tokenizer of `checkpoint_dir` (default: TTIOM_QWEN4_CHECKPOINT_DIR), cached per
    directory; ValueError naming encoding_qwen4.py when the vendored copy does not match PIN."""
    return _encoder(PATH, tokenizer(checkpoint_dir))
