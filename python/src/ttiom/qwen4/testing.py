# SPDX-License-Identifier: Apache-2.0
"""Synthetic Qwen4 tokenizer files for the tests: a few base tokens, specials and the oracle's constants."""

import base64
import hashlib
import importlib
import json
from pathlib import Path

from ttiom.qwen4.tokenizer import PAT_STR

# Ranks: the 256 bytes in reverse order, then "ab" and "<t".
BASE = [bytes([b]) for b in reversed(range(256))] + [b"ab", b"<t"]
RESERVED = 4


def oracle_source(pat_str: str = PAT_STR, reserved: int = RESERVED) -> str:
    return f"class Qwen4Tokenizer:\n    num_reserved_special_tokens = {reserved}\n    pat_str = {pat_str!r}\n"


def write_checkpoint(
    directory: Path,
    *,
    base: list[bytes] = BASE,
    oracle: str | None = None,
    regex: str | None = None,
    added: dict[int, tuple[str, bool]] | None = None,
    reserved: int = RESERVED,
) -> tuple[dict[str, str], int]:
    """Writes tiktoken.model, tokenizer_config.json and tokenization_qwen4.py into `directory`; returns their
    sha256 pins and the vocabulary size, for the tests to patch PINS and VOCAB_SIZE with. `added`: id -> (text,
    special) of tokenizer_config.json's added_tokens_decoder (default <think> and a non-special <|fim_prefix|>)."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tiktoken.model").write_bytes(
        b"".join(base64.b64encode(t) + b" %d\n" % rank for rank, t in enumerate(base))
    )
    n = len(base)
    if added is None:
        added = {n: ("<think>", True), n + 1: ("<|fim_prefix|>", False)}
    config = {
        "added_tokens_decoder": {str(i): {"content": text, "special": special} for i, (text, special) in added.items()},
        "pretokenize_regex": PAT_STR if regex is None else regex,
    }
    (directory / "tokenizer_config.json").write_text(json.dumps(config))
    (directory / "tokenization_qwen4.py").write_text(oracle_source(reserved=reserved) if oracle is None else oracle)
    names = ("tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py")
    pins = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
    return pins, n + reserved


# The chat protocol's control texts, as specials of chat_tokenizer's checkpoint, in this order after its base tokens.
CHAT_SPECIALS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>")


def chat_tokenizer(directory: Path, monkeypatch):
    r"""ttiom.qwen4.tokenizer() on synthetic files with CHAT_SPECIALS and a "\n\n" base token (BASE + [b"\n\n"]),
    so the shipped encoder renders with it; PINS and VOCAB_SIZE are patched through `monkeypatch`."""
    module = importlib.import_module("ttiom.qwen4.tokenizer")  # ttiom.qwen4.tokenizer is the function
    base = [*BASE, b"\n\n"]
    added = {len(base) + i: (text, True) for i, text in enumerate(CHAT_SPECIALS)}
    pins, size = write_checkpoint(directory, base=base, added=added, reserved=len(CHAT_SPECIALS))
    monkeypatch.setattr(module, "PINS", {**module.PINS, **pins})
    monkeypatch.setattr(module, "VOCAB_SIZE", size)
    return module.tokenizer(directory)
