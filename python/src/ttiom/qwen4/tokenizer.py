# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's shipped tokenizer, built as `tokenization_qwen4.Qwen4Tokenizer.__init__` builds it, without
transformers: the one Python construction of it (the metadata builder, the oracle of test/tokenizer and the text
tools use it).

The checkpoint's files are checked against PINS before use; `pat_str` and `num_reserved_special_tokens` are read from
`tokenization_qwen4.py` by `ast`, never by importing it.
"""

import ast
import base64
import dataclasses
import functools
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import tiktoken

from ttiom import paths

# sha256 of the checkpoint files the tokenizer reads.
PINS = {
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}
# Qwen4Tokenizer's hard-coded vocabulary size: 248,044 base tokens and 276 special slots.
VOCAB_SIZE = 248_320
# The pre-tokenizer regex ttiom implements (split_qwen4, src/tokenizer/unicode.cpp).
PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def read_pinned(checkpoint_dir: Path, name: str) -> bytes:
    """The bytes of a checkpoint file; ValueError naming it unless its sha256 is PINS[name]."""
    path = Path(checkpoint_dir) / name
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != PINS[name]:
        raise ValueError(f"{path}: sha256 {digest}, expected {PINS[name]}")
    return data


def oracle_constants(source: bytes) -> tuple[str, int]:
    """Qwen4Tokenizer's `pat_str` and `num_reserved_special_tokens` from tokenization_qwen4.py's source."""
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ClassDef) and node.name == "Qwen4Tokenizer":
            for item in node.body:
                if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                    found[item.targets[0].id] = item.value
    try:
        pat_str = ast.literal_eval(found["pat_str"])
        reserved = ast.literal_eval(found["num_reserved_special_tokens"])
    except (KeyError, ValueError) as e:
        raise ValueError(f"tokenization_qwen4.py: no literal Qwen4Tokenizer.{e}") from None
    if not isinstance(pat_str, str) or not isinstance(reserved, int):
        raise ValueError("tokenization_qwen4.py: pat_str is not a string or num_reserved_special_tokens not an int")
    return pat_str, reserved


def parse_ranks(data: bytes) -> dict[bytes, int]:
    """tiktoken.load.load_tiktoken_bpe's parse: one "<base64 token> <rank>" per line."""
    return {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in data.splitlines() if line)}


@dataclasses.dataclass(frozen=True, eq=False)
class Qwen4Tokenizer:
    encoding: tiktoken.Encoding
    ranks: dict[bytes, int]  # the base tokens (tiktoken.model)
    special_tokens: dict[str, int]  # the 276 slots: tokenizer_config.json's added tokens, else <|reserved_token_N|>
    config: dict  # tokenizer_config.json
    pat_str: str  # Qwen4Tokenizer.pat_str

    def tokenize_segment(self, text: str, *, allow_special: bool) -> list[int]:
        """Qwen4Tokenizer.tokenize_segment: with allow_special every special text becomes its id, else none does."""
        if allow_special:
            return self.encoding.encode(text, allowed_special="all")
        return self.encoding.encode(text, disallowed_special=())

    def encode(self, text: str) -> list[int]:
        return self.tokenize_segment(text, allow_special=True)

    def decode(self, ids: Iterable[int]) -> str:
        return self.encoding.decode(list(ids))


def tokenizer(checkpoint_dir: Path | str | None = None) -> Qwen4Tokenizer:
    """The tokenizer of `checkpoint_dir` (default: TTIOM_QWEN4_CHECKPOINT_DIR), cached per directory."""
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else paths.require("TTIOM_QWEN4_CHECKPOINT_DIR")
    return _load(directory.expanduser().resolve())


@functools.cache
def _load(directory: Path) -> Qwen4Tokenizer:
    ranks = parse_ranks(read_pinned(directory, "tiktoken.model"))
    config = json.loads(read_pinned(directory, "tokenizer_config.json"))
    pat_str, reserved = oracle_constants(read_pinned(directory, "tokenization_qwen4.py"))
    if config.get("pretokenize_regex") != pat_str:
        raise ValueError(f"{directory}: tokenizer_config.json's pretokenize_regex differs from Qwen4Tokenizer.pat_str")
    known = {int(token_id): token["content"] for token_id, token in config.get("added_tokens_decoder", {}).items()}
    first = len(ranks)
    special_tokens = {
        known.get(token_id, f"<|reserved_token_{token_id}|>"): token_id for token_id in range(first, first + reserved)
    }
    encoding = tiktoken.Encoding(
        name="tiktoken.model", pat_str=pat_str, mergeable_ranks=ranks, special_tokens=special_tokens
    )
    if encoding.n_vocab != VOCAB_SIZE:
        raise ValueError(f"{directory}: vocabulary of {encoding.n_vocab} tokens, expected {VOCAB_SIZE}")
    return Qwen4Tokenizer(encoding, ranks, special_tokens, config, pat_str)
