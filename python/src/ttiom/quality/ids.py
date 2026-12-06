# SPDX-License-Identifier: Apache-2.0
"""The Teacher's texts and their ids files (DeepSeek's set.ids.json, Qwen's qwen4.ids.json): Strata's format
(tools/quant_quality.py cmd_ids) plus the sha256 of the tokenizer file that made it."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from tokenizers import Tokenizer

SEGMENTS = ("code", "docs", "english", "multilingual", "agent")
# the editable install keeps the package inside the checkout: python/src/ttiom/quality/ids.py
TEXTS_DIR = Path(__file__).resolve().parents[4] / "data" / "teacher"
SEG_TOKENS = 1000


def make_ids(
    encode: Callable[[str], list[int]], tokenizer_sha: str, set_dir: Path = TEXTS_DIR, seg_tokens: int = SEG_TOKENS
) -> dict:
    """The first seg_tokens ids of each text by `encode` (no BOS; the special texts in it matched); `tokenizer_sha`
    names the tokenizer file. A text with fewer ids raises ValueError."""
    segments = []
    for name in SEGMENTS:
        ids = encode((set_dir / f"{name}.txt").read_text(encoding="utf-8"))
        if len(ids) < seg_tokens:
            raise ValueError(f"{name}: only {len(ids)} tokens (< {seg_tokens})")
        segments.append({"name": name, "ids": ids[:seg_tokens]})
    return {"version": "v1", "seg_tokens": seg_tokens, "tokenizer": tokenizer_sha, "segments": segments}


def deepseek_encode(tokenizer: Path) -> tuple[Callable[[str], list[int]], str]:
    """DeepSeek's tokenizer.json as make_ids' encode (added tokens such as agent's <think> matched) and its sha256."""
    raw = tokenizer.read_bytes()  # an OSError when missing; tokenizers raises a bare Exception
    tok = Tokenizer.from_str(raw.decode())
    return (lambda text: tok.encode(text, add_special_tokens=False).ids), hashlib.sha256(raw).hexdigest()


def write_ids(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data) + "\n")


def read_ids(path: Path) -> dict[str, list[int]]:
    """An ids file -> {segment: ids}, in its order."""
    return {s["name"]: s["ids"] for s in json.loads(path.read_text())["segments"]}
