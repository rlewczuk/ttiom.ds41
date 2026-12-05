# SPDX-License-Identifier: Apache-2.0
"""The tokenizer.ggml.* keys of Qwen4's tokenizer (pre "qwen4"), from its checkpoint files.

    python -m ttiom.convert.qwen4_tokenizer <checkpoint-dir> <out.gguf>

writes them as a header-only GGUF (no tensors), which ttiom::Tokenizer reads. Base tokens are GPT-2's
byte-to-unicode form of their tiktoken bytes (as Qwen4Tokenizer.decoder), specials their raw text; there is no
merges list (the rank is the token id). The checkpoint is refused when it is not the tokenizer ttiom implements.
"""

import argparse
import sys
from pathlib import Path

import gguf
from gguf import GGUFValueType as V

from ttiom.qwen4 import tokenizer as qwen4_tokenizer
from ttiom.qwen4.tokenizer import PAT_STR

# GGUF token types.
NORMAL, CONTROL, USER_DEFINED = 1, 3, 4
BOS_TEXT = "<|endoftext|>"  # llama.cpp's convention; Qwen prepends no BOS, and nothing in ttiom prepends bos()
EOS_TEXT = "<|im_end|>"  # tokenizer_config.json's eos_token


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-to-unicode map (transformers.convert_slow_tokenizer.bytes_to_unicode)."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def _check_specials(texts: list[str]) -> None:
    """No special text contains or overlaps another: then longest-first matching equals tiktoken's leftmost."""
    prefixes = {t[:k] for t in texts for k in range(1, len(t))}
    for t in texts:
        for other in texts:
            if other != t and other in t:
                raise ValueError(f"special {t!r} contains special {other!r}")
        for k in range(1, len(t)):
            if t[k:] in prefixes:
                raise ValueError(f"special {t!r} overlaps another special at {t[k:]!r}")


def metadata(checkpoint_dir: Path | str) -> list[tuple]:
    """The tokenizer.ggml.* keys as (key, GGUF type, value[, item type]) tuples."""
    tok = qwen4_tokenizer(checkpoint_dir)
    if tok.pat_str != PAT_STR:
        raise ValueError(f"{checkpoint_dir}: pat_str differs from the regex ttiom implements (split_qwen4)")
    n_base = len(tok.ranks)
    if sorted(tok.ranks.values()) != list(range(n_base)):
        raise ValueError(f"{checkpoint_dir}: the base ranks are not 0..{n_base - 1}")
    missing = [b for b in range(256) if bytes([b]) not in tok.ranks]
    if missing:
        raise ValueError(f"{checkpoint_dir}: no base token for byte {missing[0]}")
    size = n_base + len(tok.special_tokens)  # tokenizer() checked it against VOCAB_SIZE

    byte_encoder = bytes_to_unicode()
    tokens = [""] * size
    for raw, rank in tok.ranks.items():
        tokens[rank] = "".join(byte_encoder[b] for b in raw)
    added = tok.config.get("added_tokens_decoder", {})
    types = [NORMAL] * size
    for text, token_id in tok.special_tokens.items():
        tokens[token_id] = text
        entry = added.get(str(token_id))
        types[token_id] = USER_DEFINED if entry is not None and not entry.get("special", True) else CONTROL
    seen: dict[str, int] = {}
    for token_id, text in enumerate(tokens):
        if text in seen:
            raise ValueError(f"{checkpoint_dir}: token {token_id} repeats the text of token {seen[text]}: {text!r}")
        seen[text] = token_id
    _check_specials(list(tok.special_tokens))

    return [
        ("tokenizer.ggml.model", V.STRING, "gpt2"),
        ("tokenizer.ggml.pre", V.STRING, "qwen4"),
        ("tokenizer.ggml.tokens", V.ARRAY, tokens, V.STRING),
        ("tokenizer.ggml.token_type", V.ARRAY, types, V.INT32),
        ("tokenizer.ggml.bos_token_id", V.UINT32, tok.special_tokens[BOS_TEXT]),
        ("tokenizer.ggml.eos_token_id", V.UINT32, tok.special_tokens[EOS_TEXT]),
    ]


def write(checkpoint_dir: Path | str, out: Path | str) -> None:
    """metadata(checkpoint_dir) as a header-only GGUF at `out`."""
    writer = gguf.GGUFWriter(Path(out), "qwen4")
    for key, vtype, value, *sub in metadata(checkpoint_dir):
        writer.add_key_value(key, value, vtype, sub[0] if sub else None)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    write(args.checkpoint_dir, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
