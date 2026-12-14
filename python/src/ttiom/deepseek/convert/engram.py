# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram hash-table generation directly from tokenizer.json and inference/config.json."""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType

from ttiom.ref import tokenizer as ref_tokenizer
from ttiom.ref.engram import EngramLayout, NgramHash, compressed_token_map
from ttiom.ref.weights import ModelArgs, config

HASH_TABLES = (
    "engram_token_map.weight",
    "engram_primes.weight",
    "engram_offsets.weight",
    "engram_multipliers.weight",
)

_GGML = {
    np.dtype("<i4"): GGMLQuantizationType.I32,
    np.dtype("<i8"): GGMLQuantizationType.I64,
}


def hash_tables(
    checkpoint_dir: Path | str,
    args: ModelArgs | None = None,
) -> dict[str, tuple[GGMLQuantizationType, tuple[int, ...], bytes]]:
    """Compute the four Engram hash-table tensors via ttiom.ref.engram (no ISTA dependency).

    Returns {name: (ggml_type, ne, little_endian_bytes)} in HASH_TABLES order.
    """
    root = Path(checkpoint_dir)
    if args is None:
        args = config(root)
    tok = ref_tokenizer.load(root / "tokenizer.json")
    _, compressed_size = compressed_token_map(tok)
    if compressed_size != args.engram_compressed_vocab_size:
        raise ValueError(
            f"engram_compressed_vocab_size is {args.engram_compressed_vocab_size}, "
            f"but tokenizer.json compresses to {compressed_size}"
        )
    h = NgramHash(args, EngramLayout.from_args(args), tok)
    n = len(args.engram_layer_ids)
    arrays = {
        "engram_token_map.weight": h.token_map.numpy().astype("<i4"),
        "engram_primes.weight": h.primes.reshape(n, -1).numpy().astype("<i8"),
        "engram_offsets.weight": h.offsets.numpy().reshape(n, -1).astype("<i8"),
        "engram_multipliers.weight": h.multipliers.numpy().astype("<i8"),
    }
    return {name: (_GGML[arr.dtype], tuple(reversed(arr.shape)), arr.tobytes()) for name, arr in arrays.items()}
