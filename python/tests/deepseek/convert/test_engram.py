# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek-V4.1 Engram hash-table computation without ISTA."""

import dataclasses

import gguf
import numpy as np
import pytest

from ttiom.deepseek.convert import engram
from ttiom.ref import tokenizer as ref_tokenizer
from ttiom.ref.engram import EngramLayout, NgramHash
from ttiom.ref.weights import config

QT = gguf.GGMLQuantizationType


def test_hash_tables_match_ref_engram_without_ista(mini_checkpoint):
    args = config(mini_checkpoint)
    tables = engram.hash_tables(mini_checkpoint, args)
    assert tuple(tables.keys()) == engram.HASH_TABLES

    tok = ref_tokenizer.load(mini_checkpoint / "tokenizer.json")
    ref = NgramHash(args, EngramLayout.from_args(args), tok)
    n = len(args.engram_layer_ids)

    expected = {
        "engram_token_map.weight": (QT.I32, (args.vocab_size,), ref.token_map.numpy().astype("<i4")),
        "engram_primes.weight": (QT.I64, (24, n), ref.primes.reshape(n, -1).numpy().astype("<i8")),
        "engram_offsets.weight": (QT.I64, (24, n), ref.offsets.numpy().reshape(n, -1).astype("<i8")),
        "engram_multipliers.weight": (QT.I64, (4, n), ref.multipliers.numpy().astype("<i8")),
    }
    for name, (want_type, want_ne, want_arr) in expected.items():
        ttype, ne, data = tables[name]
        assert ttype == want_type
        assert ne == want_ne
        assert data == want_arr.tobytes()
        assert np.array_equal(np.frombuffer(data, dtype=want_arr.dtype).reshape(want_arr.shape), want_arr)


def test_hash_tables_rejects_compressed_vocab_size_mismatch(mini_checkpoint):
    args = dataclasses.replace(config(mini_checkpoint), engram_compressed_vocab_size=1)
    with pytest.raises(ValueError, match="engram_compressed_vocab_size"):
        engram.hash_tables(mini_checkpoint, args)
