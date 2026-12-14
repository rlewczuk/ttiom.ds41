# SPDX-License-Identifier: Apache-2.0
"""Tests for DeepSeek-V4.1 portable GGUF tensor rules and shard-0 metadata KVs."""

import dataclasses

import gguf
import pytest

from ttiom.convert.sources import Checkpoint, TensorInfo
from ttiom.deepseek.convert import rules
from ttiom.deepseek.convert.testing import DEFAULT_SHAPE, MiniShape, mini_args
from ttiom.ref.weights import config

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


def test_tensor_specs_maps_dense_experts_engram_and_excludes(mini_checkpoint):
    args = config(mini_checkpoint)
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    specs = rules.tensor_specs(ckpt, args)
    by_name = {s.name: s for s in specs}

    # Global dense tensors
    assert by_name["token_embd.weight"].ggml_type == QT.BF16
    assert by_name["token_embd.weight"].ne == (args.dim, args.vocab_size)
    assert by_name["output.weight"].ggml_type == QT.BF16
    assert by_name["output.weight"].ne == (args.dim, args.vocab_size)
    assert by_name["output_norm.weight"].ggml_type == QT.F32
    assert by_name["output_norm.weight"].ne == (args.dim,)

    # Un-reshaped wo_a (2-D [K, N]), norms widened to F32, FP8+scale folded to BF16
    wo_a = by_name["blk.0.attn_output_a.weight"]
    assert wo_a.ggml_type == QT.BF16
    assert len(wo_a.ne) == 2
    assert wo_a.sources == ("layers.0.attn.wo_a.weight", "layers.0.attn.wo_a.scale")

    assert by_name["blk.0.attn_norm.weight"].ggml_type == QT.F32
    assert by_name["blk.0.attn_sinks.weight"].ggml_type == QT.F32
    assert by_name["blk.0.exp_probs_b.bias"].ggml_type == QT.F32
    assert by_name["blk.0.hc_attn_fn.weight"].ggml_type == QT.F32

    # Stacked MXFP4 routed experts for every layer
    for layer in range(args.n_layers):
        for mat, k, n in (
            ("gate", args.dim, args.moe_inter_dim),
            ("up", args.dim, args.moe_inter_dim),
            ("down", args.moe_inter_dim, args.dim),
        ):
            s = by_name[f"blk.{layer}.ffn_{mat}_exps.weight"]
            assert s.kind == "mxfp4_exps"
            assert s.ggml_type == QT.MXFP4
            assert s.ne == (k, n, args.n_routed_experts)
            assert s.nbytes == (k // 32) * 17 * n * args.n_routed_experts

    # Engram unpadded row tables
    for layer, n_rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        s = by_name[f"blk.{layer}.engram_embed.weight"]
        assert s.kind == "engram_embed"
        assert s.ggml_type == QT.I8
        assert s.ne == (264, n_rows)
        assert s.nbytes == 264 * n_rows

    # Excluded tensors must not appear
    for name in by_name:
        assert not name.startswith(("mtp.", "vision.", "aligner.", "image_"))
        assert "bias_vl" not in name


def test_metadata_kvs_has_all_required_keys_and_types(mini_checkpoint):
    args = config(mini_checkpoint)
    kvs = rules.metadata_kvs(mini_checkpoint, args)
    kv_map = {kv[0]: kv for kv in kvs}

    # No ttiom-* or header_pad keys
    assert not any(k.startswith("ttiom") or "header_pad" in k for k in kv_map)

    # General keys
    assert kv_map["general.architecture"] == ("general.architecture", VT.STRING, "deepseek41")
    assert kv_map["general.type"] == ("general.type", VT.STRING, "model")
    assert kv_map["general.name"] == ("general.name", VT.STRING, rules.MODEL_NAME)

    # Spot-check all 31 ModelArgs keys + 15 llama.cpp compat + 9 Engram + tokenizer keys
    expected_u32 = {
        "deepseek41.vocab_size": args.vocab_size,
        "deepseek41.embedding_length": args.dim,
        "deepseek41.block_count": args.n_layers,
        "deepseek41.attention.key_length": args.head_dim,
        "deepseek41.attention.value_length": args.head_dim,
        "deepseek41.attention.indexer.key_length": args.index_head_dim,
        "deepseek41.attention.sliding_window": args.window_size,
        "deepseek41.attention.candidate_source_layer_id": args.candidate_source_layer,
        "deepseek41.expert_used_count": args.n_activated_experts,
        "deepseek41.expert_count": args.n_routed_experts,
        "deepseek41.expert_feed_forward_length": args.moe_inter_dim,
        "deepseek41.hyper_connection.count": args.hc_mult,
        "deepseek41.hyper_connection.sinkhorn_iterations": args.hc_sinkhorn_iters,
        "deepseek41.attention.head_count": args.n_heads,
        "deepseek41.attention.head_count_kv": 1,
        "deepseek41.attention.q_lora_rank": args.q_lora_rank,
        "deepseek41.rope.dimension_count": args.rope_head_dim,
        "deepseek41.attention.output_group_count": args.o_groups,
        "deepseek41.attention.output_lora_rank": args.o_lora_rank,
        "deepseek41.rope.scaling.original_context_length": args.original_seq_len,
        "deepseek41.engram_head_dim": args.engram_head_dim,
        "deepseek41.engram_n_heads": args.engram_n_heads,
        "deepseek41.engram_max_ngram_size": args.engram_max_ngram_size,
        "deepseek41.engram_vocab_size": args.engram_vocab_size,
        "deepseek41.engram_compressed_vocab_size": args.engram_compressed_vocab_size,
        "deepseek41.engram_pad_token_id": args.engram_pad_id,
    }
    for key, val in expected_u32.items():
        assert kv_map[key] == (key, VT.UINT32, val)

    assert kv_map["deepseek41.engram.present"] == ("deepseek41.engram.present", VT.BOOL, True)
    assert kv_map["deepseek41.engram.layer_ids"] == (
        "deepseek41.engram.layer_ids",
        VT.ARRAY,
        list(args.engram_layer_ids),
        VT.INT32,
    )
    assert kv_map["deepseek41.engram.num_embeddings"] == (
        "deepseek41.engram.num_embeddings",
        VT.ARRAY,
        list(args.engram_num_embeddings),
        VT.INT32,
    )
    assert kv_map["deepseek41.swiglu_clamp_shexp"] == (
        "deepseek41.swiglu_clamp_shexp",
        VT.ARRAY,
        [float(args.swiglu_limit)] * args.n_layers,
        VT.FLOAT32,
    )
    assert kv_map["deepseek41.swiglu_clamp_exp"] == (
        "deepseek41.swiglu_clamp_exp",
        VT.ARRAY,
        [float(args.swiglu_limit)] * args.n_layers,
        VT.FLOAT32,
    )

    # Tokenizer keys
    assert kv_map["tokenizer.ggml.model"] == ("tokenizer.ggml.model", VT.STRING, "gpt2")
    assert kv_map["tokenizer.ggml.pre"] == ("tokenizer.ggml.pre", VT.STRING, "joyai-llm")
    tokens = kv_map["tokenizer.ggml.tokens"][2]
    token_types = kv_map["tokenizer.ggml.token_type"][2]
    assert len(tokens) == args.vocab_size
    assert len(token_types) == args.vocab_size
    assert token_types[:3] == [3, 3, 3]
    assert all(t == 1 for t in token_types[3:])
    assert kv_map["tokenizer.ggml.bos_token_id"] == ("tokenizer.ggml.bos_token_id", VT.UINT32, 0)
    assert kv_map["tokenizer.ggml.eos_token_id"] == ("tokenizer.ggml.eos_token_id", VT.UINT32, 1)
    assert kv_map["tokenizer.ggml.padding_token_id"] == ("tokenizer.ggml.padding_token_id", VT.UINT32, 2)
    assert kv_map["tokenizer.ggml.add_bos_token"] == ("tokenizer.ggml.add_bos_token", VT.BOOL, False)
    assert kv_map["tokenizer.ggml.add_eos_token"] == ("tokenizer.ggml.add_eos_token", VT.BOOL, False)
    assert "tokenizer.chat_template" in kv_map


def test_candidate_source_layer_omitted_when_negative(mini_checkpoint):
    args = dataclasses.replace(config(mini_checkpoint), candidate_source_layer=-1)
    kv_map = {kv[0]: kv for kv in rules.metadata_kvs(mini_checkpoint, args)}
    assert "deepseek41.attention.candidate_source_layer_id" not in kv_map


def test_mini_args_has_non_negative_candidate_source_layer():
    assert mini_args(DEFAULT_SHAPE).candidate_source_layer == 2
    assert mini_args(MiniShape(layers=4)).candidate_source_layer == 2


def test_metadata_kvs_rejects_unknown_score_func(mini_checkpoint):
    args = dataclasses.replace(config(mini_checkpoint), score_func="bogus")
    with pytest.raises(ValueError, match="score_func"):
        rules.metadata_kvs(mini_checkpoint, args)


def test_tensor_specs_rejects_f32_to_bf16_narrowing(mini_checkpoint):
    args = config(mini_checkpoint)
    ckpt = Checkpoint(mini_checkpoint, metadata=rules.CHECKPOINT_METADATA)
    orig = ckpt.tensors["embed.weight"]
    ckpt.tensors["embed.weight"] = TensorInfo(orig.file, "F32", orig.shape, orig.offset, orig.nbytes * 2)
    with pytest.raises(ValueError, match="F32.*BF16"):
        rules.tensor_specs(ckpt, args)
