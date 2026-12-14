# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash portable MXFP4 GGUF v3 tensor rules and shard-0 metadata KVs.

Follows docs/formats.md § Portable MXFP4 GGUF.
"""

import dataclasses
import json
import math
import re
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert.sources import Checkpoint
from ttiom.ref.weights import ModelArgs

QT = GGMLQuantizationType
VT = GGUFValueType

ARCH = "deepseek41"
MODEL_NAME = "DeepSeek-V4.1-Flash-1017"
CHECKPOINT_METADATA = (
    Checkpoint.INDEX,
    "config.json",
    "inference/config.json",
    "tokenizer.json",
)

# 34 dense tensor mappings from docs/formats.md § Dense, embedding, and head tensors.
# checkpoint pattern -> (gguf pattern, target ggml_type)
_DENSE_RULES: dict[str, tuple[str, GGMLQuantizationType]] = {
    "embed.weight": ("token_embd.weight", QT.BF16),
    "head.weight": ("output.weight", QT.BF16),
    "norm.weight": ("output_norm.weight", QT.F32),
    "layers.L.attn_norm.weight": ("blk.L.attn_norm.weight", QT.F32),
    "layers.L.attn.q_norm.weight": ("blk.L.attn_q_a_norm.weight", QT.F32),
    "layers.L.attn.kv_norm.weight": ("blk.L.attn_kv_a_norm.weight", QT.F32),
    "layers.L.attn.attn_sink": ("blk.L.attn_sinks.weight", QT.F32),
    "layers.L.attn.wq_a.weight": ("blk.L.attn_q_a.weight", QT.BF16),
    "layers.L.attn.wq_b.weight": ("blk.L.attn_q_b.weight", QT.BF16),
    "layers.L.attn.wkv.weight": ("blk.L.attn_kv.weight", QT.BF16),
    "layers.L.attn.wo_a.weight": ("blk.L.attn_output_a.weight", QT.BF16),
    "layers.L.attn.wo_b.weight": ("blk.L.attn_output_b.weight", QT.BF16),
    "layers.L.ffn_norm.weight": ("blk.L.ffn_norm.weight", QT.F32),
    "layers.L.ffn.gate.weight": ("blk.L.ffn_gate_inp.weight", QT.BF16),
    "layers.L.ffn.gate.bias": ("blk.L.exp_probs_b.bias", QT.F32),
    "layers.L.ffn.shared_experts.w1.weight": ("blk.L.ffn_gate_shexp.weight", QT.BF16),
    "layers.L.ffn.shared_experts.w3.weight": ("blk.L.ffn_up_shexp.weight", QT.BF16),
    "layers.L.ffn.shared_experts.w2.weight": ("blk.L.ffn_down_shexp.weight", QT.BF16),
    "layers.L.hc_attn_base": ("blk.L.hc_attn_base.weight", QT.F32),
    "layers.L.hc_attn_fn": ("blk.L.hc_attn_fn.weight", QT.F32),
    "layers.L.hc_attn_scale": ("blk.L.hc_attn_scale.weight", QT.F32),
    "layers.L.hc_ffn_base": ("blk.L.hc_ffn_base.weight", QT.F32),
    "layers.L.hc_ffn_fn": ("blk.L.hc_ffn_fn.weight", QT.F32),
    "layers.L.hc_ffn_scale": ("blk.L.hc_ffn_scale.weight", QT.F32),
    "layers.L.attn.compressor.norm.weight": ("blk.L.attn_compressor_norm.weight", QT.F32),
    "layers.L.attn.compressor.wgate.weight": ("blk.L.attn_compressor_gate.weight", QT.BF16),
    "layers.L.attn.compressor.wkv.weight": ("blk.L.attn_compressor_kv.weight", QT.BF16),
    "layers.L.attn.indexer.k_norm.weight": ("blk.L.indexer.k_norm.weight", QT.F32),
    "layers.L.attn.indexer.weights_proj.weight": ("blk.L.indexer.proj.weight", QT.BF16),
    "layers.L.attn.indexer.wk.weight": ("blk.L.indexer.attn_k.weight", QT.BF16),
    "layers.L.attn.indexer.wq_b.weight": ("blk.L.indexer.attn_q_b.weight", QT.BF16),
    "layers.L.engram.wkv.weight": ("blk.L.engram_wkv.weight", QT.BF16),
    "layers.L.engram.q_weight": ("blk.L.engram_q.weight", QT.BF16),
    "layers.L.engram.k_weight": ("blk.L.engram_k.weight", QT.BF16),
}

_EXCLUDED_PREFIXES = ("mtp.", "vision.", "aligner.")
_EXCLUDED_NAMES = frozenset({"image_start", "image_end", "image_newline"})
_EXCLUDED_PATTERNS = frozenset({"layers.L.ffn.gate.bias_vl"})
_ENGRAM_PATTERNS = frozenset({"layers.L.engram.embed.weight", "layers.L.engram.embed.scale"})

_EXPERT_MATS = (
    ("gate", "w1"),
    ("up", "w3"),
    ("down", "w2"),
)

_SCORE_FUNC_ID = {
    "softmax": 1,
    "sigmoid": 2,
    "sqrtsoftplus": 4,
}

_LAYER_RE = re.compile(r"layers\.(\d+)\.(.*)")
_EXPERT_RE = re.compile(r"ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")

# GGUF llama_token_type codes (src/tokenizer/tokenizer.cpp).
_TOKEN_NORMAL = 1
_TOKEN_CONTROL = 3
_TOKEN_USER_DEFINED = 4


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    """One output tensor in the portable MXFP4 GGUF."""

    name: str
    kind: str  # "dense" | "engram_hash" | "mxfp4_exps" | "engram_embed"
    ggml_type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order: ne[0] fastest
    nbytes: int
    sources: tuple[str, ...] = ()
    layer: int | None = None
    matrix: str | None = None  # "w1" | "w3" | "w2" for mxfp4_exps


def _split_name(name: str) -> tuple[str, int | None, int | None, str | None, str | None]:
    m = _LAYER_RE.fullmatch(name)
    if not m:
        return name, None, None, None, None
    layer, rest = int(m.group(1)), m.group(2)
    e = _EXPERT_RE.fullmatch(rest)
    if e:
        return (
            f"layers.L.ffn.experts.E.{e.group(2)}.{e.group(3)}",
            layer,
            int(e.group(1)),
            e.group(2),
            e.group(3),
        )
    return f"layers.L.{rest}", layer, None, None, None


def _is_excluded(name: str, pattern: str) -> bool:
    return name.startswith(_EXCLUDED_PREFIXES) or name in _EXCLUDED_NAMES or pattern in _EXCLUDED_PATTERNS


def _dense_nbytes(ggml_type: GGMLQuantizationType, ne: tuple[int, ...]) -> int:
    item = {QT.F32: 4, QT.BF16: 2}[ggml_type]
    return math.prod(ne) * item


def tensor_specs(checkpoint: Checkpoint, args: ModelArgs) -> list[TensorSpec]:
    """Validate checkpoint tensors and return portable GGUF TensorSpecs in deterministic order:
    dense -> engram_hash -> mxfp4_exps -> engram_embed.
    """
    dense_global: list[TensorSpec] = []
    dense_by_layer: dict[int, list[TensorSpec]] = {layer: [] for layer in range(args.n_layers)}
    seen_scales: set[str] = set()
    used_scales: set[str] = set()
    expert_present: set[tuple[int, int, str, str]] = set()

    for name, info in checkpoint.tensors.items():
        pattern, layer, expert, w, part = _split_name(name)
        if _is_excluded(name, pattern):
            continue
        if layer is not None and layer >= args.n_layers:
            raise ValueError(f"{name}: layer {layer} >= n_layers ({args.n_layers})")
        if expert is not None:
            if expert >= args.n_routed_experts:
                raise ValueError(f"{name}: expert {expert} >= n_routed_experts ({args.n_routed_experts})")
            expert_present.add((layer, expert, w, part))
            continue
        if pattern in _ENGRAM_PATTERNS:
            if layer not in args.engram_layer_ids:
                raise ValueError(f"{name}: layer {layer} not in engram_layer_ids {list(args.engram_layer_ids)}")
            continue
        if pattern.endswith(".scale"):
            seen_scales.add(name)
            continue
        if pattern not in _DENSE_RULES:
            raise ValueError(f"{name}: unrecognized checkpoint tensor (pattern {pattern!r})")

        gguf_pattern, target_type = _DENSE_RULES[pattern]
        gguf_name = gguf_pattern.replace("blk.L.", f"blk.{layer}.") if layer is not None else gguf_pattern
        ne = tuple(reversed(info.shape))

        if info.dtype == "F8_E4M3":
            scale_name = name.removesuffix(".weight") + ".scale"
            if scale_name not in checkpoint.tensors:
                raise ValueError(f"{name}: FP8 weight missing companion scale {scale_name}")
            scale_info = checkpoint.tensors[scale_name]
            if scale_info.dtype != "F8_E8M0":
                raise ValueError(f"{scale_name}: expected F8_E8M0 scale, got {scale_info.dtype}")
            if target_type != QT.BF16:
                raise ValueError(f"{name}: FP8 weight must fold to BF16, not {target_type.name}")
            used_scales.add(scale_name)
            sources = (name, scale_name)
        elif info.dtype in ("BF16", "F32"):
            if info.dtype == "F32" and target_type == QT.BF16:
                raise ValueError(f"{name}: cannot narrow F32 dense weight to BF16")
            sources = (name,)
        else:
            raise ValueError(f"{name}: unsupported dense dtype {info.dtype}")

        spec = TensorSpec(
            name=gguf_name,
            kind="dense",
            ggml_type=target_type,
            ne=ne,
            nbytes=_dense_nbytes(target_type, ne),
            sources=sources,
            layer=layer,
        )
        if layer is None:
            dense_global.append(spec)
        else:
            dense_by_layer[layer].append(spec)

    if orphan_scales := sorted(seen_scales - used_scales):
        raise ValueError(f"{orphan_scales[0]}: orphan scale tensor with no matching FP8 weight")

    # Order global dense: token_embd, output_norm, output; then per-layer sorted by GGUF name.
    global_order = {"token_embd.weight": 0, "output_norm.weight": 1, "output.weight": 2}
    dense_global.sort(key=lambda s: (global_order.get(s.name, 99), s.name))
    dense_specs = list(dense_global)
    for layer in range(args.n_layers):
        dense_specs.extend(sorted(dense_by_layer[layer], key=lambda s: s.name))

    # Engram hash tables (if Engram is configured).
    hash_specs: list[TensorSpec] = []
    if args.engram_layer_ids:
        n_eng = len(args.engram_layer_ids)
        n_cols = args.engram_n_heads * (args.engram_max_ngram_size - 1)
        hash_specs = [
            TensorSpec("engram_token_map.weight", "engram_hash", QT.I32, (args.vocab_size,), 4 * args.vocab_size),
            TensorSpec("engram_primes.weight", "engram_hash", QT.I64, (n_cols, n_eng), 8 * n_cols * n_eng),
            TensorSpec("engram_offsets.weight", "engram_hash", QT.I64, (n_cols, n_eng), 8 * n_cols * n_eng),
            TensorSpec(
                "engram_multipliers.weight",
                "engram_hash",
                QT.I64,
                (args.engram_max_ngram_size, n_eng),
                8 * args.engram_max_ngram_size * n_eng,
            ),
        ]

    # Stacked routed experts: blk.L.ffn_{gate,up,down}_exps.weight, GGML_TYPE_MXFP4.
    expert_specs: list[TensorSpec] = []
    for layer in range(args.n_layers):
        for mat, w in _EXPERT_MATS:
            k = args.moe_inter_dim if mat == "down" else args.dim
            n = args.dim if mat == "down" else args.moe_inter_dim
            if k % 32 != 0:
                raise ValueError(f"blk.{layer}.ffn_{mat}_exps.weight: K={k} is not a multiple of 32")
            for e in range(args.n_routed_experts):
                w_name = f"layers.{layer}.ffn.experts.{e}.{w}.weight"
                s_name = f"layers.{layer}.ffn.experts.{e}.{w}.scale"
                if (layer, e, w, "weight") not in expert_present:
                    raise ValueError(f"{w_name}: missing in checkpoint")
                if (layer, e, w, "scale") not in expert_present:
                    raise ValueError(f"{s_name}: missing in checkpoint")
                w_info = checkpoint.tensors[w_name]
                s_info = checkpoint.tensors[s_name]
                if w_info.dtype != "I8" or w_info.shape != (n, k // 2):
                    raise ValueError(f"{w_name}: expected I8 {(n, k // 2)}, got {w_info.dtype} {w_info.shape}")
                if s_info.dtype != "F8_E8M0" or s_info.shape != (n, k // 32):
                    raise ValueError(f"{s_name}: expected F8_E8M0 {(n, k // 32)}, got {s_info.dtype} {s_info.shape}")
            slice_bytes = (k // 32) * 17 * n
            expert_specs.append(
                TensorSpec(
                    name=f"blk.{layer}.ffn_{mat}_exps.weight",
                    kind="mxfp4_exps",
                    ggml_type=QT.MXFP4,
                    ne=(k, n, args.n_routed_experts),
                    nbytes=slice_bytes * args.n_routed_experts,
                    layer=layer,
                    matrix=w,
                )
            )

    # Engram unpadded row tables: blk.L.engram_embed.weight, I8 [264, N_rows].
    engram_specs: list[TensorSpec] = []
    row_values = args.engram_head_dim
    row_scales = row_values // 32
    row_bytes = row_values + row_scales
    for layer, n_rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        w_name = f"layers.{layer}.engram.embed.weight"
        s_name = f"layers.{layer}.engram.embed.scale"
        if w_name not in checkpoint.tensors or s_name not in checkpoint.tensors:
            raise ValueError(f"layers.{layer}.engram.embed: missing weight or scale in checkpoint")
        w_info = checkpoint.tensors[w_name]
        s_info = checkpoint.tensors[s_name]
        if w_info.dtype != "F8_E4M3" or w_info.shape != (n_rows, row_values):
            raise ValueError(f"{w_name}: expected F8_E4M3 {(n_rows, row_values)}, got {w_info.dtype} {w_info.shape}")
        if s_info.dtype != "F8_E8M0" or s_info.shape != (n_rows, row_scales):
            raise ValueError(f"{s_name}: expected F8_E8M0 {(n_rows, row_scales)}, got {s_info.dtype} {s_info.shape}")
        engram_specs.append(
            TensorSpec(
                name=f"blk.{layer}.engram_embed.weight",
                kind="engram_embed",
                ggml_type=QT.I8,
                ne=(row_bytes, n_rows),
                nbytes=row_bytes * n_rows,
                sources=(w_name, s_name),
                layer=layer,
            )
        )

    return [*dense_specs, *hash_specs, *expert_specs, *engram_specs]


def _token_string(val: object) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


def _tokenizer_kvs(checkpoint_dir: Path, args: ModelArgs, hf_config: dict) -> list[tuple]:
    tok_json = json.loads((checkpoint_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg_path = checkpoint_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}

    vocab_map: dict[str, int] = tok_json["model"]["vocab"]
    id_to_token: dict[int, str] = {idx: tok for tok, idx in vocab_map.items()}
    added_types: dict[int, int] = {}
    for entry in tok_json.get("added_tokens", []):
        tid = int(entry["id"])
        id_to_token[tid] = entry["content"]
        added_types[tid] = _TOKEN_CONTROL if entry.get("special", False) else _TOKEN_USER_DEFINED

    vocab_size = len(id_to_token)
    if vocab_size != args.vocab_size:
        raise ValueError(f"tokenizer.json has {vocab_size} tokens, but args.vocab_size is {args.vocab_size}")
    tokens: list[str] = []
    token_types: list[int] = []
    for tid in range(vocab_size):
        if tid not in id_to_token:
            raise ValueError(f"tokenizer.json is missing token id {tid}")
        tokens.append(id_to_token[tid])
        token_types.append(added_types.get(tid, _TOKEN_NORMAL))

    raw_merges = tok_json["model"].get("merges", [])
    merges = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in raw_merges]

    token_to_id = {tok: tid for tid, tok in enumerate(tokens)}

    def resolve_id(cfg_key: str, hf_key: str, default: int) -> int:
        tok_str = _token_string(tok_cfg.get(cfg_key))
        if tok_str is not None and tok_str in token_to_id:
            return token_to_id[tok_str]
        if hf_key in hf_config and hf_config[hf_key] is not None:
            return int(hf_config[hf_key])
        return default

    bos_id = resolve_id("bos_token", "bos_token_id", 0)
    eos_id = resolve_id("eos_token", "eos_token_id", 1)
    pad_id = resolve_id("pad_token", "pad_token_id", eos_id)

    kvs: list[tuple] = [
        ("tokenizer.ggml.model", VT.STRING, "gpt2"),
        ("tokenizer.ggml.pre", VT.STRING, "joyai-llm"),
        ("tokenizer.ggml.tokens", VT.ARRAY, tokens, VT.STRING),
        ("tokenizer.ggml.token_type", VT.ARRAY, token_types, VT.INT32),
        ("tokenizer.ggml.merges", VT.ARRAY, merges, VT.STRING),
        ("tokenizer.ggml.bos_token_id", VT.UINT32, bos_id),
        ("tokenizer.ggml.eos_token_id", VT.UINT32, eos_id),
        ("tokenizer.ggml.padding_token_id", VT.UINT32, pad_id),
        ("tokenizer.ggml.add_bos_token", VT.BOOL, bool(tok_cfg.get("add_bos_token", False))),
        ("tokenizer.ggml.add_eos_token", VT.BOOL, bool(tok_cfg.get("add_eos_token", False))),
    ]
    chat_template = tok_cfg.get("chat_template")
    if isinstance(chat_template, str) and chat_template:
        kvs.append(("tokenizer.chat_template", VT.STRING, chat_template))
    return kvs


def metadata_kvs(checkpoint_dir: Path | str, args: ModelArgs) -> list[tuple]:
    """All shard-0 metadata KVs per docs/formats.md § Metadata keys (excluding general.alignment and split.*)."""
    root = Path(checkpoint_dir)
    hf_cfg_path = root / "config.json"
    hf_config = json.loads(hf_cfg_path.read_text(encoding="utf-8")) if hf_cfg_path.is_file() else {}

    context_length = int(hf_config.get("max_position_embeddings", args.max_seq_len))
    if args.score_func not in _SCORE_FUNC_ID:
        raise ValueError(f"unsupported score_func {args.score_func!r}; expected one of {sorted(_SCORE_FUNC_ID)}")
    gating_func = _SCORE_FUNC_ID[args.score_func]
    swiglu_array = [float(args.swiglu_limit)] * args.n_layers
    p = f"{ARCH}."

    kvs: list[tuple] = [
        # General
        ("general.architecture", VT.STRING, ARCH),
        ("general.type", VT.STRING, "model"),
        ("general.name", VT.STRING, MODEL_NAME),
        # ModelArgs + llama.cpp compatibility keys
        (p + "vocab_size", VT.UINT32, int(args.vocab_size)),
        (p + "context_length", VT.UINT32, context_length),
        (p + "embedding_length", VT.UINT32, int(args.dim)),
        (p + "block_count", VT.UINT32, int(args.n_layers)),
        (p + "attention.head_count", VT.UINT32, int(args.n_heads)),
        (p + "attention.head_count_kv", VT.UINT32, 1),
        (p + "attention.key_length", VT.UINT32, int(args.head_dim)),
        (p + "attention.value_length", VT.UINT32, int(args.head_dim)),
        (p + "attention.q_lora_rank", VT.UINT32, int(args.q_lora_rank)),
        (p + "attention.output_group_count", VT.UINT32, int(args.o_groups)),
        (p + "attention.output_lora_rank", VT.UINT32, int(args.o_lora_rank)),
        (p + "attention.sliding_window", VT.UINT32, int(args.window_size)),
        (p + "attention.compress_ratios", VT.ARRAY, [int(x) for x in args.compress_ratios], VT.INT32),
        (p + "attention.layer_norm_rms_epsilon", VT.FLOAT32, float(args.norm_eps)),
        (p + "attention.compress_rope_freq_base", VT.FLOAT32, float(args.compress_rope_theta)),
        (p + "attention.indexer.head_count", VT.UINT32, int(args.index_n_heads)),
        (p + "attention.indexer.key_length", VT.UINT32, int(args.index_head_dim)),
        (p + "attention.indexer.top_k", VT.UINT32, int(args.index_topk)),
        (p + "attention.candidate_block_size", VT.UINT32, int(args.candidate_block_size)),
        (p + "attention.candidate_topk_blocks", VT.UINT32, int(args.candidate_topk_blocks)),
        (p + "kv_source_layer_ids", VT.ARRAY, [int(x) for x in args.kv_source_layers], VT.INT32),
        (p + "index_source_layer_ids", VT.ARRAY, [int(x) for x in args.index_source_layers], VT.INT32),
        (p + "rope.dimension_count", VT.UINT32, int(args.rope_head_dim)),
        (p + "rope.freq_base", VT.FLOAT32, float(args.rope_theta)),
        (p + "rope.scaling.type", VT.STRING, "yarn"),
        (p + "rope.scaling.factor", VT.FLOAT32, float(args.rope_factor)),
        (p + "rope.scaling.original_context_length", VT.UINT32, int(args.original_seq_len)),
        (p + "rope.scaling.yarn_beta_fast", VT.FLOAT32, float(args.beta_fast)),
        (p + "rope.scaling.yarn_beta_slow", VT.FLOAT32, float(args.beta_slow)),
        (p + "expert_count", VT.UINT32, int(args.n_routed_experts)),
        (p + "expert_used_count", VT.UINT32, int(args.n_activated_experts)),
        (p + "expert_shared_count", VT.UINT32, int(args.n_shared_experts)),
        (p + "expert_feed_forward_length", VT.UINT32, int(args.moe_inter_dim)),
        (p + "expert_weights_scale", VT.FLOAT32, float(args.route_scale)),
        (p + "expert_weights_norm", VT.BOOL, bool(args.norm_topk_prob)),
        (p + "expert_gating_func", VT.UINT32, gating_func),
        (p + "expert_scoring_func", VT.STRING, str(args.score_func)),
        (p + "swiglu_clamp_shexp", VT.ARRAY, swiglu_array, VT.FLOAT32),
        (p + "swiglu_clamp_exp", VT.ARRAY, swiglu_array, VT.FLOAT32),
        (p + "hyper_connection.count", VT.UINT32, int(args.hc_mult)),
        (p + "hyper_connection.sinkhorn_iterations", VT.UINT32, int(args.hc_sinkhorn_iters)),
        (p + "hyper_connection.epsilon", VT.FLOAT32, float(args.hc_eps)),
        (p + "hash_layer_count", VT.UINT32, 0),
        (p + "dspark_target_layer_ids", VT.ARRAY, [int(x) for x in args.dspark_target_layer_ids], VT.INT32),
    ]
    if args.candidate_source_layer >= 0:
        kvs.append((p + "attention.candidate_source_layer_id", VT.UINT32, int(args.candidate_source_layer)))

    # Engram metadata keys
    kvs.extend(
        [
            (p + "engram.present", VT.BOOL, bool(args.engram_layer_ids)),
            (p + "engram.layer_ids", VT.ARRAY, [int(x) for x in args.engram_layer_ids], VT.INT32),
            (p + "engram.num_embeddings", VT.ARRAY, [int(x) for x in args.engram_num_embeddings], VT.INT32),
            (p + "engram_head_dim", VT.UINT32, int(args.engram_head_dim)),
            (p + "engram_n_heads", VT.UINT32, int(args.engram_n_heads)),
            (p + "engram_max_ngram_size", VT.UINT32, int(args.engram_max_ngram_size)),
            (p + "engram_vocab_size", VT.UINT32, int(args.engram_vocab_size)),
            (p + "engram_compressed_vocab_size", VT.UINT32, int(args.engram_compressed_vocab_size)),
            (p + "engram_pad_token_id", VT.UINT32, int(args.engram_pad_id)),
        ]
    )

    kvs.extend(_tokenizer_kvs(root, args, hf_config))
    return kvs
