# SPDX-License-Identifier: Apache-2.0
"""A mini Qwen4 checkpoint for the converter's tests: the real names and layouts (Qwen4MoeForConditionalGeneration's
safetensors, with mtp.* and model.visual.* stubs, the Routed Experts and the Engram layer's tables), small tile-legal
dims, 4 layers (3 GDN, 1 QSA), the tokenizer files of ttiom.qwen4.testing."""

import contextlib
import dataclasses
import importlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from ttiom.qwen4 import testing as tok_testing

PREFIX = "model.language_model."


@dataclasses.dataclass(frozen=True)
class MiniShape:
    layers: int = 4  # every 4th is QSA
    experts: int = 4
    hidden: int = 64
    intermediate: int = 64
    heads: int = 2
    kv_heads: int = 1
    head_dim: int = 64
    index_heads: int = 4
    index_head_dim: int = 32
    hc_count: int = 4
    hc_lowrank: int = 32
    key_heads: int = 2
    value_heads: int = 4
    linear_head_dim: int = 32
    engram_layer: int = 1
    engram_shards: int = 2
    engram_rows: int = 64
    engram_dim: int = 128  # Qwen's RowFormat: 128 values a row
    engram_prime: int = 7  # every head's; 16 heads of 7 rows < 2 · 64 rows: padding rows follow the buckets

    def __post_init__(self):
        for name in ("hidden", "intermediate"):
            if getattr(self, name) % 64:
                raise ValueError(f"MiniShape: {name} {getattr(self, name)} is no multiple of 64")
        if self.layers % 4:
            raise ValueError(f"MiniShape: {self.layers} layers, a multiple of 4 (every 4th QSA)")


DEFAULT_SHAPE = MiniShape()
# The tokenizer's added tokens: the BOS and EOS texts qwen4_tokenizer.metadata reads.
_N = len(tok_testing.BASE)
ADDED = {_N: ("<|endoftext|>", True), _N + 1: ("<|im_end|>", True), _N + 2: ("<|fim_prefix|>", False)}


def text_config(s: MiniShape, vocab: int) -> dict:
    return {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": s.layers,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(s.layers)],
        "full_attention_interval": 4,
        "hidden_size": s.hidden,
        "hidden_act": "silu",
        "moe_intermediate_size": s.intermediate,
        "shared_expert_intermediate_size": s.intermediate,
        "num_experts": s.experts,
        "num_experts_per_tok": 2,
        "num_attention_heads": s.heads,
        "num_key_value_heads": s.kv_heads,
        "head_dim": s.head_dim,
        "partial_rotary_factor": 0.25,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
        "indexer_n_heads": s.index_heads,
        "indexer_kv_heads": 1,
        "indexer_head_dim": s.index_head_dim,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "output_gate_type": "sigmoid",
        "hc_count": s.hc_count,
        "hc_lowrank": s.hc_lowrank,
        "linear_num_key_heads": s.key_heads,
        "linear_num_value_heads": s.value_heads,
        "linear_key_head_dim": s.linear_head_dim,
        "linear_value_head_dim": s.linear_head_dim,
        "linear_conv_kernel_dim": 4,
        "ple_layer_ids": [s.engram_layer + 1],
        "ple_embed_dim": s.hidden,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,  # the mini Engram's 16 heads = (ngram_size - 1) · 8
        "split_ngram_parts": s.engram_shards,
        "ngram_vocab_size_base": 10_000_000,
        "make_ngram_vocab_size_divisible_by": 512,
        "eos_token_id": _N,  # <|endoftext|>
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
    }


def tensors(s: MiniShape, vocab: int, seed: int = 0) -> dict[str, torch.Tensor]:
    """Every checkpoint tensor, bf16 but the Engram layer's I64 constants."""
    g = torch.Generator().manual_seed(seed)
    out: dict[str, torch.Tensor] = {}

    def w(name: str, *shape: int, scale: float = 0.05) -> None:
        out[name] = (torch.randn(*shape, generator=g) * scale).bfloat16()

    h, wide = s.hidden, s.hc_count * s.hidden
    w(f"{PREFIX}embed_tokens.weight", vocab, h)
    w("lm_head.weight", vocab, h)
    for p in (f"{PREFIX}hyper_connection_mixer.", "mtp.hyper_connection_mixer."):
        w(p + "hc_norm.weight", wide)
        w(p + "input_mix_weight_down.weight", s.hc_lowrank, wide)
        w(p + "input_mix_weight_up.weight", wide, s.hc_lowrank)
    key_dim, value_dim = s.key_heads * s.linear_head_dim, s.value_heads * s.linear_head_dim
    for layer in range(s.layers):
        p = f"{PREFIX}layers.{layer}."
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            w(f"{p}{hc}.hc_norm.weight", wide)
            w(f"{p}{hc}.input_mix_weight_down.weight", s.hc_lowrank, wide)
            w(f"{p}{hc}.input_mix_weight_up.weight", wide, s.hc_lowrank)
            w(f"{p}{hc}.block_inject_weight.weight", s.hc_count, wide)
        if layer % 4 == 3:
            a = f"{p}self_attn."
            w(a + "q_proj.weight", 2 * s.heads * s.head_dim, h)
            w(a + "k_proj.weight", s.kv_heads * s.head_dim, h)
            w(a + "v_proj.weight", s.kv_heads * s.head_dim, h)
            w(a + "o_proj.weight", h, s.heads * s.head_dim)
            w(a + "q_norm.weight", s.head_dim)
            w(a + "k_norm.weight", s.head_dim)
            w(a + "indexer.index_qk_proj.weight", (s.index_heads + 1) * s.index_head_dim, h)
            w(a + "indexer.q_layernorm.weight", s.index_head_dim)
            w(a + "indexer.k_layernorm.weight", s.index_head_dim)
        else:
            a = f"{p}linear_attn."
            w(a + "in_proj_qkv.weight", 2 * key_dim + value_dim, h)
            w(a + "in_proj_z.weight", value_dim, h)
            w(a + "in_proj_a.weight", s.value_heads, h)
            w(a + "in_proj_b.weight", s.value_heads, h)
            w(a + "out_proj.weight", h, value_dim)
            w(a + "A_log", s.value_heads, scale=1.0)
            w(a + "dt_bias", s.value_heads, scale=1.0)
            w(a + "conv1d.weight", 2 * key_dim + value_dim, 1, 4)
            w(a + "norm.weight", s.linear_head_dim)
        m = f"{p}mlp."
        w(m + "gate.weight", s.experts, h)
        w(m + "experts.gate_up_proj", s.experts, 2 * s.intermediate, h)
        w(m + "experts.down_proj", s.experts, h, s.intermediate)
        w(m + "shared_expert.gate_proj.weight", s.intermediate, h)
        w(m + "shared_expert.up_proj.weight", s.intermediate, h)
        w(m + "shared_expert.down_proj.weight", h, s.intermediate)
        w(m + "shared_expert_gate.weight", 1, h)
        if layer == s.engram_layer:
            e = f"{p}ple."
            w(e + "key_proj.weight", wide, h)
            w(e + "value_proj.weight", h, h)
            w(e + "conv1d.weight", wide, 1, 4)
            for n in ("conv", "key", "query"):
                w(f"{e}norm_{n}.weight", wide)
            for i in range(s.engram_shards):
                w(f"{e}ple_embedding.ngram_embedding.shard_{i}.weight", s.engram_rows, s.engram_dim)
            out[f"{e}ple_embedding.ngram_embedding.shard_0.weight"][:3] = engram_edge_rows(s.engram_dim)
            out[e + "ple_embedding.layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
            out[e + "ple_embedding.ngram_heads_offsets"] = torch.arange(16, dtype=torch.int64) * s.engram_prime
            out[e + "ple_embedding.ngram_heads_vocab_sizes"] = torch.full((16,), s.engram_prime, dtype=torch.int64)
    # stubs of the excluded parts
    w("mtp.fc_hidden.weight", h, h)
    w("mtp.layers.0.mlp.experts.down_proj", s.experts, h, s.intermediate)
    w("model.visual.blocks.0.attn.qkv.weight", 3 * h, h)
    out["model.visual.blocks.0.attn.qkv.bias"] = torch.zeros(3 * h).bfloat16()
    return out


def engram_edge_rows(values: int) -> torch.Tensor:
    """The first rows of the mini Engram table, bf16 [3, values]: a zero row; a row of tiny values, whose Q8_0 scale
    is an fp16 subnormal; and a row of exact ties, every block ±127 · d and ±(k + 0.5) · d with d = 2^-8."""
    g = torch.Generator().manual_seed(1)
    tiny = torch.randn(values, generator=g) * 1e-4
    k = torch.arange(30, dtype=torch.float32) % 127 + 0.5
    block = torch.cat([torch.tensor([127.0, -127.0]), k * torch.where(torch.arange(30) % 2 == 0, 1.0, -1.0)])
    ties = block.repeat(values // 32) / 256
    return torch.stack([torch.zeros(values), tiny, ties]).bfloat16()


def _routed_experts_of_layer_1_on(name: str) -> bool:
    """A Routed Experts tensor of a decoder layer >= 1 (expert_shard's third shard)."""
    parts = name.removeprefix(PREFIX).split(".")
    return (
        name.startswith(PREFIX + "layers.")
        and int(parts[1]) >= 1
        and parts[2:] in (["mlp", "experts", "gate_up_proj"], ["mlp", "experts", "down_proj"])
    )


def write_mini_checkpoint(
    dir: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0, expert_shard: bool = False
) -> tuple[dict, int]:
    """The mini checkpoint in `dir`, in 2 shards (the layers in the second); returns the tokenizer's sha256 pins and
    vocabulary size (pinned() takes them). expert_shard: 3 shards as Qwen's real layout has them: the non-layer
    tensors, a mixed shard (every layer tensor but the Routed Experts of layers >= 1; layer 0's and MTP's stay), and
    an expert-only shard the Device Pack never reads (those Routed Experts alone)."""
    root = Path(dir)
    pins, vocab = tok_testing.write_checkpoint(root, added=ADDED)
    t = tensors(shape, vocab, seed)
    if expert_shard:
        shards = tuple(f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))

        def shard_of(k: str) -> int:
            return 0 if ".layers." not in k else 2 if _routed_experts_of_layer_1_on(k) else 1

        split = [{k: v for k, v in t.items() if shard_of(k) == i} for i in range(3)]
    else:
        shards = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
        split = [{k: v for k, v in t.items() if (".layers." in k) == (i == 1)} for i in range(2)]
    weight_map = {}
    for name, part in zip(shards, split, strict=True):
        save_file(part, root / name)
        weight_map |= dict.fromkeys(part, name)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(sorted(weight_map.items()))}))
    config = {"model_type": "qwen4_moe", "text_config": text_config(shape, vocab), "tie_word_embeddings": False}
    (root / "config.json").write_text(json.dumps(config, indent=2))
    (root / "pins.json").write_text(json.dumps({"pins": pins, "vocab": vocab}))
    return pins, vocab


@contextlib.contextmanager
def pinned(checkpoint_dir: Path | str):
    """ttiom.qwen4.tokenizer's PINS and VOCAB_SIZE set to the mini checkpoint's (its pins.json) while inside."""
    module = importlib.import_module("ttiom.qwen4.tokenizer")
    saved = module.PINS, module.VOCAB_SIZE
    p = json.loads((Path(checkpoint_dir) / "pins.json").read_text())
    module.PINS, module.VOCAB_SIZE = p["pins"], p["vocab"]
    try:
        yield
    finally:
        module.PINS, module.VOCAB_SIZE = saved


MINI_PROFILE_TOKENS = 1000
MINI_PROFILE_SOURCE = "ttiom.qwen4.convert.testing"


def write_mini_profile(path: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0) -> Path:
    """A Usage Profile of the mini layers × experts at `path` (its directory made): per layer, k · tokens picks drawn
    uniformly over the experts (k = the mini num_experts_per_tok). Returns `path`."""
    import numpy as np

    from ttiom.qwen4.convert.rules import MODEL_NAME
    from ttiom.ref import usage_profile

    k = text_config(shape, 1)["num_experts_per_tok"]
    rng = np.random.default_rng(seed)
    counts = np.stack(
        [rng.multinomial(k * MINI_PROFILE_TOKENS, [1 / shape.experts] * shape.experts) for _ in range(shape.layers)]
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    usage_profile.write(
        path, usage_profile.UsageProfile(counts, k, MINI_PROFILE_TOKENS, MINI_PROFILE_SOURCE, MODEL_NAME)
    )
    return Path(path)


def write_expert_stats(dir: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0) -> Path:
    """Synthetic expert statistics for the mini checkpoint in the format of QWEN-EXPERT-PACKS plan.md § Expert
    statistics format: every layer file, each H = XᵀX/n of seeded normal X with n = 4·K rows (SPD), rows 256 each,
    and manifest.json with hidden and intermediate; byte-deterministic. Returns `dir`."""
    from ttiom.qwen4.convert import stats

    root = Path(dir)
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    def hessian(k: int) -> torch.Tensor:
        x = torch.randn(4 * k, k, generator=g)
        return (x.T @ x / (4 * k)).contiguous()

    for layer in range(shape.layers):
        t = {"rows": torch.full((shape.experts,), 256, dtype=torch.int64)}
        for e in range(shape.experts):
            t[f"experts.{e}.gate_up"] = hessian(shape.hidden)
            t[f"experts.{e}.down"] = hessian(shape.intermediate)
        save_file(t, root / stats.layer_file(layer))
    manifest = {
        "method": "m2",
        "statistic": "hessian",
        "layers": shape.layers,
        "experts": shape.experts,
        "hidden": shape.hidden,
        "intermediate": shape.intermediate,
        "calibration": "synthetic",
        "tokens": 0,
        "teacher": "synthetic",
    }
    (root / stats.MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    return root
