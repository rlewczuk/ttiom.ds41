# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 mini checkpoint and profile fixtures for host tests."""

import dataclasses
import functools
import json
import math
import re
from pathlib import Path

import numpy as np
import tokenizers
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, decoders, models, pre_tokenizers

from ttiom.deepseek.convert.rules import MODEL_NAME
from ttiom.ref.engram import EngramLayout, build_compressed_token_map
from ttiom.ref.testing import write_checkpoint
from ttiom.ref.tokenizer import Tokenizer
from ttiom.ref.weights import ModelArgs

ENGRAM_N_HEADS = 8
ENGRAM_MAX_NGRAM_SIZE = 4
ENGRAM_HEAD_DIM = 256
ENGRAM_PAD_ID = 2
IQ_BLOCK = 256


@dataclasses.dataclass(frozen=True)
class MiniShape:
    layers: int = 4
    experts: int = 8
    hidden: int = 512
    intermediate: int = 256
    engram_layers: tuple[int, ...] = (0, 1)
    engram_vocab_size: int = 64
    hc_mult: int = 4

    def __post_init__(self):
        if self.layers < 4:
            raise ValueError(f"MiniShape: {self.layers} layers, at least 4 needed for every layer role")
        if self.experts < 1:
            raise ValueError(f"MiniShape: {self.experts} experts")
        if self.hc_mult < 1:
            raise ValueError(f"MiniShape: hc_mult {self.hc_mult}")
        for name in ("hidden", "intermediate"):
            value = getattr(self, name)
            if value <= 0 or value % IQ_BLOCK:
                raise ValueError(f"MiniShape: {name} {value} is not a positive multiple of {IQ_BLOCK}")
        layers = self.engram_layers
        if len(layers) != 2 or len(set(layers)) != 2 or not all(0 <= x < self.layers for x in layers):
            raise ValueError(f"MiniShape: Engram layers {layers} must be 2 distinct layers below {self.layers}")

    @property
    def engram_rows(self) -> tuple[int, ...]:
        """Per Engram layer, the sum of its 24 primes: every hashed row id is a row."""
        args = ModelArgs(
            engram_layer_ids=self.engram_layers,
            engram_max_ngram_size=ENGRAM_MAX_NGRAM_SIZE,
            engram_n_heads=ENGRAM_N_HEADS,
            engram_vocab_size=self.engram_vocab_size,
        )
        layout = EngramLayout.from_args(args)
        return tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)


DEFAULT_SHAPE = MiniShape()

SPECIAL_TOKENS = ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>")
_MERGES = [
    ("t", "h"),
    ("th", "e"),
    ("T", "h"),
    ("Th", "e"),
    ("T", "H"),
    ("TH", "E"),
    ("Ġ", "the"),
    ("Ã", "©"),
    ("th", "Ã©"),
    ("Ġ", "Ġ"),
    ("ĠĠ", "ĠĠ"),
    ("Ċ", "Ċ"),
]


def _bytes_to_unicode() -> list[str]:
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars, extra = {}, 0
    for b in range(256):
        if b in printable:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + extra)
            extra += 1
    return [chars[b] for b in range(256)]


def _tokenizer() -> tokenizers.Tokenizer:
    tokens = [*SPECIAL_TOKENS, *_bytes_to_unicode(), *(a + b for a, b in _MERGES)]
    vocab = {token: i for i, token in enumerate(tokens)}
    tok = tokenizers.Tokenizer(models.BPE(vocab, list(_MERGES)))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])
    return tok


@functools.cache
def _compressed_vocab() -> tuple[int, int]:
    tok = Tokenizer(_tokenizer())
    return len(tok), build_compressed_token_map(tok)[1]


def mini_args(shape: MiniShape = DEFAULT_SHAPE) -> ModelArgs:
    """The mini checkpoint's ModelArgs."""
    vocab, compressed = _compressed_vocab()
    return ModelArgs(
        vocab_size=vocab,
        dim=shape.hidden,
        moe_inter_dim=shape.intermediate,
        n_layers=shape.layers,
        n_mtp_layers=1,
        n_heads=8,
        n_routed_experts=shape.experts,
        n_activated_experts=2,
        q_lora_rank=128,
        head_dim=64,
        o_groups=2,
        o_lora_rank=64,
        compress_ratios=(0, 2, 1, 1) + (0,) * (shape.layers - 4) + (0,),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2, 3),
        candidate_source_layer=2,
        index_n_heads=4,
        index_head_dim=32,
        hc_mult=shape.hc_mult,
        engram_layer_ids=shape.engram_layers,
        engram_num_embeddings=shape.engram_rows,
        engram_max_ngram_size=ENGRAM_MAX_NGRAM_SIZE,
        engram_vocab_size=shape.engram_vocab_size,
        engram_n_heads=ENGRAM_N_HEADS,
        engram_head_dim=ENGRAM_HEAD_DIM,
        engram_pad_id=ENGRAM_PAD_ID,
        engram_compressed_vocab_size=compressed,
    )


def tiny_args() -> ModelArgs:
    """Smallest valid DeepSeek-V4.1 ModelArgs (~1.5 MiB GGUF, exact 264-B Engram rows) for fast host tests."""
    vocab, compressed = _compressed_vocab()
    eng_args = ModelArgs(
        engram_layer_ids=(0, 1),
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_vocab_size=16,
    )
    layout = EngramLayout.from_args(eng_args)
    engram_rows = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)
    return ModelArgs(
        vocab_size=vocab,
        dim=64,
        moe_inter_dim=64,
        n_layers=4,
        n_mtp_layers=1,
        n_heads=4,
        n_routed_experts=2,
        n_activated_experts=2,
        q_lora_rank=32,
        head_dim=32,
        o_groups=2,
        o_lora_rank=32,
        compress_ratios=(0, 2, 1, 1, 0),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2, 3),
        candidate_source_layer=2,
        index_n_heads=2,
        index_head_dim=32,
        hc_mult=1,
        engram_layer_ids=(0, 1),
        engram_num_embeddings=engram_rows,
        engram_max_ngram_size=2,
        engram_vocab_size=16,
        engram_n_heads=2,
        engram_head_dim=ENGRAM_HEAD_DIM,
        engram_pad_id=ENGRAM_PAD_ID,
        engram_compressed_vocab_size=compressed,
    )


def write_tiny_checkpoint(dir: Path | str, seed: int = 0) -> Path:
    """Write a ~1.5 MiB deterministic safetensors checkpoint for fast, low-write converter tests."""
    return write_mini_checkpoint(dir, seed=seed, args=tiny_args())


def _excluded(args: ModelArgs, seed: int) -> dict[str, torch.Tensor]:
    """Checkpoint tensors excluded by docs/formats.md."""
    rng = np.random.default_rng(seed)
    d, inter, q = args.dim, args.moe_inter_dim, args.q_lora_rank

    def codes(*shape):
        x = rng.integers(0, 256, shape, dtype=np.uint8)
        while (nan := (x & 0x7F) == 0x7F).any():
            x[nan] = rng.integers(0, 256, int(nan.sum()), dtype=np.uint8)
        return torch.from_numpy(x)

    def scales(*shape):
        return torch.from_numpy(rng.integers(120, 131, shape, dtype=np.uint8)).view(torch.float8_e8m0fnu)

    def bf16(*shape):
        return torch.from_numpy(rng.standard_normal(shape, np.float32)).bfloat16()

    return {
        "mtp.0.attn.wq_a.weight": codes(q, d).view(torch.float8_e4m3fn),
        "mtp.0.attn.wq_a.scale": scales(-(-q // 32), -(-d // 32)),
        "mtp.0.ffn.experts.0.w1.weight": torch.from_numpy(rng.integers(-128, 128, (inter, d // 2), dtype=np.int8)),
        "mtp.0.ffn.experts.0.w1.scale": scales(inter, d // 32),
        "mtp.0.attn_norm.weight": bf16(d),
        "vision.patch_embed.proj.weight": bf16(64, 3 * 14 * 14),
        "aligner.w1.weight": bf16(d, 64),
        "aligner.w1.bias": bf16(d),
        **{f"image_{name}": bf16(d) for name in ("start", "end", "newline")},
    }


def _hf_config(args: ModelArgs) -> dict:
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "vocab_size": args.vocab_size,
        "hidden_size": args.dim,
        "moe_intermediate_size": args.moe_inter_dim,
        "num_hidden_layers": args.n_layers,
        "num_nextn_predict_layers": args.n_mtp_layers,
        "num_attention_heads": args.n_heads,
        "n_routed_experts": args.n_routed_experts,
        "num_experts_per_tok": args.n_activated_experts,
        "max_position_embeddings": args.max_seq_len,
        "torch_dtype": "bfloat16",
    }


def _tokenizer_config() -> dict:
    return {
        "bos_token": SPECIAL_TOKENS[0],
        "eos_token": SPECIAL_TOKENS[1],
        "pad_token": SPECIAL_TOKENS[2],
        "add_bos_token": False,
        "add_eos_token": False,
        "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }


def write_mini_checkpoint(
    dir: Path | str,
    shape: MiniShape = DEFAULT_SHAPE,
    seed: int = 0,
    args: ModelArgs | None = None,
) -> Path:
    """Write a deterministic mini safetensors checkpoint in `dir`."""
    root = Path(dir)
    if args is None:
        args = mini_args(shape)
    write_checkpoint(root, args, seed)
    index_path = root / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    shards = sorted(set(weight_map.values()))
    n = len(shards) + 1
    renamed = {old: re.sub(r"-of-\d{5}\.", f"-of-{n:05d}.", old) for old in shards}
    for old, new in renamed.items():
        (root / old).rename(root / new)
    weight_map = {name: renamed[shard] for name, shard in weight_map.items()}
    excluded = _excluded(args, seed)
    last = f"model-{n:05d}-of-{n:05d}.safetensors"
    save_file(excluded, root / last)
    weight_map |= {name: last for name in excluded}
    total = sum(math.prod(t.shape) * t.element_size() for t in excluded.values())
    total += json.loads(index_path.read_text())["metadata"]["total_size"]
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    index_path.write_text(json.dumps(index, indent=2))
    (root / "config.json").write_text(json.dumps(_hf_config(args), indent=2))
    (root / "tokenizer.json").write_text(_tokenizer().to_str())
    (root / "tokenizer_config.json").write_text(json.dumps(_tokenizer_config(), indent=2))
    return root


MINI_PROFILE_TOKENS = 1000
MINI_PROFILE_SOURCE = "ttiom.convert.testing"


def write_mini_profile(path: Path | str, shape: MiniShape = DEFAULT_SHAPE, seed: int = 0) -> Path:
    """Write a mini Usage Profile at `path`."""
    from ttiom.ref import usage_profile

    k = mini_args(shape).n_activated_experts
    rng = np.random.default_rng(seed)
    counts = np.stack(
        [rng.multinomial(k * MINI_PROFILE_TOKENS, [1 / shape.experts] * shape.experts) for _ in range(shape.layers)]
    )
    profile = usage_profile.UsageProfile(counts, k, MINI_PROFILE_TOKENS, MINI_PROFILE_SOURCE, MODEL_NAME)
    usage_profile.write(path, profile)
    return Path(path)


def build_mini_gguf(
    root: Path | str,
    shape: MiniShape = DEFAULT_SHAPE,
    seed: int = 0,
    jobs: int = 2,
    split_max_size: int = 0,
) -> tuple[Path, list[Path]]:
    """Create a mini checkpoint under `root/checkpoint` and build a portable GGUF under `root/model.gguf`."""
    from ttiom.convert import build

    root = Path(root)
    ckpt = write_mini_checkpoint(root / "checkpoint", shape, seed)
    out = root / "model.gguf"
    shards = build.build(ckpt, out, split_max_size=split_max_size, jobs=jobs)
    return ckpt, shards
