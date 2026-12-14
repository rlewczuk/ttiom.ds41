# SPDX-License-Identifier: Apache-2.0
"""Portable MXFP4 GGUF v3 verifier (structure, metadata, sharding, tensor shapes/types, and finite/canonical values)."""

import argparse
import dataclasses
import re
from pathlib import Path

import gguf
import numpy as np

from ttiom.convert import gguf as tg
from ttiom.deepseek.convert import engram, rules

QT = gguf.GGMLQuantizationType
_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")
_CHUNK_BYTES = 16 << 20  # 16 MiB

_REQUIRED_DEEPSEEK_KEYS = (
    "deepseek41.vocab_size",
    "deepseek41.embedding_length",
    "deepseek41.block_count",
    "deepseek41.attention.head_count",
    "deepseek41.attention.key_length",
    "deepseek41.attention.q_lora_rank",
    "deepseek41.attention.output_group_count",
    "deepseek41.attention.output_lora_rank",
    "deepseek41.attention.sliding_window",
    "deepseek41.attention.compress_ratios",
    "deepseek41.attention.layer_norm_rms_epsilon",
    "deepseek41.attention.compress_rope_freq_base",
    "deepseek41.attention.indexer.head_count",
    "deepseek41.attention.indexer.key_length",
    "deepseek41.kv_source_layer_ids",
    "deepseek41.index_source_layer_ids",
    "deepseek41.rope.dimension_count",
    "deepseek41.rope.freq_base",
    "deepseek41.rope.scaling.factor",
    "deepseek41.rope.scaling.original_context_length",
    "deepseek41.rope.scaling.yarn_beta_fast",
    "deepseek41.rope.scaling.yarn_beta_slow",
    "deepseek41.expert_count",
    "deepseek41.expert_used_count",
    "deepseek41.expert_feed_forward_length",
    "deepseek41.expert_weights_scale",
    "deepseek41.swiglu_clamp_shexp",
    "deepseek41.hyper_connection.count",
    "deepseek41.hyper_connection.sinkhorn_iterations",
    "deepseek41.hyper_connection.epsilon",
    "deepseek41.engram.present",
    "deepseek41.engram.layer_ids",
    "deepseek41.engram.num_embeddings",
    "deepseek41.engram_head_dim",
    "deepseek41.engram_n_heads",
    "deepseek41.engram_max_ngram_size",
    "deepseek41.engram_vocab_size",
    "deepseek41.engram_compressed_vocab_size",
    "deepseek41.engram_pad_token_id",
)

_REQUIRED_TOKENIZER_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
)


class VerifyError(ValueError):
    """Portable GGUF verification failed."""


@dataclasses.dataclass(frozen=True)
class VerifySummary:
    shard_count: int
    tensor_count: int
    total_bytes: int


def _user_keys(reader: gguf.GGUFReader) -> list[str]:
    return [k for k in reader.fields if not k.startswith("GGUF.")]


def _get(reader: gguf.GGUFReader, key: str, path: Path):
    field = reader.get_field(key)
    if field is None:
        raise VerifyError(f"{path.name}: missing required metadata key {key!r}")
    return field.contents()


def _discover_shards(path: Path) -> tuple[list[Path], list[gguf.GGUFReader]]:
    if not path.is_file():
        raise VerifyError(f"{path}: file does not exist")
    try:
        initial = gguf.GGUFReader(path)
    except Exception as err:
        raise VerifyError(f"{path.name}: failed to parse GGUF header: {err}") from err

    split_count_field = initial.get_field("split.count")
    if split_count_field is None:
        return [path], [initial]

    count = int(split_count_field.contents())
    if count <= 1:
        raise VerifyError(f"{path.name}: single-file portable GGUF must omit split.count (found {count})")

    m = _SHARD_RE.match(path.name)
    if not m:
        raise VerifyError(f"{path.name}: multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf")
    prefix, one_based, total = m.group(1), int(m.group(2)), int(m.group(3))
    if total != count:
        raise VerifyError(f"{path.name}: filename shard count {total} != split.count {count}")
    if not (1 <= one_based <= total):
        raise VerifyError(f"{path.name}: filename shard index {one_based} out of range 1..{total}")

    paths: list[Path] = []
    readers: list[gguf.GGUFReader] = []
    for idx in range(count):
        shard_path = path.parent / f"{prefix}-{idx + 1:05d}-of-{count:05d}.gguf"
        if not shard_path.is_file():
            raise VerifyError(f"{shard_path.name}: missing shard {idx + 1} of {count}")
        paths.append(shard_path)
        if idx == one_based - 1:
            readers.append(initial)
        else:
            try:
                readers.append(gguf.GGUFReader(shard_path))
            except Exception as err:
                raise VerifyError(f"{shard_path.name}: failed to parse GGUF header: {err}") from err
    return paths, readers


def _check_tensor_values(path: Path, tensor, head_dim: int) -> None:
    """Stream-verify finite & canonical values of one tensor payload."""
    ttype = tensor.tensor_type
    nbytes = int(tensor.n_bytes)
    offset = int(tensor.data_offset)
    name = tensor.name

    with open(path, "rb") as f:
        f.seek(offset)
        remaining = nbytes
        if ttype == QT.BF16:
            chunk_sz = (_CHUNK_BYTES // 2) * 2
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 2 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                u16 = np.frombuffer(raw, dtype="<u2")
                if ((u16 & 0x7F80) == 0x7F80).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite BF16 value")
                if (u16 == 0x8000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-canonical -0 BF16 value")
                remaining -= len(raw)
        elif ttype == QT.F32:
            chunk_sz = (_CHUNK_BYTES // 4) * 4
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 4 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                u32 = np.frombuffer(raw, dtype="<u4")
                if ((u32 & 0x7F800000) == 0x7F800000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite F32 value")
                if (u32 == 0x80000000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-canonical -0 F32 value")
                remaining -= len(raw)
        elif ttype == QT.MXFP4:
            if nbytes % 17 != 0:
                raise VerifyError(f"{path.name}: {name}: MXFP4 byte size {nbytes} is not a multiple of 17")
            chunk_sz = (_CHUNK_BYTES // 17) * 17
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 17 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17)
                if (blocks[:, 0] == 0xFF).any():
                    raise VerifyError(f"{path.name}: {name}: MXFP4 E8M0 scale contains 0xFF (NaN)")
                packed = blocks[:, 1:]
                if ((packed & 0x0F) == 0x8).any() or (((packed >> 4) & 0x0F) == 0x8).any():
                    raise VerifyError(f"{path.name}: {name}: MXFP4 contains non-canonical -0 nibble (0x8)")
                remaining -= len(raw)
        elif ttype == QT.I8 and name.endswith(".engram_embed.weight"):
            if head_dim <= 0 or head_dim % 32 != 0:
                raise VerifyError(
                    f"{path.name}: {name}: invalid engram_head_dim {head_dim} (must be positive multiple of 32)"
                )
            row_bytes = head_dim + head_dim // 32
            if nbytes % row_bytes != 0:
                raise VerifyError(f"{path.name}: {name}: byte size {nbytes} is not a multiple of {row_bytes}")
            chunk_sz = max(row_bytes, (_CHUNK_BYTES // row_bytes) * row_bytes)
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % row_bytes != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, row_bytes)
                if ((rows[:, :head_dim] & 0x7F) == 0x7F).any():
                    raise VerifyError(f"{path.name}: {name}: Engram FP8 contains NaN")
                if (rows[:, head_dim:] == 0xFF).any():
                    raise VerifyError(f"{path.name}: {name}: Engram E8M0 scale contains 0xFF (NaN)")
                remaining -= len(raw)


def verify(path: Path | str, *, check_values: bool = True) -> VerifySummary:
    """Verify a portable MXFP4 GGUF v3 file or shard set. Raises VerifyError on any violation."""
    paths, readers = _discover_shards(Path(path))
    n_shards = len(paths)
    total_bytes = sum(p.stat().st_size for p in paths)

    # Check container version, alignment, forbidden keys, and split.* consistency across all shards.
    declared_total: int | None = None
    actual_total = 0
    for idx, (sp, r) in enumerate(zip(paths, readers, strict=True)):
        ver = r.get_field("GGUF.version")
        if ver is None or int(ver.contents()) != 3:
            raise VerifyError(f"{sp.name}: expected GGUF version 3, got {ver.contents() if ver else None}")
        align = r.get_field("general.alignment")
        if align is None or int(align.contents()) != tg.ALIGNMENT:
            raise VerifyError(
                f"{sp.name}: expected general.alignment == {tg.ALIGNMENT}, got {align.contents() if align else None}"
            )
        keys = _user_keys(r)
        for k in keys:
            if k.startswith(("ttiom-", "ttiom.")) or "header_pad" in k:
                raise VerifyError(f"{sp.name}: forbidden key {k!r} in portable GGUF")
        if n_shards == 1:
            for sk in ("split.no", "split.count", "split.tensors.count"):
                if r.get_field(sk) is not None:
                    raise VerifyError(f"{sp.name}: single-file portable GGUF must omit {sk}")
        else:
            if int(_get(r, "split.no", sp)) != idx:
                raise VerifyError(f"{sp.name}: split.no != {idx}")
            if int(_get(r, "split.count", sp)) != n_shards:
                raise VerifyError(f"{sp.name}: split.count != {n_shards}")
            tc = int(_get(r, "split.tensors.count", sp))
            if declared_total is None:
                declared_total = tc
            elif tc != declared_total:
                raise VerifyError(f"{sp.name}: split.tensors.count {tc} != shard 0 value {declared_total}")
        if idx > 0:
            for k in keys:
                if k == "general.architecture" or k.startswith(("deepseek41.", "tokenizer.")):
                    raise VerifyError(f"{sp.name}: metadata key {k!r} is only allowed on shard 0")
        actual_total += len(r.tensors)

    if n_shards > 1 and actual_total != declared_total:
        raise VerifyError(f"{paths[0].name}: total tensors {actual_total} != split.tensors.count {declared_total}")

    # Shard 0 metadata checks.
    p0, r0 = paths[0], readers[0]
    arch = _get(r0, "general.architecture", p0)
    if arch != rules.ARCH:
        raise VerifyError(f"{p0.name}: general.architecture is {arch!r}, expected {rules.ARCH!r}")
    for key in _REQUIRED_DEEPSEEK_KEYS:
        _get(r0, key, p0)
    for key in _REQUIRED_TOKENIZER_KEYS:
        _get(r0, key, p0)

    n_layers = int(_get(r0, "deepseek41.block_count", p0))
    n_experts = int(_get(r0, "deepseek41.expert_count", p0))
    dim = int(_get(r0, "deepseek41.embedding_length", p0))
    inter = int(_get(r0, "deepseek41.expert_feed_forward_length", p0))
    vocab_size = int(_get(r0, "deepseek41.vocab_size", p0))
    n_heads = int(_get(r0, "deepseek41.attention.head_count", p0))
    head_dim = int(_get(r0, "deepseek41.attention.key_length", p0))
    q_lora_rank = int(_get(r0, "deepseek41.attention.q_lora_rank", p0))
    o_groups = int(_get(r0, "deepseek41.attention.output_group_count", p0))
    o_lora_rank = int(_get(r0, "deepseek41.attention.output_lora_rank", p0))
    index_n_heads = int(_get(r0, "deepseek41.attention.indexer.head_count", p0))
    index_head_dim = int(_get(r0, "deepseek41.attention.indexer.key_length", p0))
    hc = int(_get(r0, "deepseek41.hyper_connection.count", p0))
    compress_ratios = [int(x) for x in _get(r0, "deepseek41.attention.compress_ratios", p0)]
    kv_source_layers = {int(x) for x in _get(r0, "deepseek41.kv_source_layer_ids", p0)}
    index_source_layers = {int(x) for x in _get(r0, "deepseek41.index_source_layer_ids", p0)}
    if o_groups <= 0 or (n_heads * head_dim) % o_groups != 0:
        raise VerifyError(
            f"{p0.name}: invalid attention.output_group_count {o_groups} for n_heads={n_heads}, head_dim={head_dim}"
        )
    if len(compress_ratios) < n_layers:
        raise VerifyError(
            f"{p0.name}: attention.compress_ratios length {len(compress_ratios)} < block_count {n_layers}"
        )
    tokens = _get(r0, "tokenizer.ggml.tokens", p0)
    token_types = _get(r0, "tokenizer.ggml.token_type", p0)
    if len(tokens) != vocab_size or len(token_types) != vocab_size:
        raise VerifyError(
            f"{p0.name}: tokenizer length ({len(tokens)}/{len(token_types)}) != vocab_size ({vocab_size})"
        )

    # Tensor index, alignment, bounds, and duplicate checks.
    tensors_by_name: dict[str, tuple[Path, object]] = {}
    for sp, r in zip(paths, readers, strict=True):
        fsize = sp.stat().st_size
        for t in r.tensors:
            if t.name in tensors_by_name:
                raise VerifyError(f"{sp.name}: duplicate tensor {t.name!r}")
            off = int(t.data_offset)
            nb = int(t.n_bytes)
            if off % tg.ALIGNMENT != 0:
                raise VerifyError(f"{sp.name}: {t.name}: data_offset {off} is not {tg.ALIGNMENT}-byte aligned")
            if off + nb > fsize:
                raise VerifyError(f"{sp.name}: {t.name}: extends past file end ({off + nb} > {fsize})")
            tensors_by_name[t.name] = (sp, t)

    def expect_tensor(name: str, ttype: QT, ne: list[int]) -> None:
        if name not in tensors_by_name:
            raise VerifyError(f"{p0.name}: missing required tensor {name!r}")
        sp, t = tensors_by_name[name]
        if t.tensor_type != ttype:
            raise VerifyError(f"{sp.name}: {name}: type {t.tensor_type.name}, expected {ttype.name}")
        got_ne = [int(x) for x in t.shape]
        if got_ne != ne:
            raise VerifyError(f"{sp.name}: {name}: ne {got_ne}, expected {ne}")

    expect_tensor("token_embd.weight", QT.BF16, [dim, vocab_size])
    expect_tensor("output.weight", QT.BF16, [dim, vocab_size])
    expect_tensor("output_norm.weight", QT.F32, [dim])
    o_dim = o_groups * o_lora_rank
    wo_a_in = n_heads * head_dim // o_groups
    hc_m = (2 + hc) * hc
    for layer in range(n_layers):
        p = f"blk.{layer}."
        expect_tensor(p + "attn_norm.weight", QT.F32, [dim])
        expect_tensor(p + "attn_q_a_norm.weight", QT.F32, [q_lora_rank])
        expect_tensor(p + "attn_kv_a_norm.weight", QT.F32, [head_dim])
        expect_tensor(p + "attn_sinks.weight", QT.F32, [n_heads])
        expect_tensor(p + "attn_q_a.weight", QT.BF16, [dim, q_lora_rank])
        expect_tensor(p + "attn_q_b.weight", QT.BF16, [q_lora_rank, n_heads * head_dim])
        expect_tensor(p + "attn_kv.weight", QT.BF16, [dim, head_dim])
        expect_tensor(p + "attn_output_a.weight", QT.BF16, [wo_a_in, o_dim])
        expect_tensor(p + "attn_output_b.weight", QT.BF16, [o_dim, dim])
        expect_tensor(p + "ffn_norm.weight", QT.F32, [dim])
        expect_tensor(p + "ffn_gate_inp.weight", QT.BF16, [dim, n_experts])
        expect_tensor(p + "exp_probs_b.bias", QT.F32, [n_experts])
        expect_tensor(p + "ffn_gate_shexp.weight", QT.BF16, [dim, inter])
        expect_tensor(p + "ffn_up_shexp.weight", QT.BF16, [dim, inter])
        expect_tensor(p + "ffn_down_shexp.weight", QT.BF16, [inter, dim])
        for part in ("attn", "ffn"):
            expect_tensor(p + f"hc_{part}_base.weight", QT.F32, [hc_m])
            expect_tensor(p + f"hc_{part}_fn.weight", QT.F32, [hc * dim, hc_m])
            expect_tensor(p + f"hc_{part}_scale.weight", QT.F32, [3])

        kv_source = layer in kv_source_layers
        if kv_source:
            expect_tensor(p + "attn_compressor_norm.weight", QT.F32, [head_dim])
            expect_tensor(p + "attn_compressor_kv.weight", QT.BF16, [dim, head_dim])
            if compress_ratios[layer] > 1:
                expect_tensor(p + "attn_compressor_gate.weight", QT.BF16, [dim, head_dim])
        if layer in index_source_layers:
            expect_tensor(p + "indexer.proj.weight", QT.BF16, [dim, index_n_heads])
            expect_tensor(p + "indexer.attn_q_b.weight", QT.BF16, [q_lora_rank, index_n_heads * index_head_dim])
            if kv_source:
                expect_tensor(p + "indexer.k_norm.weight", QT.F32, [index_head_dim])
                expect_tensor(p + "indexer.attn_k.weight", QT.BF16, [head_dim, index_head_dim])

        expect_tensor(p + "ffn_gate_exps.weight", QT.MXFP4, [dim, inter, n_experts])
        expect_tensor(p + "ffn_up_exps.weight", QT.MXFP4, [dim, inter, n_experts])
        expect_tensor(p + "ffn_down_exps.weight", QT.MXFP4, [inter, dim, n_experts])

    engram_head_dim = int(_get(r0, "deepseek41.engram_head_dim", p0))
    if bool(_get(r0, "deepseek41.engram.present", p0)):
        if engram_head_dim <= 0 or engram_head_dim % 32 != 0:
            raise VerifyError(
                f"{p0.name}: invalid deepseek41.engram_head_dim {engram_head_dim} (must be positive multiple of 32)"
            )
        engram_layers = [int(x) for x in _get(r0, "deepseek41.engram.layer_ids", p0)]
        engram_rows = [int(x) for x in _get(r0, "deepseek41.engram.num_embeddings", p0)]
        n_eng = len(engram_layers)
        n_heads_eng = int(_get(r0, "deepseek41.engram_n_heads", p0))
        max_ng = int(_get(r0, "deepseek41.engram_max_ngram_size", p0))
        n_cols = n_heads_eng * (max_ng - 1)
        row_bytes = engram_head_dim + engram_head_dim // 32
        wkv_in = n_cols * engram_head_dim
        wkv_out = dim * (hc + 1)
        for layer, n_rows in zip(engram_layers, engram_rows, strict=True):
            expect_tensor(f"blk.{layer}.engram_embed.weight", QT.I8, [row_bytes, n_rows])
            expect_tensor(f"blk.{layer}.engram_wkv.weight", QT.BF16, [wkv_in, wkv_out])
            expect_tensor(f"blk.{layer}.engram_q.weight", QT.BF16, [dim, hc])
            expect_tensor(f"blk.{layer}.engram_k.weight", QT.BF16, [dim, hc])
        expect_tensor(engram.HASH_TABLES[0], QT.I32, [vocab_size])
        expect_tensor(engram.HASH_TABLES[1], QT.I64, [n_cols, n_eng])
        expect_tensor(engram.HASH_TABLES[2], QT.I64, [n_cols, n_eng])
        expect_tensor(engram.HASH_TABLES[3], QT.I64, [max_ng, n_eng])

    if check_values:
        for sp, t in tensors_by_name.values():
            _check_tensor_values(sp, t, engram_head_dim)

    return VerifySummary(shard_count=n_shards, tensor_count=actual_total, total_bytes=total_bytes)


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "verify a portable MXFP4 GGUF v3 file or shard set"
    parser = subparsers.add_parser("verify", help=text, description=text)
    parser.add_argument("path", type=Path, help="path to the .gguf file or any shard")
    return parser


def run(args: argparse.Namespace) -> int:
    summary = verify(args.path)
    print(
        f"verified {args.path}: {summary.shard_count} shard(s), {summary.tensor_count} tensors, {summary.total_bytes} B"
    )
    return 0
