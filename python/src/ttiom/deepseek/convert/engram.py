# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's Engram File sources (docs/formats.md § Engram File): the two row tables from the checkpoint's Engram
shards, the model keys from ISTA shard 1 checked against the config, and the hash tables, computed with
ttiom.ref.engram and used only if they equal ISTA shard 1's. ttiom.convert.engram writes the container."""

import json
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert.engram import EngramMismatch
from ttiom.convert.plan import BLOCK_BYTES, ENGRAM_ARCH, ROWS_PER_BLOCK, Plan, PlanError, check_dtype
from ttiom.convert.sources import Checkpoint
from ttiom.deepseek.convert.sources import INFERENCE_CONFIG, Ista, Sources
from ttiom.ref import tokenizer
from ttiom.ref.engram import EngramLayout, NgramHash, compressed_token_map
from ttiom.ref.weights import ModelArgs, checkpoint_dtype, config

# docs/formats.md § Engram File § Keys: (ttiom-engram key, ISTA shard 1 key, ModelArgs field = inference/config.json
# key)
_KEYS = (
    ("layer_ids", "deepseek41.engram.layer_ids", "engram_layer_ids"),
    ("num_embeddings", "deepseek41.engram.num_embeddings", "engram_num_embeddings"),
    ("n_heads", "deepseek41.engram_n_heads", "engram_n_heads"),
    ("head_dim", "deepseek41.engram_head_dim", "engram_head_dim"),
    ("max_ngram_size", "deepseek41.engram_max_ngram_size", "engram_max_ngram_size"),
    ("vocab_size", "deepseek41.engram_vocab_size", "engram_vocab_size"),
    ("compressed_vocab_size", "deepseek41.engram_compressed_vocab_size", "engram_compressed_vocab_size"),
    ("pad_token_id", "deepseek41.engram_pad_token_id", "engram_pad_id"),
)
# § Engram File § Tensors, after the row tables
HASH_TABLES = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight", "engram_multipliers.weight")
# § Rows and blocks: a row is 256 FP8 values and 8 E8M0 scales
_ROW_VALUES, _ROW_SCALES = 256, 8
V = GGUFValueType


def engram_specs(checkpoint: Checkpoint, args: ModelArgs, ista: Ista) -> tuple[list[dict], list[str]]:
    """The Engram File entries' fields but index and offset, in file order, and its source.files."""
    rows, files = [], []
    for layer, n in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        stem = f"layers.{layer}.engram.embed"
        weight, scale = f"{stem}.weight", f"{stem}.scale"
        for name, width in ((weight, _ROW_VALUES), (scale, _ROW_SCALES)):
            if name not in checkpoint.tensors:
                raise PlanError(f"{name}: missing, but layer {layer} is in engram_layer_ids")
            check_dtype(checkpoint, name, checkpoint_dtype(name))
            if list(checkpoint.tensors[name].shape) != [n, width]:
                raise PlanError(f"{name}: shape {list(checkpoint.tensors[name].shape)}, expected {[n, width]}")
        w_file, s_file = checkpoint.tensors[weight].file, checkpoint.tensors[scale].file
        if w_file != s_file:
            raise PlanError(f"{scale}: in {s_file}, but its weight {weight} is in {w_file}")
        if w_file not in files:
            files.append(w_file)
        blocks = -(-n // ROWS_PER_BLOCK)
        rows.append(
            {
                "name": f"layers.{layer}.engram.rows",
                "ggml_type": GGMLQuantizationType.I8,
                "ne": (BLOCK_BYTES, blocks),
                "bytes": BLOCK_BYTES * blocks,
                "sources": (weight, scale),
                "source_file": files.index(w_file),
                "rows": n,
            }
        )
    ista_file = len(files)
    files.append(ista.files[0])
    tables = []
    for name in HASH_TABLES:
        info = ista.tensors.get(name)
        if info is None or info.shard != 0:
            where = "missing" if info is None else f"in {ista.files[info.shard]}"
            raise PlanError(f"{name}: {where}, expected in {ista.files[0]}")
        tables.append(
            {
                "name": name,
                "ggml_type": info.type,
                "ne": tuple(info.ne),
                "bytes": info.nbytes,
                "sources": (name,),
                "source_file": ista_file,
            }
        )
    return rows + tables, files


def model_kvs(args: ModelArgs, ista: Ista) -> list[tuple]:
    """The 8 model keys with ISTA's types and values, each compared with the checkpoint's config."""
    out = []
    for key, ista_key, field in _KEYS:
        kv = ista.engram_keys.get(ista_key)
        if kv is None:
            raise PlanError(f"{ista_key}: missing in {ista.files[0]}")
        want = getattr(args, field)
        array = kv.type == V.ARRAY
        value = list(kv.value) if array else kv.value
        if value != (list(want) if array else want):
            raise PlanError(f"{ista_key}: {value} in {ista.files[0]}, but the config's {field} is {want}")
        out.append(
            (f"{ENGRAM_ARCH}.{key}", kv.type, value, kv.sub_type) if array else (f"{ENGRAM_ARCH}.{key}", kv.type, value)
        )
    return out


def _plan_kvs(plan: Plan) -> dict[str, tuple]:
    """The plan's Engram keys by name, as (type, sub_type, value)."""
    out = {}
    for key, vtype, value, *sub in plan.engram_kvs:
        out[key] = (vtype, sub[0] if sub else None, value)
    return out


def check_keys(plan: Plan, src: Sources) -> None:
    """Raises EngramMismatch at the first model key of ISTA or the config that differs from the plan's, or at the
    first row-table source whose dtype or shape does not fit the plan's keys."""
    kvs = _plan_kvs(plan)
    checkpoint, ista = src.checkpoint, src.ista
    config = json.loads(src.config_inference)
    for key, ista_key, config_key in _KEYS:
        planned = kvs[f"{ENGRAM_ARCH}.{key}"]
        kv = ista.engram_keys.get(ista_key)
        if kv is None:
            raise EngramMismatch(ista_key, "present", "missing")
        if config_key not in config:
            raise EngramMismatch(f"{INFERENCE_CONFIG} {config_key}", "present", "missing")
        found = (kv.type, kv.sub_type, list(kv.value) if isinstance(kv.value, list) else kv.value)
        if found != planned:
            raise EngramMismatch(ista_key, planned, found)
        if config[config_key] != planned[2]:
            raise EngramMismatch(f"{INFERENCE_CONFIG} {config_key}", planned[2], config[config_key])

    head_dim = kvs[f"{ENGRAM_ARCH}.head_dim"][2]
    layers, rows = kvs[f"{ENGRAM_ARCH}.layer_ids"][2], kvs[f"{ENGRAM_ARCH}.num_embeddings"][2]
    for layer, n in zip(layers, rows, strict=True):
        for suffix, dtype, width in (("weight", "F8_E4M3", head_dim), ("scale", "F8_E8M0", head_dim // 32)):
            name = f"layers.{layer}.engram.embed.{suffix}"
            info = checkpoint.tensors.get(name)
            if info is None:
                raise EngramMismatch(name, "present", "missing")
            if info.dtype != dtype:
                raise EngramMismatch(name, dtype, info.dtype)
            if info.shape != (n, width):
                raise EngramMismatch(name, (n, width), info.shape)
    row_bytes = kvs[f"{ENGRAM_ARCH}.row_bytes"][2]
    if head_dim + head_dim // 32 != row_bytes:
        raise EngramMismatch(f"{ENGRAM_ARCH}.row_bytes", row_bytes, head_dim + head_dim // 32)


_GGML = {np.dtype("<i4"): GGMLQuantizationType.I32, np.dtype("<i8"): GGMLQuantizationType.I64}
_TABLES: dict[tuple[Path, Path], dict[str, bytes]] = {}


def _ref_tables(checkpoint: Checkpoint) -> dict[str, np.ndarray]:
    """The four hash tables of ttiom.ref.engram, in file order and numpy order (n_layers, columns)."""
    args = config(checkpoint.dir)
    tok = tokenizer.load(checkpoint.dir / "tokenizer.json")
    _, size = compressed_token_map(tok)
    if size != args.engram_compressed_vocab_size:  # NgramHash only asserts it
        raise EngramMismatch(
            f"{INFERENCE_CONFIG} engram_compressed_vocab_size", args.engram_compressed_vocab_size, size
        )
    h = NgramHash(args, EngramLayout.from_args(args), tok)
    n = len(args.engram_layer_ids)
    return {
        "engram_token_map.weight": h.token_map.numpy().astype("<i4"),
        "engram_primes.weight": h.primes.reshape(n, -1).numpy().astype("<i8"),
        "engram_offsets.weight": h.offsets.numpy().reshape(n, -1).astype("<i8"),
        "engram_multipliers.weight": h.multipliers.numpy().astype("<i8"),
    }


def hash_tables(checkpoint: Checkpoint, ista: Ista) -> dict[str, bytes]:
    """The four hash tables in file order, little-endian, each checked equal to ISTA shard 1's in GGML type, ne and
    bytes (EngramMismatch otherwise: expected is ISTA's, found ttiom.ref's). Memoized per pair of directories."""
    key = (checkpoint.dir.resolve(), ista.dir.resolve())
    if key not in _TABLES:
        tables = {}
        for name, table in _ref_tables(checkpoint).items():
            ttype, ne, payload = ista.engram_tensor(name)
            if ttype != _GGML[table.dtype]:
                raise EngramMismatch(f"{name} type", ttype.name, _GGML[table.dtype].name)
            if ne != table.shape[::-1]:
                raise EngramMismatch(f"{name} ne", ne, table.shape[::-1])
            theirs = np.frombuffer(payload, table.dtype).reshape(table.shape)
            if not np.array_equal(theirs, table):
                at = tuple(int(i) for i in np.argwhere(theirs != table)[0])
                raise EngramMismatch(f"{name}[{', '.join(map(str, at))}]", int(theirs[at]), int(table[at]))
            tables[name] = table.tobytes()
        _TABLES[key] = tables
    return dict(_TABLES[key])
