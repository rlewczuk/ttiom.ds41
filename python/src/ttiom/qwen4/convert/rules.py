# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's ModelRules (docs/MODELS.md § 6.4; QWEN-PACKS spec): where each checkpoint tensor goes, its stored
name, format, orientation and transform, the Device Pack's keys, and the Routed Experts' Coded Pack plan. RULES is the
object the registry finds for model_type qwen4_moe."""

import dataclasses
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, GGUFValueType

from ttiom.convert import coded, coded_bfp8, quant, qwen4_tokenizer
from ttiom.convert.engram import EngramMismatch
from ttiom.convert.plan import (
    BLOCK_BYTES,
    ENGRAM_ARCH,
    ENGRAM_D,
    PROFILE_FILE,
    Copy,
    Entry,
    Format,
    Orientation,
    Plan,
    PlanError,
    RowLayout,
)
from ttiom.convert.rules import CODED, ENGRAM, EXCLUDED, PACK, PART, EngramPlan, FileRole, TensorClass
from ttiom.convert.sources import Checkpoint
from ttiom.convert.verify import PACK_D, ModelShape
from ttiom.qwen4.convert import stats as expert_stats
from ttiom.qwen4.convert import stored as tf
from ttiom.ref import usage_profile

MODEL_NAME = "Qwen4-35B-A3B"
PREFIX = "model.language_model."
NK, KN = Orientation.nk, Orientation.kn
BF16, BFP8_B = Format.bf16, Format.bfp8_b

# ../QUANT-FORMATS/findings.md § Answer: the stored format of each dense 2-D class (FAKE-QUANT's class names,
# ttiom_qwen4_teacher.quant.WEIGHT_CLASSES). The four bf16 dense classes are the decision rule's (KL criterion);
# hc_block_inject is a gate. --dense-bf16 stores the bfp8_b ones bf16 (QUANT-METHODS § Dense part at bf16).
FORMATS: dict[str, Format] = {
    **dict.fromkeys(("qsa_o", "gdn_qkv", "gdn_out", "hc_mix_down", "hc_block_inject"), BF16),
    **dict.fromkeys(
        (
            *("qsa_q", "qsa_k", "qsa_v", "indexer_qk", "gdn_z"),
            *("shared_gate", "shared_up", "shared_down", "hc_mix_up"),
            *("engram_key", "engram_value", "lm_head"),
        ),
        BFP8_B,
    ),
}


def finer(*classes: str) -> Format:
    """The format of the most precise of the classes: bf16 over bfp8_b."""
    return BF16 if any(FORMATS[c] == BF16 for c in classes) else BFP8_B


# pattern (the name without PREFIX, layer number as L) -> (FAKE-QUANT class or kind, orientation, transform).
# Classes not in FORMATS (gates, router, norms, A_log, dt_bias, convs) are stored bf16.
_HC = ("attn_hyper_connection", "mlp_hyper_connection")
_TABLE: dict[str, tuple[str, Orientation, str | None]] = {
    "layers.L.self_attn.q_proj.weight": ("qsa_q", KN, "rope_q"),
    "layers.L.self_attn.k_proj.weight": ("qsa_k", KN, "rope"),
    "layers.L.self_attn.v_proj.weight": ("qsa_v", KN, None),
    "layers.L.self_attn.o_proj.weight": ("qsa_o", KN, None),
    "layers.L.self_attn.q_norm.weight": ("norm", NK, "rope"),
    "layers.L.self_attn.k_norm.weight": ("norm", NK, "rope"),
    "layers.L.self_attn.indexer.index_qk_proj.weight": ("indexer_qk", KN, "rope_index"),
    "layers.L.self_attn.indexer.q_layernorm.weight": ("norm", NK, "rope_index"),
    "layers.L.self_attn.indexer.k_layernorm.weight": ("norm", NK, "rope_index"),
    "layers.L.linear_attn.in_proj_qkv.weight": ("gdn_qkv", KN, None),
    "layers.L.linear_attn.in_proj_z.weight": ("gdn_z", KN, None),
    "layers.L.linear_attn.in_proj_a.weight": ("gdn_a", KN, None),
    "layers.L.linear_attn.in_proj_b.weight": ("gdn_b", KN, None),
    "layers.L.linear_attn.out_proj.weight": ("gdn_out", KN, None),
    "layers.L.linear_attn.A_log": ("A_log", NK, None),
    "layers.L.linear_attn.dt_bias": ("dt_bias", NK, None),
    "layers.L.linear_attn.conv1d.weight": ("conv1d", NK, "conv"),
    "layers.L.linear_attn.norm.weight": ("norm", NK, None),
    "layers.L.mlp.gate.weight": ("router", KN, None),
    "layers.L.mlp.shared_expert.gate_proj.weight": ("shared_gate", KN, None),
    "layers.L.mlp.shared_expert.up_proj.weight": ("shared_up", KN, None),
    "layers.L.mlp.shared_expert.down_proj.weight": ("shared_down", KN, None),
    "layers.L.mlp.shared_expert_gate.weight": ("shared_expert_gate", KN, None),
    **{f"layers.L.{hc}.input_mix_weight_down.weight": ("hc_mix_down", KN, "inject") for hc in _HC},
    **{f"layers.L.{hc}.input_mix_weight_up.weight": ("hc_mix_up", KN, None) for hc in _HC},
    **{f"layers.L.{hc}.hc_norm.weight": ("norm", NK, None) for hc in _HC},
    "layers.L.ple.key_proj.weight": ("engram_key", KN, None),
    "layers.L.ple.value_proj.weight": ("engram_value", KN, None),
    "layers.L.ple.conv1d.weight": ("conv1d", NK, "conv"),
    **{f"layers.L.ple.norm_{n}.weight": ("norm", NK, None) for n in ("conv", "key", "query")},
    "hyper_connection_mixer.hc_norm.weight": ("norm", NK, None),
    "hyper_connection_mixer.input_mix_weight_down.weight": ("hc_mix_down", KN, None),
    "hyper_connection_mixer.input_mix_weight_up.weight": ("hc_mix_up", KN, None),
    "lm_head.weight": ("lm_head", KN, None),
    "embed_tokens.weight": ("embed", NK, None),
}
_INJECT = {f"layers.L.{hc}.block_inject_weight.weight": f"layers.L.{hc}.input_mix_weight_down.weight" for hc in _HC}
_EXPERTS = ("layers.L.mlp.experts.gate_up_proj", "layers.L.mlp.experts.down_proj")
_ENGRAM = "layers.L.ple.ple_embedding."
_EXCLUDED_PREFIXES = ("mtp.", "model.visual.")
_MIXER = "hyper_connection_mixer."
TAIL = (
    f"{_MIXER}hc_norm.weight",
    f"{_MIXER}input_mix_weight_down.weight",
    f"{_MIXER}input_mix_weight_up.weight",
    "lm_head.weight",
    "embed.weight",
)
# The Engram File (QWEN-ENGRAM-FILE spec § Version 2): the row format is QUANT-FORMATS' (findings.md § Engram rows),
# 128 values a row (Qwen's RowFormat); the hash constants are the checkpoint's buffers, stored in this order.
ROW_LAYOUT = RowLayout("q8_0", 128)
HASH_FAMILY = "qwen4"
_SHARD = re.compile(r"ngram_embedding\.shard_(\d+)\.weight")
# stored name -> the buffer after PREFIX layers.L.ple.ple_embedding.
HASH_TENSORS = {
    "engram_multipliers.weight": "layer_multipliers",
    "engram_primes.weight": "ngram_heads_vocab_sizes",
    "engram_offsets.weight": "ngram_heads_offsets",
}
_W = ("w1", "w3", "w2")  # gate, up, down: the Coded Pack's order and LOADER's names
_CODED_NAME = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.weight")
_STATS_FLAG = "--expert-stats-dir ($TTIOM_QWEN4_EXPERT_STATS_DIR)"
_LAYER = re.compile(r"layers\.(\d+)\.(.*)")


def split(name: str) -> tuple[str, int | None]:
    """(pattern, layer) of a checkpoint name: PREFIX dropped (lm_head has none), the layer number as L."""
    short = name.removeprefix(PREFIX)
    m = _LAYER.fullmatch(short)
    return (f"layers.L.{m.group(2)}", int(m.group(1))) if m else (short, None)


def stored_name(name: str) -> str:
    """The Device Pack name of a checkpoint tensor (spec § Stored transforms; plan Decision 4)."""
    pattern, layer = split(name)
    short = name.removeprefix(PREFIX)
    if pattern == "embed_tokens.weight":
        return "embed.weight"
    if _TABLE.get(pattern, ("", NK, None))[2] == "inject":
        return short.replace("input_mix_weight_down.weight", "down_inject.weight")
    return short


def transform_of(name: str) -> str | None:
    """The stored transform of a Device Pack tensor's first source (rope_q, rope, rope_index, conv, inject), or None."""
    return _TABLE[split(name)[0]][2]


def weight_class(name: str) -> str:
    """FAKE-QUANT's class (or norm, conv1d, A_log, dt_bias, embed) of a Device Pack source; hc_block_inject for an
    inject; expert, engram or excluded for the others; KeyError for an unknown name."""
    if name.startswith(_EXCLUDED_PREFIXES):
        return "excluded"
    pattern, _ = split(name)
    if pattern in _INJECT:
        return "hc_block_inject"
    if pattern in _EXPERTS:
        return "expert"
    if pattern.startswith(_ENGRAM):
        return "engram"
    return _TABLE[pattern][0]


@dataclasses.dataclass
class Sources:
    """Qwen's sources: the checkpoint, its config.json's text_config and the expert statistics (None: not given; the
    mxfp4 Coded Pack needs them)."""

    checkpoint: Checkpoint
    text: dict
    stats: expert_stats.ExpertStats | None = None

    @property
    def shape(self) -> dict:
        t = self.text
        return {
            "layers": t["num_hidden_layers"],
            "experts": t["num_experts"],
            "hidden": t["hidden_size"],
            "intermediate": t["moe_intermediate_size"],
            "ista_tensors": 0,
        }

    def hashed(self) -> dict:
        return {}


def _profile_role() -> FileRole:
    return FileRole(
        PROFILE_FILE,
        "usage-profile",
        "ttiom-usage-profile",
        usage_profile.VERSION_MAJOR,
        0,
        minor=usage_profile.VERSION_MINOR,
    )


class QwenRules:
    model_type = "qwen4_moe"
    manifest_name = MODEL_NAME
    # docs/formats.md § Model Directory: this leaf's roles; QWEN-EXPERT-PACKS and QWEN-ENGRAM-FILE add theirs.
    files = (
        FileRole("device-pack.gguf", "device-pack", "ttiom-pack", 3, PACK_D, oldest=2),
        FileRole("engram.gguf", "engram", "ttiom-engram", 2, ENGRAM_D),
        _profile_role(),
        FileRole(coded.CODED_FILE, "coded-pack", coded.CODED_ARCH, 2, PACK_D),
        FileRole(coded.FORMS["bfp8_b"][0], "coded-pack-bfp8", coded.CODED_ARCH, 2, PACK_D, optional=True),
    )
    config_keys = {"config.hf": "config.json"}
    source_dirs = {"expert-stats": "TTIOM_QWEN4_EXPERT_STATS_DIR"}
    commands = ()
    shape = ModelShape(layers=40, experts=256, hidden=2048, intermediate=512, ista_tensors=0)
    profile_k = 8
    # the index, config.json and the tokenizer files qwen4_tokenizer.metadata reads
    metadata = (Checkpoint.INDEX, "config.json", "tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py")
    pack_tail = TAIL
    # The BFP8_b Coded Pack too (ttiom-convert coded-pack-bfp8): a rebuilt checkpoint's mtimes would refuse its journal.
    restart_files = (coded_bfp8.FILE, coded_bfp8.JOURNAL, coded_bfp8.JOURNAL + ".tmp")

    def open(self, checkpoint: Checkpoint, dirs: Mapping[str, Path]) -> Sources:
        """The checkpoint and, when dirs has expert-stats, the statistics (their manifest checked: PlanError)."""
        src = Sources(checkpoint, json.loads(checkpoint.text("config.json"))["text_config"])
        if "expert-stats" in dirs:
            src = dataclasses.replace(src, stats=expert_stats.open(dirs["expert-stats"], src.shape))
        return src

    def classify(self, src: Sources, name: str) -> TensorClass:
        """weight_class(name) as the plan's TensorClass."""
        try:
            cls = weight_class(name)
        except KeyError:
            raise PlanError(
                f"{name}: no Device Pack class, Coded Pack or Engram source or exclusion of Qwen's rules"
            ) from None
        if cls == "excluded":
            return TensorClass(EXCLUDED)
        pattern, layer = split(name)
        if layer is not None and layer >= src.text["num_hidden_layers"]:
            raise PlanError(
                f"{name}: layer {layer}, but the config has num_hidden_layers {src.text['num_hidden_layers']}"
            )
        if cls == "expert":
            return TensorClass(CODED, layer=layer)
        if cls == "engram":
            return TensorClass(ENGRAM, layer=layer)
        if cls == "hc_block_inject":
            return TensorClass(PART, dtype="BF16", into=name.replace("block_inject_weight", "input_mix_weight_down"))
        _, orientation, transform = _TABLE[pattern]
        shape = src.checkpoint.tensors[name].shape
        fmt = FORMATS.get(cls)
        stored_shape = None
        if transform == "inject":
            fmt = finer(cls, "hc_block_inject")
            stored_shape = (shape[0] + tf.INJECT_PITCH * src.text["hc_count"], shape[1])
        elif transform == "conv":
            stored_shape = (shape[2], shape[0])
        return TensorClass(
            PACK,
            orientation,
            row_major=cls == "embed",
            layer=layer,
            dtype="BF16",
            format=fmt,
            name=stored_name(name),
            shape=stored_shape,
        )

    def check_classes(self, src: Sources, classes: Mapping[str, TensorClass]) -> None:
        """Both expert tensors of every layer are in the checkpoint."""
        have = set(classes)
        for layer in range(src.text["num_hidden_layers"]):
            for pattern in _EXPERTS:
                name = PREFIX + pattern.replace("L", str(layer), 1)
                if name not in have:
                    raise PlanError(f"{name}: missing")

    def stored(self, src: Sources, entry: Entry) -> np.ndarray | None:
        transform = transform_of(entry.sources[0])
        if transform is None:
            return None
        w = [read(src.checkpoint, n) for n in entry.sources]
        return tf.TRANSFORMS[transform].forward(src.text, *w)

    def tokenizer_keys(self, src: Sources) -> list[tuple]:
        return qwen4_tokenizer.metadata(src.checkpoint.dir)

    def coded_tensors(self, src: Sources) -> list[dict]:
        """Per (layer, expert): gate, up, down [N, K] as HF stores them: gate_up_proj[E]'s halves (HF chunk(2)) and
        down_proj[E]."""
        t, ck = src.text, src.checkpoint
        inter, hidden = t["moe_intermediate_size"], t["hidden_size"]
        file_index = {f: i for i, f in enumerate(ck.files)}
        out = []
        for layer in range(t["num_hidden_layers"]):
            gate_up, down = (PREFIX + p.replace("L", str(layer), 1) for p in _EXPERTS)
            for e in range(t["num_experts"]):
                for w, shape, source in (
                    ("w1", (inter, hidden), f"{gate_up}[{e},0:{inter}]"),
                    ("w3", (inter, hidden), f"{gate_up}[{e},{inter}:{2 * inter}]"),
                    ("w2", (hidden, inter), f"{down}[{e}]"),
                ):
                    out.append(
                        {
                            "name": f"layers.{layer}.ffn.experts.{e}.{w}.weight",
                            "shape": shape,
                            "sources": (source,),
                            "source_file": file_index[ck.tensors[source.split("[")[0]].file],
                        }
                    )
        return out

    def coded_quant(self, src: Sources, form: str) -> str:
        """mxfp4: M2 and the statistics manifest's sha256; bfp8_b: the host packer's RTN."""
        if form == "bfp8_b":
            return "rtn bfp8"
        if form != "mxfp4":
            raise ValueError(f"{form}: no Coded Pack form of Qwen's")
        return f"{quant.METHOD} stats={_stats(src, 'the mxfp4 Coded Pack').sha256}"

    def expert_pages(self, src: Sources, entry: Entry, form: str, budget: int = coded.CHUNK_BUDGET):
        """W's own bf16 bytes (one read: a half of gate_up_proj[E], or down_proj[E]) as `form` pages, computed whole
        (M2 is not band-separable; every range check runs before the first band), then yielded in bands of whole
        tile rows of at most `budget` page bytes (one tile row at least). mxfp4: M2 with the statistics' H."""
        m = _CODED_NAME.fullmatch(entry.name)
        if m is None:
            raise ValueError(f"{entry.name}: no Coded Pack matrix of Qwen's")
        layer, e, w = int(m.group(1)), int(m.group(2)), m.group(3)
        n, k = entry.shape
        stacked = PREFIX + _EXPERTS[w == "w2"].replace("L", str(layer), 1)
        if src.checkpoint.tensors[stacked].dtype != "BF16":
            raise PlanError(f"{stacked}: stored as {src.checkpoint.tensors[stacked].dtype}, expected BF16")
        rows = {"w1": range(0, n), "w3": range(n, 2 * n), "w2": None}[w]
        bits = src.checkpoint.read(stacked, rows, at=(e,)).view(np.uint16).reshape(n, k)
        if form == "bfp8_b":
            pages = coded.bfp8_pages(bits, entry.name)
        elif form == "mxfp4":
            h = _stats(src, entry.name).hessian(layer, e, "down" if w == "w2" else "gate_up")
            codes, scales = quant.m2(torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16), h)
            pages = coded.pages(codes.numpy(), scales.numpy(), entry.name)
        else:
            raise ValueError(f"{entry.name}: no {form} pages of Qwen's experts")
        row = len(pages) // (n // 32)  # pages a tile row
        step = row * max(1, budget // (row * coded.PAGE))
        return (pages[i : i + step] for i in range(0, len(pages), step))

    def engram_plan(self, src: Sources) -> EngramPlan:
        """One version-2 row table per Engram layer (config ple_layer_ids, 1-based) from its shards, then the three
        hash tensors, one row per table."""
        ck = src.checkpoint
        files: list[str] = []

        def file_index(name: str) -> int:
            if ck.tensors[name].file not in files:
                files.append(ck.tensors[name].file)
            return files.index(ck.tensors[name].file)

        layers = _engram_layers(src)
        rows = []
        for layer in layers:
            shards = _shards(ck, layer)
            n = sum(ck.tensors[name].shape[0] for name in shards)
            rows.append(
                {
                    "name": f"layers.{layer}.engram.rows",
                    "ggml_type": GGMLQuantizationType.I8,
                    "ne": (BLOCK_BYTES, ROW_LAYOUT.blocks(n)),
                    "bytes": BLOCK_BYTES * ROW_LAYOUT.blocks(n),
                    "sources": tuple(shards),
                    "source_file": file_index(shards[0]),
                    "rows": n,
                }
            )
            for name in shards:
                file_index(name)
        tables = []
        for stored, buffer in HASH_TENSORS.items():
            names = [_buffer(layer, buffer) for layer in layers]
            lengths = {_check_buffer(ck, name) for name in names}
            if len(lengths) != 1:
                raise PlanError(f"{names[0]}: lengths {sorted(lengths)} differ between the Engram layers")
            (length,) = lengths
            tables.append(
                {
                    "name": stored,
                    "ggml_type": GGMLQuantizationType.I64,
                    "ne": (length, len(layers)),
                    "bytes": 8 * length * len(layers),
                    "sources": tuple(names),
                    "source_file": file_index(names[0]),
                }
            )
        a = ENGRAM_ARCH
        model_kvs = [
            (f"{a}.layer_ids", GGUFValueType.ARRAY, layers, GGUFValueType.INT32),
            (f"{a}.num_embeddings", GGUFValueType.ARRAY, [r["rows"] for r in rows], GGUFValueType.INT32),
            (f"{a}.hash_family", GGUFValueType.STRING, HASH_FAMILY),
        ]
        return EngramPlan(rows + tables, files, model_kvs, ROW_LAYOUT)

    def engram_check(self, plan: Plan, src: Sources) -> None:
        """EngramMismatch, naming the tensor and both values, for a row source that left the plan's shape, offsets
        not as many as the primes or not their running sum, a last bucket past the table's rows, or a multiplier not
        odd and positive."""
        ck = src.checkpoint
        for entry in plan.engram:
            if entry.rows is not None:
                for name in entry.sources:
                    info = ck.tensors.get(name)
                    found = None if info is None else (info.dtype, info.shape)
                    first = ck.tensors[entry.sources[0]]
                    if found != ("BF16", (first.shape[0], ROW_LAYOUT.row_values)):
                        raise EngramMismatch(name, ("BF16", (first.shape[0], ROW_LAYOUT.row_values)), found)
        for layer, entry in zip(_engram_layers(src), (e for e in plan.engram if e.rows is not None), strict=True):
            primes, offsets, multipliers = (
                _values(ck, _buffer(layer, b))
                for b in ("ngram_heads_vocab_sizes", "ngram_heads_offsets", "layer_multipliers")
            )
            if len(offsets) != len(primes):
                name = _buffer(layer, "ngram_heads_offsets")
                raise EngramMismatch(f"{name} length, as ngram_heads_vocab_sizes'", len(primes), len(offsets))
            total = 0
            for h, (p, o) in enumerate(zip(primes, offsets, strict=True)):
                if o != total:
                    raise EngramMismatch(f"{_buffer(layer, 'ngram_heads_offsets')}[{h}]", total, o)
                total += p
            if offsets[-1] + primes[-1] > entry.rows:
                raise EngramMismatch(
                    f"{_buffer(layer, 'ngram_heads_offsets')}[-1] + primes[-1]",
                    f"<= {entry.rows} rows",
                    offsets[-1] + primes[-1],
                )
            for s, m in enumerate(multipliers):
                if m <= 0 or m % 2 == 0:
                    raise EngramMismatch(f"{_buffer(layer, 'layer_multipliers')}[{s}]", "odd and > 0", m)

    def engram_tensor(self, src: Sources, name: str) -> bytes:
        """A hash tensor: its buffers' little-endian I64 values, one row per Engram layer."""
        buffer = HASH_TENSORS[name]
        return b"".join(src.checkpoint.read(_buffer(layer, buffer)).tobytes() for layer in _engram_layers(src))

    def copies(self, src: Sources, profile: Path | str | None) -> tuple[Copy, ...]:
        """The Usage Profile (None: data/usage-profile-qwen4/usage-profile.shipped when present)."""
        path = Path(profile) if profile is not None else _default_profile()
        if not path.is_file():
            raise PlanError(f"{path}: no Usage Profile file to copy as {PROFILE_FILE}")
        return (Copy(PROFILE_FILE, path, path.stat().st_size),)

    def finish(self, model_dir: Path, jobs: int) -> None:
        return None


def _default_profile() -> Path:
    import ttiom

    return Path(ttiom.__file__).resolve().parents[3] / "data" / "usage-profile-qwen4" / PROFILE_FILE


def _stats(src: Sources, what: str) -> expert_stats.ExpertStats:
    if src.stats is None:
        raise PlanError(f"{what}: Qwen's MXFP4 experts need the expert statistics: {_STATS_FLAG} not given")
    return src.stats


def _engram_layers(src: Sources) -> list[int]:
    """The Engram layers' model layer ids: config ple_layer_ids is 1-based."""
    return [i - 1 for i in src.text["ple_layer_ids"]]


def _buffer(layer: int, buffer: str) -> str:
    return f"{PREFIX}layers.{layer}.{_ENGRAM.removeprefix('layers.L.')}{buffer}"


def _shards(ck: Checkpoint, layer: int) -> list[str]:
    """The layer's row table shards in numeric order; PlanError for a gap, another dtype or another shape."""
    stem = _buffer(layer, "")
    found = {}
    for name in ck.tensors:
        if name.startswith(stem) and (m := _SHARD.fullmatch(name.removeprefix(stem))):
            found[int(m.group(1))] = name
    if not found:
        raise PlanError(f"{stem}ngram_embedding.shard_0.weight: missing, but layer {layer} is in ple_layer_ids")
    names = [found[i] if i in found else None for i in range(max(found) + 1)]
    if None in names:
        raise PlanError(f"{stem}ngram_embedding.shard_{names.index(None)}.weight: missing, shard {max(found)} is not")
    shape = None
    for name in names:
        info = ck.tensors[name]
        if info.dtype != "BF16":
            raise PlanError(f"{name}: stored as {info.dtype}, expected BF16")
        want = (shape or info.shape)[0], ROW_LAYOUT.row_values
        if len(info.shape) != 2 or tuple(info.shape) != want:
            raise PlanError(f"{name}: shape {list(info.shape)}, expected {list(want)}")
        shape = shape or info.shape
    return names


def _check_buffer(ck: Checkpoint, name: str) -> int:
    """A hash buffer's length; PlanError unless it is a 1-D I64 tensor."""
    info = ck.tensors.get(name)
    if info is None:
        raise PlanError(f"{name}: missing")
    if info.dtype != "I64" or len(info.shape) != 1:
        raise PlanError(f"{name}: {info.dtype} {list(info.shape)}, expected I64 of 1 dimension")
    return info.shape[0]


def _values(ck: Checkpoint, name: str) -> list[int]:
    return [int(v) for v in ck.read(name).view("<i8")]


def read(checkpoint: Checkpoint, name: str) -> np.ndarray:
    """A BF16 checkpoint tensor as fp32, in its shape."""
    info = checkpoint.tensors[name]
    if info.dtype != "BF16":
        raise PlanError(f"{name}: stored as {info.dtype}, expected BF16")
    bits = checkpoint.read(name).view(np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32).reshape(info.shape)


RULES = QwenRules()
