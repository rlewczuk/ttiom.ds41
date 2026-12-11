# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's ModelRules (docs/MODELS.md § 6.4): one rule row per row of docs/formats.md § Mapping from
the checkpoint, its Model Directory's files, the Coded Pack's checkpoint FP4/E8M0 sources, the Engram sources, the
ISTA and Usage Profile copies and the Host Pack step. RULES is the object the registry finds."""

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from ttiom.convert import coded
from ttiom.convert.plan import PROFILE_FILE, Copy, Entry, Orientation, Plan, PlanError
from ttiom.convert.rules import CODED, ENGRAM, EXCLUDED, PACK, SCALE, EngramPlan, FileRole, TensorClass
from ttiom.convert.sources import Checkpoint
from ttiom.convert.verify import ENGRAM_D, PACK_D, ModelShape
from ttiom.deepseek.convert import engram, host
from ttiom.deepseek.convert.sources import METADATA, MODEL_NAME, SHARDS, Sources, open_sources, shard_name
from ttiom.ref import usage_profile
from ttiom.ref.weights import checkpoint_dtype

NK, KN = Orientation.nk, Orientation.kn

# docs/formats.md § Mapping from the checkpoint, first table: pattern -> (orientation, row-major), one per row.
_RULES: dict[str, tuple[Orientation, bool]] = {
    "layers.L.attn.attn_sink": (NK, False),
    "layers.L.attn.kv_norm.weight": (NK, False),
    "layers.L.attn.q_norm.weight": (NK, False),
    **{f"layers.L.attn.{w}.weight": (KN, False) for w in ("wkv", "wo_a", "wo_b", "wq_a", "wq_b")},
    "layers.L.attn_norm.weight": (NK, False),
    "layers.L.ffn.gate.bias": (NK, False),
    "layers.L.ffn.gate.weight": (KN, False),
    **{f"layers.L.ffn.shared_experts.{w}.weight": (KN, False) for w in ("w1", "w2", "w3")},
    "layers.L.ffn_norm.weight": (NK, False),
    **{f"layers.L.hc_{part}_base": (NK, False) for part in ("attn", "ffn")},
    **{f"layers.L.hc_{part}_fn": (KN, False) for part in ("attn", "ffn")},
    **{f"layers.L.hc_{part}_scale": (NK, False) for part in ("attn", "ffn")},
    "layers.L.attn.compressor.norm.weight": (NK, False),
    "layers.L.attn.compressor.wgate.weight": (KN, False),
    "layers.L.attn.compressor.wkv.weight": (KN, False),
    "layers.L.attn.indexer.k_norm.weight": (NK, False),
    "layers.L.attn.indexer.weights_proj.weight": (KN, False),
    "layers.L.attn.indexer.wk.weight": (KN, False),
    "layers.L.attn.indexer.wq_b.weight": (KN, False),
    "layers.L.engram.wkv.weight": (KN, False),
    "layers.L.engram.q_weight": (NK, False),
    "layers.L.engram.k_weight": (NK, False),
    "head.weight": (KN, False),
    "norm.weight": (NK, False),
    "embed.weight": (NK, True),
}
_TAIL = ("head.weight", "norm.weight", "embed.weight")  # § Tensor order and names, after the layers
_WO_A = "layers.L.attn.wo_a.weight"  # stored as o_groups matrices
# § Mapping, second table
_EXCLUDED_PREFIXES = ("mtp.", "vision.", "aligner.")
_EXCLUDED_NAMES = frozenset({"image_start", "image_end", "image_newline"})
_EXCLUDED_PATTERNS = frozenset({"layers.L.ffn.gate.bias_vl"})
_ENGRAM_ROWS = ("layers.L.engram.embed.weight", "layers.L.engram.embed.scale")
# § Mapping, "not in the Pack": the Routed Experts go to the Coded Pack
_CODED_ROWS = tuple(f"layers.L.ffn.experts.E.{w}.{part}" for w in ("w1", "w3", "w2") for part in ("weight", "scale"))
_W_ORDER = {"w1": 0, "w3": 1, "w2": 2}  # gate, up, down: also the Coded Pack's order (§ Coded Pack)

_LAYER = re.compile(r"layers\.(\d+)\.(.*)")
_EXPERT = re.compile(r"ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")


def _split(name: str) -> tuple[str, int | None, int | None, str | None]:
    """(pattern with L and E, layer, expert, w) of a checkpoint name."""
    m = _LAYER.fullmatch(name)
    if not m:
        return name, None, None, None
    layer, rest = int(m.group(1)), m.group(2)
    e = _EXPERT.fullmatch(rest)
    if e:
        return f"layers.L.ffn.experts.E.{e.group(2)}.{e.group(3)}", layer, int(e.group(1)), e.group(2)
    return f"layers.L.{rest}", layer, None, None


def _default_profile() -> Path:
    import ttiom

    return Path(ttiom.__file__).resolve().parents[3] / "data" / "usage-profile" / PROFILE_FILE


class DeepSeekRules:
    model_type = "deepseek_v41"
    manifest_name = MODEL_NAME
    # docs/formats.md § Model Directory, in manifest order; the Host Pack is optional.
    files = (
        FileRole("device-pack.gguf", "device-pack", "ttiom-pack", 3, PACK_D, oldest=2),
        FileRole("engram.gguf", "engram", "ttiom-engram", 1, ENGRAM_D),
        *(FileRole(shard_name(i), "ista-shard", "gguf", 3, 0) for i in range(SHARDS)),
        FileRole(
            PROFILE_FILE,
            "usage-profile",
            "ttiom-usage-profile",
            usage_profile.VERSION_MAJOR,
            0,
            minor=usage_profile.VERSION_MINOR,
        ),
        FileRole("coded-pack.gguf", "coded-pack", "ttiom-coded", 1, PACK_D),
        FileRole(host.HOST_FILE, "host-pack", "ttiom-host", 1, PACK_D, optional=True),
    )
    config_keys = {"config.hf": "config.json", "config.inference": "inference/config.json"}
    source_dirs = {"ista": "TTIOM_ISTA_DIR"}
    commands = (host,)
    shape = ModelShape(layers=40, experts=384, hidden=5120, intermediate=2304, ista_tensors=1008)
    profile_k = 6
    metadata = METADATA
    pack_tail = _TAIL
    # The Host Pack too: the new shards' mtimes would refuse its journal.
    restart_files = (host.HOST_FILE, host.JOURNAL, host.JOURNAL + ".tmp")

    def open(self, checkpoint: Checkpoint, dirs: Mapping[str, Path]) -> Sources:
        return open_sources(checkpoint, dirs)

    def classify(self, src: Sources, name: str) -> TensorClass:
        args = src.args
        if name.startswith(_EXCLUDED_PREFIXES) or name in _EXCLUDED_NAMES:
            return TensorClass(EXCLUDED)
        pattern, layer, expert, _ = _split(name)
        if layer is not None and layer >= args.n_layers:
            raise PlanError(f"{name}: layer {layer}, but the config has n_layers {args.n_layers}")
        if expert is not None and expert >= args.n_routed_experts:
            raise PlanError(f"{name}: expert {expert}, but the config has n_routed_experts {args.n_routed_experts}")
        if pattern in _EXCLUDED_PATTERNS:
            return TensorClass(EXCLUDED)
        if pattern in _ENGRAM_ROWS:
            if layer not in args.engram_layer_ids:
                raise PlanError(f"{name}: an Engram row source of layer {layer}, not in {list(args.engram_layer_ids)}")
            return TensorClass(ENGRAM, layer=layer)
        if pattern in _CODED_ROWS:
            return TensorClass(CODED, layer=layer)
        if pattern.endswith(".scale"):
            return TensorClass(SCALE, dtype=checkpoint_dtype(name))
        if pattern not in _RULES:
            raise PlanError(f"{name}: no Device Pack class, Engram row source or exclusion of docs/formats.md")
        orientation, row_major = _RULES[pattern]
        groups = 1
        if pattern == _WO_A:
            groups, shape = args.o_groups, src.checkpoint.tensors[name].shape
            if len(shape) == 2 and shape[0] % groups:
                raise PlanError(f"{name}: o_groups {groups} does not divide its {shape[0]} rows")
        return TensorClass(PACK, orientation, row_major, groups, layer, checkpoint_dtype(name))

    def check_classes(self, src: Sources, classes: Mapping[str, TensorClass]) -> None:
        """Every expert matrix of every layer is in the checkpoint."""
        args, experts = src.args, set()
        for name, c in classes.items():
            if c.kind == CODED and name.endswith(".weight"):
                _, layer, expert, w = _split(name)
                experts.add((layer, expert, _W_ORDER[w]))
        want = {(layer, e, w) for layer in range(args.n_layers) for e in range(args.n_routed_experts) for w in range(3)}
        if missing := sorted(want - experts):
            layer, e, w = missing[0]
            name = f"layers.{layer}.ffn.experts.{e}.{list(_W_ORDER)[w]}.weight"
            raise PlanError(f"{name}: missing, with {len(missing)} expert matrices in all")

    def stored(self, src: Sources, entry: Entry) -> None:
        return None  # every Pack tensor is its checkpoint tensor

    def tokenizer_keys(self, src: Sources) -> list[tuple]:
        return []  # the tokenizer is ISTA shard 1's

    def coded_tensors(self, src: Sources) -> list[dict]:
        args = src.args
        file_index = {f: i for i, f in enumerate(src.checkpoint.files)}
        return [
            _coded_spec(src.checkpoint, file_index, f"layers.{layer}.ffn.experts.{e}.{w}.weight")
            for layer in range(args.n_layers)
            for e in range(args.n_routed_experts)
            for w in _W_ORDER
        ]

    def expert_pages(
        self, src: Sources, entry: Entry, form: str, budget: int = coded.CHUNK_BUDGET
    ) -> Iterable[np.ndarray]:
        """The checkpoint's FP4 codes and E8M0 scales, in bands of whole tile rows, as MXFP4 pages. A scale byte
        outside S_MIN..S_MAX fails here, before the first band."""
        if form != "mxfp4":
            raise ValueError(f"{entry.name}: DeepSeek's experts have the mxfp4 form only, not {form}")
        checkpoint = src.checkpoint
        weight, scale = entry.sources
        n, k = entry.shape
        scales = checkpoint.read(scale)  # whole: 368,640 B on the real model
        coded.check_scale_range(entry.name, scales)
        band = min(n, max(32, budget // (k // 2) // 32 * 32))
        bands = (range(row, min(row + band, n)) for row in range(0, n, band))
        return (coded.pages(checkpoint.read(weight, rows=r), scales[r.start : r.stop], entry.name) for r in bands)

    def coded_quant(self, src: Sources, form: str) -> str:
        return "checkpoint"  # the checkpoint's own FP4 codes; never written while its Coded Pack is version 1

    def engram_plan(self, src: Sources) -> EngramPlan:
        specs, files = engram.engram_specs(src.checkpoint, src.args, src.ista)
        return EngramPlan(specs, files, engram.model_kvs(src.args, src.ista))

    def engram_check(self, plan: Plan, src: Sources) -> None:
        engram.check_keys(plan, src)
        engram.hash_tables(src.checkpoint, src.ista)

    def engram_tensor(self, src: Sources, name: str) -> bytes:
        return engram.hash_tables(src.checkpoint, src.ista)[name]

    def copies(self, src: Sources, profile: Path | str | None) -> tuple[Copy, ...]:
        """The 4 ISTA shards, then the Usage Profile (None: the committed data/usage-profile/usage-profile.shipped)."""
        path = Path(profile) if profile is not None else _default_profile()
        if not path.is_file():
            raise PlanError(f"{path}: no Usage Profile file to copy as {PROFILE_FILE}")
        shards = [Copy(name, src.ista.dir / name, size) for name, size, _ in src.ista.stat()]
        return (*shards, Copy(PROFILE_FILE, path, path.stat().st_size))

    def finish(self, model_dir: Path, jobs: int):
        return host.host_pack(model_dir, jobs)


def _coded_spec(checkpoint: Checkpoint, file_index: dict[str, int], name: str) -> dict:
    """One expert matrix's fields but index and offset; PlanError names what does not fit § Page layout."""
    weight, scale = name, name.removesuffix(".weight") + ".scale"
    for t in (weight, scale):
        if t not in checkpoint.tensors:
            raise PlanError(f"{t}: missing in the checkpoint")
    w, s = checkpoint.tensors[weight], checkpoint.tensors[scale]
    if w.dtype != "I8" or len(w.shape) != 2:
        raise PlanError(f"{weight}: {w.dtype} {list(w.shape)}, expected I8 [N, K/2]")
    n, k = w.shape[0], 2 * w.shape[1]
    if s.dtype != "F8_E8M0" or list(s.shape) != [n, k // 32]:
        raise PlanError(f"{scale}: {s.dtype} {list(s.shape)}, expected F8_E8M0 {[n, k // 32]}")
    if s.file != w.file:
        raise PlanError(f"{scale}: in {s.file}, but its weight {weight} is in {w.file}")
    return {"name": name, "shape": (n, k), "sources": (weight, scale), "source_file": file_index[w.file]}


RULES = DeepSeekRules()
