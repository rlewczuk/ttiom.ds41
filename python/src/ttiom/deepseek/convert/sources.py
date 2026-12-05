# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's sources beyond the checkpoint: ISTA's 4 IQ2_XS shards (GGUF), indexed from their headers alone, the
hyperparameters (ModelArgs from inference/config.json), and the Sources the rules plan from."""

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType

from ttiom.convert import gguf as ttgguf
from ttiom.convert.sources import Checkpoint, SourceError, _pread, _stat
from ttiom.ref.ista import N_SHARDS, shard_files
from ttiom.ref.weights import ModelArgs, config

INFERENCE_CONFIG = "inference/config.json"
# The checkpoint's files besides the shards that the plan hash covers (ModelRules.metadata).
METADATA = (Checkpoint.INDEX, "config.json", INFERENCE_CONFIG, "tokenizer.json")
MODEL_NAME = "DeepSeek-V4.1-Flash-1017"
SHARDS = 4


def shard_name(i: int) -> str:
    """ISTA shard i's file name in the Model Directory (0-based)."""
    return f"{MODEL_NAME}-GSQ-RCO-IQ2_XS-0000{i + 1}-of-0000{SHARDS}.gguf"


class IstaTensor(NamedTuple):
    shard: int  # 0-3
    type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order, ne0 first
    offset: int  # absolute, in the shard (gguf-py's ReaderTensor.data_offset)
    nbytes: int


class KV(NamedTuple):
    type: GGUFValueType
    value: Any
    sub_type: GGUFValueType | None  # the element type of an ARRAY


_SPLIT_KEYS = ("split.no", "split.count", "split.tensors.count")
_MATRICES = ("gate", "up", "down")
# Shard 1's keys the Host Pack copies (docs/formats.md § Host Pack, Keys) and its shape.
_KEYS = (
    "deepseek41.block_count",
    "deepseek41.expert_count",
    "deepseek41.embedding_length",
    "deepseek41.expert_feed_forward_length",
    "deepseek41.expert_used_count",
    "deepseek41.swiglu_clamp_exp",
)


class Ista:
    """ISTA's 4 IQ2_XS shards in `dir` by their GGUF headers, each parsed once with GGUFReader, which is then
    dropped: only plain values are kept, so no mapping outlives the constructor. Other builds in `dir` are ignored."""

    BUILD = "IQ2_XS"

    def __init__(self, dir: Path | str):
        self.dir = Path(dir)
        self.files: list[str] = shard_files(self.BUILD)
        self.tensors: dict[str, IstaTensor] = {}
        self.engram_keys: dict[str, KV] = {}
        self.keys: dict[str, Any] = {}  # shard 1's _KEYS, plain values (the Host Pack's keys)
        self._data_offsets: list[int] = []
        counts = []
        for shard, file in enumerate(self.files):
            path = self.dir / file
            if not path.is_file():
                raise SourceError(f"{file}: missing in {self.dir}")
            try:
                reader = GGUFReader(path)
            except (OSError, ValueError) as e:
                raise SourceError(f"{file}: no readable GGUF header: {e}") from e
            split = {}
            for key in _SPLIT_KEYS:
                if key not in reader.fields:
                    raise SourceError(f"{file}: no {key}")
                split[key] = int(reader.fields[key].contents())
            if split["split.count"] != N_SHARDS:
                raise SourceError(f"{file}: split.count {split['split.count']}, expected {N_SHARDS}")
            if split["split.no"] != shard:
                raise SourceError(f"{file}: split.no {split['split.no']}, expected {shard}")
            counts.append(split["split.tensors.count"])
            for t in reader.tensors:
                if t.name in self.tensors:
                    raise SourceError(f"{file}: {t.name} is also in {self.files[self.tensors[t.name].shard]}")
                ne = tuple(int(x) for x in t.shape)
                info = IstaTensor(
                    shard, GGMLQuantizationType(int(t.tensor_type)), ne, int(t.data_offset), int(t.n_bytes)
                )
                self.tensors[t.name] = info
            if shard == 0:
                for key in _KEYS:
                    if (field := reader.fields.get(key)) is not None:
                        self.keys[key] = field.contents()
                for key, field in reader.fields.items():
                    if key.startswith("deepseek41.engram"):
                        vtype = GGUFValueType(int(field.types[0]))
                        sub = GGUFValueType(int(field.types[1])) if vtype == GGUFValueType.ARRAY else None
                        self.engram_keys[key] = KV(vtype, field.contents(), sub)
            self._data_offsets.append(int(reader.data_offset))
            del reader
        if len(set(counts)) != 1:
            raise SourceError(f"{self.dir}: split.tensors.count differs between the shards: {counts}")
        self.tensor_count: int = counts[0]
        if len(self.tensors) != self.tensor_count:
            raise SourceError(f"{self.dir}: {len(self.tensors)} tensors, split.tensors.count {self.tensor_count}")

    def expert_type(self, layer: int, matrix: str) -> GGMLQuantizationType:
        """The type of blk.{layer}.ffn_{matrix}_exps.weight; KeyError if there is none."""
        if matrix not in _MATRICES:
            raise KeyError(f"{matrix}: no expert matrix, expected one of {_MATRICES}")
        return self.tensors[f"blk.{layer}.ffn_{matrix}_exps.weight"].type

    def key(self, name: str):
        """Shard 1's value of `name` (one of _KEYS), as gguf-py's contents() gives it; SourceError if it has none."""
        if name not in self.keys:
            raise SourceError(f"{self.files[0]}: no key {name}")
        return self.keys[name]

    def header_bytes(self, shard: int) -> bytes:
        """Bytes [0, data offset) of the shard."""
        return _pread(self.dir / self.files[shard], 0, self._data_offsets[shard], "header").tobytes()

    def engram_tensor(self, name: str) -> tuple[GGMLQuantizationType, tuple[int, ...], bytes]:
        """(type, ne, payload) of one of shard 1's engram_* tensors."""
        info = self.tensors.get(name) if name.startswith("engram_") else None
        if info is None or info.shard != 0:
            raise KeyError(f"{name}: no engram_* tensor of {self.files[0]}")
        return info.type, info.ne, _pread(self.dir / self.files[0], info.offset, info.nbytes, name).tobytes()

    def stat(self) -> list[tuple[str, int, int]]:
        """(name, size, mtime_ns) of the 4 shards."""
        return _stat(self.dir, self.files)


@dataclasses.dataclass(frozen=True)
class Sources:
    """What DeepSeek's rules plan from: the checkpoint, its hyperparameters, inference/config.json's text and the
    ISTA shards."""

    checkpoint: Checkpoint
    args: ModelArgs
    config_inference: str
    ista: Ista

    @property
    def shape(self) -> dict:
        a = self.args
        return {
            "layers": a.n_layers,
            "experts": a.n_routed_experts,
            "hidden": a.dim,
            "intermediate": a.moe_inter_dim,
            "ista_tensors": self.ista.tensor_count,
        }

    def hashed(self) -> dict:
        """ISTA's shards (names, sizes, mtimes) and headers, as the plan hash covers them."""
        ista = self.ista
        return {
            "sources": {"ista": ista.stat()},
            "ista_headers": [ttgguf.cs_hex(ista.header_bytes(i)) for i in range(len(ista.files))],
        }


def open_sources(checkpoint: Checkpoint, dirs: Mapping[str, Path | str]) -> Sources:
    """DeepSeek's Sources of `checkpoint` and the ISTA directory dirs["ista"]."""
    if "ista" not in dirs:
        raise SourceError(f"{checkpoint.dir}: DeepSeek's sources need the ISTA directory (--ista-dir, $TTIOM_ISTA_DIR)")
    return Sources(checkpoint, config(checkpoint.dir), checkpoint.text(INFERENCE_CONFIG), Ista(dirs["ista"]))


def load(checkpoint_dir: Path | str, ista_dir: Path | str) -> Sources:
    """DeepSeek's Sources of the checkpoint directory and the ISTA directory."""
    return open_sources(Checkpoint(checkpoint_dir, METADATA), {"ista": ista_dir})
