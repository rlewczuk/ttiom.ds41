# SPDX-License-Identifier: Apache-2.0
"""What a Model gives the shared converter (docs/MODELS.md § 6.4): its Model Directory's files, where each checkpoint
tensor goes, its stored keys and its extra sources. build, verify and the planners take every Model fact from one
ModelRules object, found by the registry; no other module of ttiom.convert names a Model."""

import dataclasses
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np

    from ttiom.convert.plan import Copy, Entry, Format, Orientation, Plan, RowLayout
    from ttiom.convert.sources import Checkpoint
    from ttiom.convert.step import Summary
    from ttiom.convert.verify import ModelShape


@dataclasses.dataclass(frozen=True)
class FileRole:
    """One file of the Model Directory, in manifest order: its manifest role, format and the major version this
    reader knows."""

    name: str
    role: str  # device-pack, engram, ista-shard, usage-profile, coded-pack, host-pack
    format: str
    major: int  # the newest major this reader knows
    header_bytes: int  # 0: the checksum covers the file
    minor: int = 0  # a copy's manifest version; a GGUF's comes from its header keys
    optional: bool = False  # a directory may lack it (DeepSeek's Host Pack)
    oldest: int | None = None  # the oldest major this reader knows; None: major only

    @property
    def majors(self) -> tuple[int, int]:
        return (self.major if self.oldest is None else self.oldest, self.major)


@dataclasses.dataclass(frozen=True)
class TensorClass:
    """One checkpoint tensor's destination."""

    kind: str  # pack, scale (folded into its .weight's pack entry), part, coded, engram, excluded
    orientation: "Orientation | None" = None  # pack: nk or kn
    row_major: bool = False  # pack: the embedding
    groups: int = 1  # pack: the stored matrices B the rows split into
    layer: int | None = None  # pack: the Device Pack orders layer tensors by (layer, name); None: rules.pack_tail
    dtype: str | None = None  # pack, scale, part: the checkpoint dtype it must have
    format: "Format | None" = None  # pack: the stored format; None: the checkpoint dtype's (bf16 or fp32)
    name: str | None = None  # pack: the stored name; None: the checkpoint name
    # pack: the HF-layout shape [B·N, K] (or [n]) of the values ModelRules.stored gives; None: the checkpoint's
    shape: tuple[int, ...] | None = None
    into: str | None = None  # part: the checkpoint name of the Pack tensor it is stored in (after its weight)


PACK, SCALE, PART, CODED, ENGRAM, EXCLUDED = "pack", "scale", "part", "coded", "engram", "excluded"


@dataclasses.dataclass(frozen=True)
class EngramPlan:
    """The Model's Engram File: its entries' fields but index and offset (docs/formats.md § Engram File), in file
    order, the source.files they index, its model keys (after the version and converter keys) and its row layout
    (None: version 1, whose rows are the sources' columns joined; else version 2, each row encoded from the row
    tables' sources concatenated along dim 0)."""

    specs: list[dict]
    files: list[str]
    model_kvs: list[tuple]
    layout: "RowLayout | None" = None


class Sources(Protocol):
    """A Model's opened sources: the checkpoint and what else its rules read."""

    checkpoint: "Checkpoint"

    @property
    def shape(self) -> dict:
        """The plan's shape: at least layers and experts (the expert.* keys), as verify's ModelShape fields."""

    def hashed(self) -> dict:
        """The Model's entries of the plan hash beyond the checkpoint and the profile; a "sources" dict merges into
        the hash's sources."""


class ModelRules(Protocol):
    model_type: str  # config.json's model_type
    manifest_name: str  # manifest.json's model and every file's general.name
    files: tuple[FileRole, ...]  # the Model Directory's files in manifest order, required or optional
    config_keys: dict[str, str]  # Pack key (after the arch) -> the checkpoint file stored verbatim, in key order
    source_dirs: dict[str, str]  # extra source directory -> its environment variable; build's --<name>-dir
    commands: tuple[ModuleType, ...]  # the Model's own ttiom-convert subcommands
    shape: "ModelShape"  # the real model's dimensions, verify's default
    profile_k: int  # Routed Experts per token: the shipped Usage Profile's k (ttiom-convert usage-profile checks it)
    metadata: tuple[str, ...]  # the checkpoint's files besides the shards the plan hash covers, the index first
    pack_tail: tuple[str, ...]  # the Device Pack's tensors after the layers, in file order
    restart_files: tuple[str, ...]  # what build --restart deletes beyond build's own outputs

    def open(self, checkpoint: "Checkpoint", dirs: Mapping[str, Path]) -> Sources: ...

    def classify(self, src: Sources, name: str) -> TensorClass:
        """Every checkpoint tensor to one class, or PlanError."""

    def check_classes(self, src: Sources, classes: Mapping[str, TensorClass]) -> None:
        """PlanError for what no single tensor shows (e.g. a missing expert matrix)."""

    def stored(self, src: Sources, entry: "Entry") -> "np.ndarray | None":
        """A Pack entry's values when the rules transform its sources: fp32 [B·N, K] (or [n]) in HF's layout, the
        class's shape, before the orientation; None: the entry's first source as it is, streamed."""

    def tokenizer_keys(self, src: Sources) -> list[tuple]: ...

    def coded_tensors(self, src: Sources) -> list[dict]:
        """The Coded Pack's matrices in file order: name, shape (N, K), sources, source_file."""

    def expert_pages(self, src: Sources, entry: "Entry", form: str, budget: int) -> "Iterable[np.ndarray]":
        """One Coded Pack matrix's pages of `form`, in bands of whole tile rows; its checks run before the first."""

    def coded_quant(self, src: Sources, form: str) -> str:
        """A version-2 Coded Pack's ttiom-coded.quant of `form`: how its pages were quantized, and from what."""

    def engram_plan(self, src: Sources) -> EngramPlan:
        """The Engram File's plan; called only when `files` lists the engram role."""

    def engram_check(self, plan: "Plan", src: Sources) -> None:
        """The checks before the Engram File's first byte is written."""

    def engram_tensor(self, src: Sources, name: str) -> bytes:
        """A non-row Engram File tensor's payload."""

    def copies(self, src: Sources, profile: Path | None) -> "tuple[Copy, ...]": ...

    def finish(self, model_dir: Path, jobs: int) -> "Summary | None":
        """After the manifest is installed: the Model's last step (DeepSeek: host-pack)."""
