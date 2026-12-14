# SPDX-License-Identifier: Apache-2.0
"""Data classes for converter rules: Model Directory file roles, tensor destinations, and Engram File plans."""

import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ttiom.convert.plan import Format, Orientation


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

    kind: str  # pack, scale (folded into its .weight's pack entry), coded, engram, excluded
    orientation: "Orientation | None" = None  # pack: nk or kn
    row_major: bool = False  # pack: the embedding
    groups: int = 1  # pack: the stored matrices B the rows split into
    layer: int | None = None  # pack: the Device Pack orders layer tensors by (layer, name); None: rules.pack_tail
    dtype: str | None = None  # pack, scale: the checkpoint dtype it must have
    format: "Format | None" = None  # pack: the stored format; None: the checkpoint dtype's (bf16 or fp32)
    name: str | None = None  # pack: the stored name; None: the checkpoint name


PACK, SCALE, CODED, ENGRAM, EXCLUDED = "pack", "scale", "coded", "engram", "excluded"


@dataclasses.dataclass(frozen=True)
class EngramPlan:
    """The Model's Engram File: its entries' fields but index and offset (docs/formats.md § Engram File), in file
    order, the source.files they index, and its model keys (after the version and converter keys)."""

    specs: list[dict]
    files: list[str]
    model_kvs: list[tuple]
