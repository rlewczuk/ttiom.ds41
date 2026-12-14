# SPDX-License-Identifier: Apache-2.0
"""Deterministic planner and sharder for portable MXFP4 GGUF v3 output."""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from gguf import GGUFValueType

from ttiom.convert import gguf as tg
from ttiom.convert.sources import Checkpoint
from ttiom.deepseek.convert import rules
from ttiom.deepseek.convert.rules import TensorSpec
from ttiom.ref.weights import ModelArgs, config

DEFAULT_SPLIT_MAX_SIZE = 128 << 30  # 128 GiB
VT = GGUFValueType


class PlanError(ValueError):
    """The checkpoint or sharding configuration cannot produce a valid portable GGUF plan."""


@dataclasses.dataclass(frozen=True)
class PlannedTensor:
    """A tensor assigned to a specific shard and aligned byte offset."""

    spec: TensorSpec
    shard: int
    index: int
    offset: int


@dataclasses.dataclass(frozen=True)
class ShardPlan:
    """One output GGUF shard with its KVs, aligned tensors, and exact file size."""

    index: int
    path: Path
    kvs: list[tuple]
    tensors: list[PlannedTensor]
    data_offset: int
    file_size: int


@dataclasses.dataclass(frozen=True)
class PortablePlan:
    """Complete deterministic build plan for a portable MXFP4 GGUF (1 or more shards)."""

    checkpoint_dir: Path
    output: Path
    split_max_size: int
    plan_hash: str
    args: ModelArgs
    shards: list[ShardPlan]

    @property
    def total_tensors(self) -> int:
        return sum(len(s.tensors) for s in self.shards)


def _align_up(n: int, alignment: int = tg.ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


def assign_shards(
    specs: Sequence[TensorSpec],
    split_max_size: int,
    alignment: int = tg.ALIGNMENT,
) -> list[list[TensorSpec]]:
    """Partition tensors into shards without exceeding `split_max_size` (0 = monolithic).

    Any single tensor whose aligned size exceeds `split_max_size` is placed whole in its own shard.
    """
    if split_max_size < 0:
        raise PlanError(f"split_max_size must be >= 0, got {split_max_size}")
    if split_max_size == 0 or not specs:
        return [list(specs)]

    shards: list[list[TensorSpec]] = []
    current: list[TensorSpec] = []
    current_bytes = 0
    for spec in specs:
        padded = _align_up(spec.nbytes, alignment)
        if current and current_bytes + padded > split_max_size:
            shards.append(current)
            current = [spec]
            current_bytes = padded
        else:
            current.append(spec)
            current_bytes += padded
    if current:
        shards.append(current)
    return shards


def make_plan(
    checkpoint_dir: Path | str,
    output: Path | str,
    split_max_size: int = DEFAULT_SPLIT_MAX_SIZE,
    alignment: int = tg.ALIGNMENT,
    *,
    checkpoint: Checkpoint | None = None,
) -> PortablePlan:
    """Inspect `checkpoint_dir` headers and build a deterministic PortablePlan."""
    ckpt_dir = Path(checkpoint_dir)
    out = Path(output)
    if split_max_size < 0:
        raise PlanError(f"split_max_size must be >= 0, got {split_max_size}")

    if checkpoint is None:
        metadata_files = list(rules.CHECKPOINT_METADATA)
        if (ckpt_dir / "tokenizer_config.json").is_file():
            metadata_files.append("tokenizer_config.json")
        checkpoint = Checkpoint(ckpt_dir, metadata=tuple(metadata_files))
    args = config(ckpt_dir)
    try:
        specs = rules.tensor_specs(checkpoint, args)
        shard0_base_kvs = rules.metadata_kvs(ckpt_dir, args)
    except ValueError as err:
        raise PlanError(str(err)) from err

    grouped = assign_shards(specs, split_max_size, alignment=alignment)
    shard_count = len(grouped)
    paths = tg.shard_paths(out, shard_count)
    total_tensors = len(specs)

    shards: list[ShardPlan] = []
    for idx, (path, group) in enumerate(zip(paths, grouped, strict=True)):
        kvs: list[tuple] = list(shard0_base_kvs) if idx == 0 else []
        if shard_count > 1:
            kvs.extend(
                [
                    ("split.no", VT.UINT16, idx),
                    ("split.count", VT.UINT16, shard_count),
                    ("split.tensors.count", VT.INT32, total_tensors),
                ]
            )
        header_tensors = [(s.name, s.ggml_type, s.ne, s.nbytes) for s in group]
        data_offset, offsets, file_size = tg.portable_layout(kvs, header_tensors, alignment=alignment)
        planned = [
            PlannedTensor(spec=s, shard=idx, index=t_idx, offset=off)
            for t_idx, (s, off) in enumerate(zip(group, offsets, strict=True))
        ]
        shards.append(
            ShardPlan(
                index=idx,
                path=path,
                kvs=kvs,
                tensors=planned,
                data_offset=data_offset,
                file_size=file_size,
            )
        )

    plan_key = {
        "version": 1,
        "split_max_size": split_max_size,
        "alignment": alignment,
        "stat": checkpoint.stat(),
        "shards": [
            {
                "name": s.path.name,
                "tensors": [(t.spec.name, int(t.spec.ggml_type), list(t.spec.ne), t.offset) for t in s.tensors],
            }
            for s in shards
        ],
    }
    plan_hash = tg.cs_hex(json.dumps(plan_key, sort_keys=True).encode("utf-8"))
    return PortablePlan(
        checkpoint_dir=ckpt_dir,
        output=out,
        split_max_size=split_max_size,
        plan_hash=plan_hash,
        args=args,
        shards=shards,
    )
