# SPDX-License-Identifier: Apache-2.0
"""Tests for the portable MXFP4 GGUF planner and sharder."""

import gguf
import pytest

from ttiom.convert import gguf as tg
from ttiom.convert import plan
from ttiom.deepseek.convert.rules import TensorSpec

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


def test_make_plan_single_file_omits_split_keys(mini_checkpoint, tmp_path):
    out = tmp_path / "mini.gguf"
    p = plan.make_plan(mini_checkpoint, out, split_max_size=0)
    assert len(p.shards) == 1
    shard = p.shards[0]
    assert shard.path == out
    keys = [kv[0] for kv in shard.kvs]
    assert "general.architecture" in keys
    assert not any(k.startswith("split.") for k in keys)
    assert shard.data_offset % tg.ALIGNMENT == 0
    assert all(t.offset % tg.ALIGNMENT == 0 for t in shard.tensors)
    assert shard.file_size >= shard.data_offset


def test_make_plan_small_cap_creates_multi_shard_with_split_keys(mini_checkpoint, tmp_path):
    out = tmp_path / "mini.gguf"
    # Small cap (~512 KiB) forces multiple shards on the mini checkpoint
    p = plan.make_plan(mini_checkpoint, out, split_max_size=512 << 10)
    assert len(p.shards) > 1
    total_tensors = sum(len(s.tensors) for s in p.shards)
    expected_paths = tg.shard_paths(out, len(p.shards))
    for i, shard in enumerate(p.shards):
        assert shard.index == i
        assert shard.path == expected_paths[i]
        kv_map = {kv[0]: kv for kv in shard.kvs}
        assert kv_map["split.no"] == ("split.no", VT.UINT16, i)
        assert kv_map["split.count"] == ("split.count", VT.UINT16, len(p.shards))
        assert kv_map["split.tensors.count"] == ("split.tensors.count", VT.INT32, total_tensors)
        if i == 0:
            assert "general.architecture" in kv_map
            assert any(k.startswith("deepseek41.") for k in kv_map)
            assert any(k.startswith("tokenizer.ggml.") for k in kv_map)
        else:
            assert set(kv_map) == {"split.no", "split.count", "split.tensors.count"}


def test_make_plan_default_cap_on_mini_is_single_shard(mini_checkpoint, tmp_path):
    out = tmp_path / "mini.gguf"
    p = plan.make_plan(mini_checkpoint, out)
    assert p.split_max_size == plan.DEFAULT_SPLIT_MAX_SIZE == (128 << 30)
    assert len(p.shards) == 1
    assert p.shards[0].path == out


def test_assign_shards_oversized_tensor_placed_whole_in_own_shard():
    specs = [
        TensorSpec("a", "dense", QT.F32, (1024,), 4096),
        TensorSpec("huge", "engram_embed", QT.I8, (264, 1000), 264_000),
        TensorSpec("b", "dense", QT.F32, (1024,), 4096),
    ]
    shards = plan.assign_shards(specs, split_max_size=65_536)
    assert [[s.name for s in sh] for sh in shards] == [["a"], ["huge"], ["b"]]


def test_assign_shards_128gib_default_on_synthetic_deepseek_scale():
    gib = 1 << 30
    specs = [
        TensorSpec("dense_all", "dense", QT.BF16, (5120, 1024), 10 * gib),
        *[
            TensorSpec(f"blk.{i}.ffn_gate_exps.weight", "mxfp4_exps", QT.MXFP4, (5120, 2304, 384), 80 * gib)
            for i in range(3)
        ],
        TensorSpec("blk.1.engram_embed.weight", "engram_embed", QT.I8, (264, 1), 101 * gib),
        TensorSpec("blk.14.engram_embed.weight", "engram_embed", QT.I8, (264, 1), 101 * gib),
    ]
    shards = plan.assign_shards(specs, split_max_size=plan.DEFAULT_SPLIT_MAX_SIZE)
    assert [[s.name for s in sh] for sh in shards] == [
        ["dense_all", "blk.0.ffn_gate_exps.weight"],
        ["blk.1.ffn_gate_exps.weight"],
        ["blk.2.ffn_gate_exps.weight"],
        ["blk.1.engram_embed.weight"],
        ["blk.14.engram_embed.weight"],
    ]


def test_make_plan_is_deterministic_and_hash_changes_with_cap(mini_checkpoint, tmp_path):
    out = tmp_path / "mini.gguf"
    p1 = plan.make_plan(mini_checkpoint, out, split_max_size=0)
    p2 = plan.make_plan(mini_checkpoint, out, split_max_size=0)
    p3 = plan.make_plan(mini_checkpoint, out, split_max_size=512 << 10)
    assert p1.plan_hash == p2.plan_hash
    assert p1.plan_hash != p3.plan_hash


def test_assign_shards_rejects_negative_cap():
    with pytest.raises(plan.PlanError):
        plan.assign_shards([], split_max_size=-1)
