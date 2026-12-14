# SPDX-License-Identifier: Apache-2.0
"""Tests for the portable MXFP4 GGUF v3 verifier (single-file, multi-shard, and corruption checks)."""

import struct

import gguf
import pytest

from ttiom.convert import build, cli, verify
from ttiom.convert import gguf as tg
from ttiom.deepseek.convert import testing

QT = gguf.GGMLQuantizationType
VT = gguf.GGUFValueType


@pytest.fixture(scope="module")
def built_ggufs(cached_dir, tmp_path_factory):
    ckpt = cached_dir("tiny_checkpoint", testing.write_tiny_checkpoint)
    root = tmp_path_factory.mktemp("verify_ggufs")
    single = root / "single.gguf"
    build.build(ckpt, single, split_max_size=0, jobs=2)
    multi_stem = root / "multi.gguf"
    shards = build.build(ckpt, multi_stem, split_max_size=128 << 10, jobs=2)
    return single, shards


def test_verify_passes_single_file_and_cli(built_ggufs):
    single, _ = built_ggufs
    summary = verify.verify(single)
    assert summary.shard_count == 1
    assert summary.tensor_count > 0
    assert cli.main(["verify", str(single)]) == 0


def test_verify_passes_multi_shard_from_any_shard(built_ggufs):
    _, shards = built_ggufs
    assert len(shards) > 1
    s0 = verify.verify(shards[0])
    s_last = verify.verify(shards[-1])
    assert s0.shard_count == len(shards)
    assert s_last.shard_count == len(shards)
    assert s0.tensor_count == s_last.tensor_count


def test_verify_rejects_missing_sibling_shard(built_ggufs, tmp_path):
    _, shards = built_ggufs
    # Copy only shard 0 into a fresh directory
    dst0 = tmp_path / shards[0].name
    dst0.write_bytes(shards[0].read_bytes())
    with pytest.raises(verify.VerifyError, match="missing shard"):
        verify.verify(dst0)


def _copy_and_patch(src, dst, tensor_name: str, rel_offset: int, patch: bytes):
    dst.write_bytes(src.read_bytes())
    r = gguf.GGUFReader(dst)
    t = next(t for t in r.tensors if t.name == tensor_name)
    pos = int(t.data_offset) + rel_offset
    with open(dst, "r+b") as f:
        f.seek(pos)
        f.write(patch)


def test_verify_rejects_bf16_nan_and_neg_zero(built_ggufs, tmp_path):
    single, _ = built_ggufs
    bad_nan = tmp_path / "bf16_nan.gguf"
    _copy_and_patch(single, bad_nan, "token_embd.weight", 0, struct.pack("<H", 0x7FC0))
    with pytest.raises(verify.VerifyError, match="non-finite"):
        verify.verify(bad_nan)

    bad_neg0 = tmp_path / "bf16_neg0.gguf"
    _copy_and_patch(single, bad_neg0, "token_embd.weight", 0, struct.pack("<H", 0x8000))
    with pytest.raises(verify.VerifyError, match="-0"):
        verify.verify(bad_neg0)


def test_verify_rejects_f32_nan_and_neg_zero(built_ggufs, tmp_path):
    single, _ = built_ggufs
    bad_nan = tmp_path / "f32_nan.gguf"
    _copy_and_patch(single, bad_nan, "output_norm.weight", 0, struct.pack("<I", 0x7FC00000))
    with pytest.raises(verify.VerifyError, match="non-finite"):
        verify.verify(bad_nan)

    bad_neg0 = tmp_path / "f32_neg0.gguf"
    _copy_and_patch(single, bad_neg0, "output_norm.weight", 0, struct.pack("<I", 0x80000000))
    with pytest.raises(verify.VerifyError, match="-0"):
        verify.verify(bad_neg0)


def test_verify_rejects_mxfp4_e8m0_nan_and_neg_zero_nibble(built_ggufs, tmp_path):
    single, _ = built_ggufs
    bad_scale = tmp_path / "mxfp4_scale_nan.gguf"
    # Byte 0 of block 0 is the E8M0 scale
    _copy_and_patch(single, bad_scale, "blk.0.ffn_gate_exps.weight", 0, b"\xff")
    with pytest.raises(verify.VerifyError, match="0xFF"):
        verify.verify(bad_scale)

    bad_nibble = tmp_path / "mxfp4_neg0_nibble.gguf"
    # Byte 1 of block 0 is packed nibbles; 0x08 has -0 in low nibble
    _copy_and_patch(single, bad_nibble, "blk.0.ffn_gate_exps.weight", 1, b"\x08")
    with pytest.raises(verify.VerifyError, match="-0"):
        verify.verify(bad_nibble)


def test_verify_rejects_forbidden_keys_and_bad_alignment(tmp_path):
    bad_key = tmp_path / "bad_key.gguf"
    tg.write_portable_header(
        bad_key,
        [("general.architecture", VT.STRING, "deepseek41"), ("ttiom-pack.version", VT.UINT32, 1)],
        [],
        alignment=4096,
    )
    with pytest.raises(verify.VerifyError, match="ttiom-pack.version"):
        verify.verify(bad_key)

    bad_align = tmp_path / "bad_align.gguf"
    tg.write_portable_header(
        bad_align,
        [("general.architecture", VT.STRING, "deepseek41")],
        [],
        alignment=64,
    )
    with pytest.raises(verify.VerifyError, match="general.alignment"):
        verify.verify(bad_align)


def test_verify_rejects_missing_or_wrong_shaped_dense_tensor(cached_dir, tmp_path):
    from ttiom.convert import plan

    ckpt = cached_dir("tiny_checkpoint", testing.write_tiny_checkpoint)
    p = plan.make_plan(ckpt, tmp_path / "ref.gguf", split_max_size=0)
    shard = p.shards[0]
    base_tensors = [(t.spec.name, t.spec.ggml_type, t.spec.ne, t.spec.nbytes) for t in shard.tensors]

    # 1. Missing unconditional per-layer dense tensor
    missing_path = tmp_path / "missing_dense.gguf"
    tg.write_portable_header(
        missing_path,
        shard.kvs,
        [t for t in base_tensors if t[0] != "blk.0.attn_q_a.weight"],
    )
    with pytest.raises(verify.VerifyError, match="blk.0.attn_q_a.weight"):
        verify.verify(missing_path, check_values=False)

    # 2. Wrong rank (3-D attn_output_a.weight)
    bad_shape_path = tmp_path / "bad_shape_dense.gguf"
    bad_shape_tensors = [
        (name, tt, (ne[0], ne[1] // 2, 2), nb) if name == "blk.0.attn_output_a.weight" else (name, tt, ne, nb)
        for name, tt, ne, nb in base_tensors
    ]
    tg.write_portable_header(bad_shape_path, shard.kvs, bad_shape_tensors)
    with pytest.raises(verify.VerifyError, match="blk.0.attn_output_a.weight"):
        verify.verify(bad_shape_path, check_values=False)

    # 3. Wrong dtype (BF16 norm instead of F32)
    bad_dtype_path = tmp_path / "bad_dtype_dense.gguf"
    bad_dtype_tensors = [
        (name, QT.BF16, ne, nb // 2) if name == "blk.0.attn_norm.weight" else (name, tt, ne, nb)
        for name, tt, ne, nb in base_tensors
    ]
    tg.write_portable_header(bad_dtype_path, shard.kvs, bad_dtype_tensors)
    with pytest.raises(verify.VerifyError, match="blk.0.attn_norm.weight"):
        verify.verify(bad_dtype_path, check_values=False)

    # 4. Missing conditional dense tensor (compressor gate on ratio > 1 layer)
    missing_cond_path = tmp_path / "missing_cond_dense.gguf"
    tg.write_portable_header(
        missing_cond_path,
        shard.kvs,
        [t for t in base_tensors if t[0] != "blk.1.attn_compressor_gate.weight"],
    )
    with pytest.raises(verify.VerifyError, match="blk.1.attn_compressor_gate.weight"):
        verify.verify(missing_cond_path, check_values=False)


def test_verify_checks_eof_and_engram_head_dim(tmp_path):
    from types import SimpleNamespace

    empty = tmp_path / "empty.gguf"
    empty.write_bytes(b"")

    bf16_tensor = SimpleNamespace(name="token_embd.weight", tensor_type=QT.BF16, n_bytes=16, data_offset=0)
    with pytest.raises(verify.VerifyError, match="EOF"):
        verify._check_tensor_values(empty, bf16_tensor, head_dim=256)

    engram_tensor = SimpleNamespace(name="blk.0.engram_embed.weight", tensor_type=QT.I8, n_bytes=264, data_offset=0)
    with pytest.raises(verify.VerifyError, match="engram_head_dim"):
        verify._check_tensor_values(empty, engram_tensor, head_dim=0)
