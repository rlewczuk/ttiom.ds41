# SPDX-License-Identifier: Apache-2.0
"""moe_passes on a hand-written ops.csv: the counting arithmetic only.

The fixture: a DeepSeek-like run (config.json model deepseek: k 6) with --rows 64, 2 layers in chunk 0 and 1 layer in
chunk 1. Chunk 0, layer 0: one pass [2, 128] (gate, up, down), its zero fill, an embedding, 2 typecasts, the FFN
multiply, a k-plane add; layer 1: passes [4, 32] and [1, 64]. Chunk 1, layer 0: one pass [2, 64]. Rows of other
stages and modes are ignored. Every expected value is worked out by hand.
"""

import json
from pathlib import Path

import pytest

from ttiom.perf import moe_passes as mp

HEADER = "mode,segment,layer,layer_kind,idx,op,stage,cores,attrs,device_us,gap_us,share,chunk,host_us"


def mx(n, mg, k, out):
    return (
        f'"in 1x{n}x{mg}x{k} BFLOAT16 TILE DRAM/INTERLEAVED, 1x256x512x272 UINT32 ROW_MAJOR DRAM/INTERLEAVED; '
        f'out 1x{n}x{mg}x{out} BFLOAT16 TILE DRAM/INTERLEAVED"'
    )


def row(layer, idx, op, attrs, us, chunk=0, stage="moe_hot", mode="prefill"):
    return f"{mode},B_{layer},{layer},window,{idx},{op},{stage},110,{attrs},{us},0.5,0.0,{chunk},10.0"


def pass_rows(layer, start, n, mg, us, chunk=0):
    return [
        row(layer, start, "Mxfp4MatmulDeviceOperation", mx(n, mg, 2048, 512), us, chunk),
        row(layer, start + 1, "Mxfp4MatmulDeviceOperation", mx(n, mg, 2048, 512), us, chunk),
        row(layer, start + 2, "Mxfp4MatmulDeviceOperation", mx(n, mg, 512, 2048), us / 2, chunk),
    ]


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    lines = [HEADER]
    lines.append(row(0, 0, "UnaryDeviceOperation", '"in 1x1x384x2048 FLOAT32 TILE DRAM/INTERLEAVED"', 30.0))
    lines.append(row(0, 1, "EmbeddingsDeviceOperation", '"in 1x1x1x256 UINT32 ROW_MAJOR DRAM/INTERLEAVED"', 20.0))
    lines += pass_rows(0, 2, 2, 128, 100.0)
    lines.append(row(0, 5, "TypecastDeviceOperation", '"in 1x2x128x512 BFLOAT16 TILE DRAM/INTERLEAVED"', 4.0))
    lines.append(row(0, 6, "TypecastDeviceOperation", '"in 1x2x128x512 BFLOAT16 TILE DRAM/INTERLEAVED"', 4.0))
    lines.append(row(0, 7, "BinaryNgDeviceOperation", '"in 1x2x128x512 FLOAT32 TILE DRAM/INTERLEAVED"', 6.0))
    lines.append(row(0, 8, "BinaryNgDeviceOperation", '"in 1x1x64x2048 FLOAT32 TILE DRAM/INTERLEAVED"', 2.0))
    lines += pass_rows(1, 0, 4, 32, 60.0)
    lines += pass_rows(1, 3, 1, 64, 20.0)
    lines += pass_rows(0, 0, 2, 64, 40.0, chunk=1)
    # Not counted: another stage, decode rows.
    lines.append(
        row(0, 9, "MatmulDeviceOperation", '"in 1x1x64x2048 BFLOAT16 TILE DRAM/INTERLEAVED"', 50.0, stage="router")
    )
    lines.append(row(0, 0, "Mxfp4MatmulDeviceOperation", mx(8, 32, 2048, 512), 9.0, chunk="", mode="replay"))
    (tmp_path / "ops.csv").write_text("\n".join(lines) + "\n")
    (tmp_path / "config.json").write_text(json.dumps({"model": "deepseek", "chunks": 2}))
    return tmp_path


def test_passes_rows_and_shapes_per_chunk(run_dir):
    t = mp.tables(run_dir, rows=64)
    c0 = t.chunks[0]
    assert c0.layers == 2
    assert c0.passes == 3
    assert c0.passes_per_layer == pytest.approx(1.5)
    assert c0.padded_rows == 2 * 128 + 4 * 32 + 1 * 64  # 448
    assert c0.valid_rows == 6 * 64 * 2  # 768: k x rows x layers
    assert c0.padded_rows / c0.valid_rows == pytest.approx(448 / 768)
    assert c0.calls_per_shape == {(2, 128): 3, (4, 32): 3, (1, 64): 3}
    assert c0.mxfp4_ms == pytest.approx((250.0 + 150.0 + 50.0) / 1e3)
    c1 = t.chunks[1]
    assert (c1.layers, c1.passes, c1.padded_rows, c1.valid_rows) == (1, 1, 128, 384)
    assert t.shapes == {(2, 128), (4, 32), (1, 64), (2, 64)}


def test_glue_families_split_binary_ng_and_name_the_zero_fill(run_dir):
    glue = mp.tables(run_dir, rows=64).chunks[0].glue
    assert glue["BinaryNg multiply (FFN)"].calls == 1
    assert glue["BinaryNg multiply (FFN)"].ms == pytest.approx(0.006)
    assert glue["BinaryNg add (k planes)"].calls == 1
    assert glue["BinaryNg add (k planes)"].ms == pytest.approx(0.002)
    assert glue["Unary (yall zero fill)"].calls == 1
    assert glue["Typecast"].calls == 2
    assert glue["Typecast"].ms == pytest.approx(0.008)
    assert glue["Embeddings"].ms == pytest.approx(0.020)
    assert "Mxfp4Matmul" not in glue


def test_k_comes_from_the_model_or_the_option(run_dir):
    assert mp.tables(run_dir, rows=64, k=8).chunks[0].valid_rows == 8 * 64 * 2
    for bad in ("other_model", "unknown"):
        (run_dir / "config.json").write_text(json.dumps({"model": bad}))
        with pytest.raises(mp.MoePassesError):
            mp.tables(run_dir, rows=64)


def test_main_prints_one_chunk(run_dir, capsys):
    assert mp.main([str(run_dir), "--chunk", "1", "--rows", "64"]) == 0
    out = capsys.readouterr().out
    assert "chunk 1" in out
    assert "chunk 0" not in out
    assert "[2, 64]" in out
