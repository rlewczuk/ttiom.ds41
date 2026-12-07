# SPDX-License-Identifier: Apache-2.0
"""The Coded Pack of DeepSeek's checkpoint (coded.py over DeepSeek's coded_tensors and expert_pages): the plan, and
one tensor written to a file. Expected bytes come from docs/formats.md § Coded Pack (its example 2, the region
formulas) and from the tests' own decoder (coded_decode.py), never from the packer."""

import os
import types

import numpy as np
import pytest
from gguf import GGMLQuantizationType

from ttiom.convert import coded, quant
from ttiom.convert.plan import PlanError
from ttiom.convert.sources import TensorInfo
from ttiom.deepseek.convert import sources
from ttiom.deepseek.convert.rules import RULES

from ...convert import coded_decode

D = 16_777_216
PAGE = 1088
CONV = "ttiom-convert 0.0.0+g0000000"


def _pad4096(n: int) -> int:
    return -(-n // 4096) * 4096


def _checkpoint(layers: int, experts: int, hidden: int, inter: int, drop=(), change=None) -> types.SimpleNamespace:
    files = [f"model-{i:05d}-of-00003.safetensors" for i in (1, 2, 3)]
    tensors = {}
    for layer in range(layers):
        for e in range(experts):
            for w in ("w1", "w3", "w2"):
                n, k = (hidden, inter) if w == "w2" else (inter, hidden)
                stem = f"layers.{layer}.ffn.experts.{e}.{w}"
                file = files[1 + layer % 2]
                tensors[f"{stem}.weight"] = TensorInfo(file, "I8", (n, k // 2), 0, n * k // 2)
                tensors[f"{stem}.scale"] = TensorInfo(file, "F8_E8M0", (n, k // 32), 0, n * k // 32)
    for name in drop:
        del tensors[name]
    if change:
        tensors.update(change)
    args = types.SimpleNamespace(n_layers=layers, n_routed_experts=experts)
    checkpoint = types.SimpleNamespace(files=files, tensors=tensors, text=lambda name: "{}")
    return types.SimpleNamespace(checkpoint=checkpoint, args=args, shape={"layers": layers, "experts": experts})


def test_the_mini_plan_follows_the_expert_region_formulas():
    # hidden 256, intermediate 256: P = 32 pages, 34,816 B, each padded to 36,864 (pad4096, § Expert regions)
    p = coded.make_plan(RULES, _checkpoint(2, 3, 256, 256), CONV)
    size = 256 * 256 // 2048 * PAGE
    assert size == 34_816
    names = [f"layers.{la}.ffn.experts.{e}.{w}.weight" for la in range(2) for e in range(3) for w in ("w1", "w3", "w2")]
    assert [e.name for e in p.entries] == names
    for i, e in enumerate(p.entries):
        assert (e.index, e.offset, e.bytes, e.ne) == (i, D + i * _pad4096(size), size, (PAGE, 32))
        assert e.ggml_type == GGMLQuantizationType.I8 and e.shape == (256, 256)
        assert e.sources == (e.name, e.name.removesuffix("weight") + "scale")
        assert e.source_file == 1 + (i // 9) % 2
    assert p.bytes == D + 18 * _pad4096(size)
    assert p.sources == ("model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors")


def test_the_real_plan_has_example_2s_offsets_and_size():
    p = coded.make_plan(RULES, _checkpoint(40, 384, 5120, 2304), CONV)
    assert len(p.entries) == 46_080
    last = p.entries[-3:]
    assert [e.name for e in last] == [f"layers.39.ffn.experts.383.{w}.weight" for w in ("w1", "w3", "w2")]
    assert [e.offset for e in last] == [288_775_806_976, 288_782_073_856, 288_788_340_736]
    assert {e.ne for e in p.entries} == {(PAGE, 5760)}
    assert [e.shape for e in last] == [(2304, 5120), (2304, 5120), (5120, 2304)]
    assert p.bytes == 288_794_607_616
    assert p.header < D  # the header with its filler fits D


def _name(w="w1", what="weight", layer=1, e=0):
    return f"layers.{layer}.ffn.experts.{e}.{w}.{what}"


@pytest.mark.parametrize(
    ("drop", "change", "match"),
    [
        ([_name()], None, rf"{_name()}: missing"),
        ([_name(what="scale")], None, rf"{_name(what='scale')}: missing"),
        ([], {_name(): TensorInfo("model-00002-of-00003.safetensors", "BF16", (256, 128), 0, 0)}, "expected I8"),
        ([], {_name(): TensorInfo("model-00002-of-00003.safetensors", "I8", (256,), 0, 0)}, "expected I8"),
        ([], {_name(what="scale"): TensorInfo("x", "F8_E8M0", (256, 4), 0, 0)}, r"expected F8_E8M0 \[256, 8\]"),
        ([], {_name(what="scale"): TensorInfo("x", "U8", (256, 8), 0, 0)}, "expected F8_E8M0"),
        (
            [],
            {
                _name(): TensorInfo("model-00003-of-00003.safetensors", "I8", (48, 128), 0, 0),
                _name(what="scale"): TensorInfo("model-00003-of-00003.safetensors", "F8_E8M0", (48, 8), 0, 0),
            },
            "N must be a multiple of 32",
        ),
        (
            [],
            {
                _name(): TensorInfo("model-00003-of-00003.safetensors", "I8", (256, 80), 0, 0),
                _name(what="scale"): TensorInfo("model-00003-of-00003.safetensors", "F8_E8M0", (256, 5), 0, 0),
            },
            "K of 64",
        ),
        ([], {_name(what="scale"): TensorInfo("x", "F8_E8M0", (256, 8), 0, 0)}, "but its weight"),
    ],
)
def test_a_matrix_the_pages_cannot_hold_fails_the_plan_naming_it(drop, change, match):
    with pytest.raises(PlanError, match=match):
        coded.make_plan(RULES, _checkpoint(2, 2, 256, 256, drop, change), CONV)


# One tensor written and read back, on the mini checkpoint.


@pytest.fixture(scope="module")
def mini(mini_checkpoint, mini_ista):
    src = sources.load(mini_checkpoint, mini_ista)
    return src, coded.make_plan(RULES, src, CONV)


def _written(tmp_path, entry, src, budget=coded.CHUNK_BUDGET) -> tuple[bytes, bytes]:
    """The tensor written into a sparse file of its end's size (no header): (its digest, its bytes)."""
    path = tmp_path / "t"
    path.write_bytes(b"")
    os.truncate(path, entry.offset + _pad4096(entry.bytes))
    digest = coded.write_tensor(path, entry, RULES, src, "mxfp4", budget)
    with open(path, "rb") as f:
        f.seek(entry.offset)
        return digest, f.read(entry.bytes)


def test_one_tensor_written_decodes_to_its_checkpoint_matrix(mini, tmp_path):
    from ttiom.convert.gguf import cs

    src, p = mini
    ckpt = src.checkpoint
    entry = p.entries[5]  # down of expert 1: [hidden, intermediate]
    digest, data = _written(tmp_path, entry, src)
    assert digest == cs(data)
    n, k = entry.shape
    weight, scale = (ckpt.read(s) for s in entry.sources)
    got = coded_decode.to_values(np.frombuffer(data, np.uint8), n, k)
    assert np.array_equal(got.view(np.uint32), coded_decode.plus_zero(quant.dequant_fp4(weight, scale)).view(np.uint32))
    # bands of one tile row give the same bytes
    assert _written(tmp_path, entry, src, budget=1) == (digest, data)
