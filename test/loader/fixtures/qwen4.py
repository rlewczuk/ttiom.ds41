# SPDX-License-Identifier: Apache-2.0
"""The mini Qwen Model Directory, written by the real converter (ttiom-convert build, --jobs 1) from
ttiom.qwen4.convert.testing's mini checkpoint, for ModelDir::open with Qwen's rules' roles and the bfp8_b upload's
device test.

Writes OUT/qwen4-model/ (manifest.json, device-pack.gguf: version 3.0 at QUANT-FORMATS' mix), OUT/qwen4-model-bf16/
(the same with --dense-bf16: version 2.0, every tensor bf16) and
OUT/qwen4-bfp8.f32, the fp32 decode (ttiom.convert.tiles.from_bfp8) of one bfp8_b tensor's stored [R, C]; the
manifest's created time is fixed, so two runs give the same bytes. record["qwen4"] names them.
"""

import argparse
import json
import shutil
from pathlib import Path

import gguf
import numpy as np
from ttiom.convert import build, tiles
from ttiom.qwen4.convert import testing

BFP8_TENSOR = "layers.0.mlp.shared_expert.gate_proj.weight"  # kn [64, 64] at the mini shape: 4 tiles of 1,088 B
CREATED = "2026-01-01T00:00:00Z"


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    checkpoint, model = out / "qwen4-checkpoint", out / "qwen4-model"
    testing.write_mini_checkpoint(checkpoint)
    for d, dense_bf16 in ((model, False), (out / "qwen4-model-bf16", True)):
        with testing.pinned(checkpoint):
            build.build(checkpoint, d, 1, False, dense_bf16=dense_bf16)
        (d / ".ttiom-convert.journal").unlink()
        manifest = json.loads((d / "manifest.json").read_text())
        manifest["created"] = CREATED
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(checkpoint)

    t = next(x for x in gguf.GGUFReader(model / "device-pack.gguf").tensors if x.name == BFP8_TENSOR)
    s = testing.DEFAULT_SHAPE
    rows, cols = s.hidden, s.intermediate  # stored kn: [K, N]
    values = tiles.from_tiles(tiles.from_bfp8(np.asarray(t.data).reshape(-1)), (rows, cols))[0]
    (out / "qwen4-bfp8.f32").write_bytes(values.astype("<f4").tobytes())
    record["qwen4"] = {
        "dir": "qwen4-model",
        "dense_bf16_dir": "qwen4-model-bf16",
        "shape": {"layers": s.layers, "experts": s.experts, "hidden": s.hidden, "intermediate": s.intermediate},
        "bfp8": {"tensor": BFP8_TENSOR, "decode": "qwen4-bfp8.f32", "rows": rows, "cols": cols},
    }
