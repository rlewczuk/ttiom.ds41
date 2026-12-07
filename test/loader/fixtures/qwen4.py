# SPDX-License-Identifier: Apache-2.0
"""The mini Qwen Model Directory, written by the real converter (ttiom-convert build, --jobs 1) from
ttiom.qwen4.convert.testing's mini checkpoint, for ModelDir::open with Qwen's rules' roles and the bfp8_b upload's
device test.

Writes OUT/qwen4-model/ (manifest.json, device-pack.gguf: version 3.0 at QUANT-FORMATS' mix, engram.gguf: version 2,
coded-pack.gguf: version 2, mxfp4 by M2 from synthetic expert statistics), OUT/qwen4-model-bf16/ (the same with
--dense-bf16: a version 2.0 Pack, every tensor bf16) and OUT/qwen4-bfp8.f32, the fp32 decode
(ttiom.convert.tiles.from_bfp8) of one bfp8_b tensor's stored [R, C]. The Engram File's expected rows, from the
checkpoint by ttiom.convert.rtn (FAKE-QUANT's encoder, then its decoder and .bfloat16()), are OUT/qwen4-engram.q8_0
(stored, 136 B a row) and OUT/qwen4-engram.bf16 (128 values a row). The manifest's created time and the converter string
are fixed, so two runs, at any commit, give the same bytes. record["qwen4"] names them.
"""

import argparse
import json
import shutil
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors.torch import load_file
from ttiom.convert import build, plan, rtn, tiles
from ttiom.qwen4.convert import testing

BFP8_TENSOR = "layers.0.mlp.shared_expert.gate_proj.weight"  # kn [64, 64] at the mini shape: 4 tiles of 1,088 B
CREATED = "2026-01-01T00:00:00Z"
CONVERTER = "ttiom-convert 0.0.0+gfixture"  # not the checkout's commit, which every header would carry


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    checkpoint, model = out / "qwen4-checkpoint", out / "qwen4-model"
    testing.write_mini_checkpoint(checkpoint)
    stats = testing.write_expert_stats(out / "qwen4-expert-stats")
    s = testing.DEFAULT_SHAPE
    layers = load_file(checkpoint / "model-00002-of-00002.safetensors")
    stem = f"{testing.PREFIX}layers.{s.engram_layer}.ple.ple_embedding.ngram_embedding.shard_"
    x = torch.cat([layers[f"{stem}{i}.weight"] for i in range(s.engram_shards)])
    stored = rtn.q8_0(x)
    (out / "qwen4-engram.q8_0").write_bytes(stored.numpy().tobytes())
    (out / "qwen4-engram.bf16").write_bytes(rtn.decode_q8_0(stored).bfloat16().view(torch.int16).numpy().tobytes())
    converter, plan.converter = plan.converter, lambda: CONVERTER
    try:
        for d, dense_bf16 in ((model, False), (out / "qwen4-model-bf16", True)):
            with testing.pinned(checkpoint):
                build.build(checkpoint, d, 1, False, dirs={"expert-stats": stats}, dense_bf16=dense_bf16)
            (d / ".ttiom-convert.journal").unlink()
            manifest = json.loads((d / "manifest.json").read_text())
            manifest["created"] = CREATED
            (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        plan.converter = converter
    shutil.rmtree(checkpoint)
    shutil.rmtree(stats)

    t = next(x for x in gguf.GGUFReader(model / "device-pack.gguf").tensors if x.name == BFP8_TENSOR)
    rows, cols = s.hidden, s.intermediate  # stored kn: [K, N]
    values = tiles.from_tiles(tiles.from_bfp8(np.asarray(t.data).reshape(-1)), (rows, cols))[0]
    (out / "qwen4-bfp8.f32").write_bytes(values.astype("<f4").tobytes())
    record["qwen4"] = {
        "dir": "qwen4-model",
        "dense_bf16_dir": "qwen4-model-bf16",
        "shape": {"layers": s.layers, "experts": s.experts, "hidden": s.hidden, "intermediate": s.intermediate},
        "bfp8": {"tensor": BFP8_TENSOR, "decode": "qwen4-bfp8.f32", "rows": rows, "cols": cols},
        "engram": {
            "layer": s.engram_layer,
            "rows": int(x.shape[0]),
            "stored": "qwen4-engram.q8_0",
            "bf16": "qwen4-engram.bf16",
            "padding_from": s.engram_prime * 16,  # the first row past the hash buckets
        },
    }
