# SPDX-License-Identifier: Apache-2.0
"""The mini Qwen Model Directory, written by the real converter (ttiom-convert build, --jobs 1) from
ttiom.qwen4.convert.testing's mini checkpoint, for ModelDir::open with Qwen's rules' roles and the bfp8_b upload's
device test.

Writes OUT/qwen4-model/ (manifest.json, device-pack.gguf: version 3.0 at QUANT-FORMATS' mix, engram.gguf: version 2,
coded-pack.gguf: version 2, mxfp4 by M2 from synthetic expert statistics; coded-pack-bfp8.gguf: version 2, bfp8_b,
added by ttiom-convert coded-pack-bfp8's code; manifest [1, 3]), OUT/qwen4-model-bf16/ (the same with --dense-bf16: a
version 2.0 Pack, every tensor bf16; no BFP8_b pack, the directory without one) and OUT/qwen4-bfp8.f32, the fp32 decode
(ttiom.convert.tiles.from_bfp8) of one bfp8_b tensor's stored [R, C]. OUT/qwen4-coded-bfp8-model.f32 is one BFP8_b
matrix's expected values, fp32 LE [N, K], from the checkpoint by ttiom.convert.rtn (bfp8, then decode_bfp8), never
through the pack writer: CODED_BFP8_TENSOR, an up matrix of a non-zero layer and expert, so a region offset error
shows. The Engram File's expected rows, from the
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
from safetensors import safe_open
from safetensors.torch import load_file
from ttiom.convert import build, coded_bfp8, plan, rtn, tiles
from ttiom.qwen4.convert import testing

BFP8_TENSOR = "layers.0.mlp.shared_expert.gate_proj.weight"  # kn [64, 64] at the mini shape: 4 tiles of 1,088 B
CODED_BFP8_TENSOR = "layers.3.ffn.experts.2.w3.weight"  # gate_up_proj[2, I:2I] of layer 3
CREATED = "2026-01-01T00:00:00Z"
CONVERTER = "ttiom-convert 0.0.0+gfixture"  # not the checkout's commit, which every header would carry


def write(args: argparse.Namespace, record: dict) -> None:
    out: Path = args.out
    checkpoint, model = out / "qwen4-checkpoint", out / "qwen4-model"
    testing.write_mini_checkpoint(checkpoint)
    stats = testing.write_expert_stats(out / "qwen4-expert-stats")
    profile = testing.write_mini_profile(out / "qwen4-profile" / "usage-profile.shipped")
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
                build.build(
                    checkpoint, d, 1, False, dirs={"expert-stats": stats}, dense_bf16=dense_bf16, profile=profile
                )
            (d / ".ttiom-convert.journal").unlink()
            manifest = json.loads((d / "manifest.json").read_text())
            manifest["created"] = CREATED
            (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with testing.pinned(checkpoint):
            coded_bfp8.coded_pack_bfp8(model, checkpoint, 1)
        (model / coded_bfp8.JOURNAL).unlink()
    finally:
        plan.converter = converter
    name = f"{testing.PREFIX}layers.3.mlp.experts.gate_up_proj"
    shard = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"][name]
    with safe_open(str(checkpoint / shard), "pt") as f:
        up = f.get_tensor(name)[2, s.intermediate : 2 * s.intermediate]
    (out / "qwen4-coded-bfp8-model.f32").write_bytes(rtn.decode_bfp8(*rtn.bfp8(up)).numpy().astype("<f4").tobytes())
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
        "coded_bfp8": {
            "tensor": CODED_BFP8_TENSOR,
            "decode": "qwen4-coded-bfp8-model.f32",
            "rows": int(up.shape[0]),
            "cols": int(up.shape[1]),
        },
        "engram": {
            "layer": s.engram_layer,
            "rows": int(x.shape[0]),
            "stored": "qwen4-engram.q8_0",
            "bf16": "qwen4-engram.bf16",
            "padding_from": s.engram_prime * 16,  # the first row past the hash buckets
        },
    }
