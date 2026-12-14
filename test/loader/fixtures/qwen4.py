# SPDX-License-Identifier: Apache-2.0
"""The mini Engram v2 fixture, written by the real converter (ttiom-convert build, --jobs 1) from
ttiom.qwen4.convert.testing's mini checkpoint, for test_engram_file.cpp and test_verify.py.

Writes OUT/qwen4-model/ (dense_bf16=True, engram.gguf version 2) and the Engram File's expected rows
OUT/qwen4-engram.q8_0 (stored, 136 B a row) and OUT/qwen4-engram.bf16 (128 values a row). The manifest's created time
and the converter string are fixed, so two runs, at any commit, give the same bytes. record["qwen4"] names them.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file
from ttiom.convert import build, plan, rtn
from ttiom.qwen4.convert import testing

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
        with testing.pinned(checkpoint):
            build.build(checkpoint, model, 1, False, dirs={"expert-stats": stats}, dense_bf16=True, profile=profile)
        (model / ".ttiom-convert.journal").unlink()
        manifest = json.loads((model / "manifest.json").read_text())
        manifest["created"] = CREATED
        (model / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    finally:
        plan.converter = converter
    shutil.rmtree(checkpoint)
    shutil.rmtree(stats)

    record["qwen4"] = {
        "dir": "qwen4-model",
        "shape": {"layers": s.layers, "experts": s.experts, "hidden": s.hidden, "intermediate": s.intermediate},
        "engram": {
            "layer": s.engram_layer,
            "rows": int(x.shape[0]),
            "stored": "qwen4-engram.q8_0",
            "bf16": "qwen4-engram.bf16",
            "padding_from": s.engram_prime * 16,  # the first row past the hash buckets
        },
    }
