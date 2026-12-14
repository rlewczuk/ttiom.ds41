# SPDX-License-Identifier: Apache-2.0
"""Generates single-file and multi-shard portable MXFP4 GGUF v3 fixtures via the real ttiom-convert CLI.

    uv run --project python --frozen python -B test/convert/make_portable_gguf.py OUT
"""

import json
import shutil
import sys
from pathlib import Path

from ttiom.convert import cli, quant
from ttiom.convert.sources import Checkpoint
from ttiom.deepseek.convert import rules, testing
from ttiom.ref.weights import config

SMALL_SHAPE = testing.MiniShape(layers=4, experts=4, hidden=256, intermediate=256, hc_mult=2)


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    ckpt_dir = testing.write_mini_checkpoint(out / "checkpoint", SMALL_SHAPE, seed=7)
    single_path = out / "single.gguf"
    multi_stem = out / "multi.gguf"

    rc = cli.main(
        [
            "build",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output",
            str(single_path),
            "--split-max-size",
            "0",
            "--jobs",
            "2",
        ]
    )
    if rc != 0:
        return rc
    rc = cli.main(["verify", str(single_path)])
    if rc != 0:
        return rc

    rc = cli.main(
        [
            "build",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output",
            str(multi_stem),
            "--split-max-size",
            str(512 << 10),
            "--jobs",
            "2",
        ]
    )
    if rc != 0:
        return rc
    multi_shards = sorted(out.glob("multi-*-of-*.gguf"))
    if len(multi_shards) < 2:
        print(f"expected >= 2 multi shards, got {len(multi_shards)}", file=sys.stderr)
        return 1
    rc = cli.main(["verify", str(multi_shards[-1])])
    if rc != 0:
        return rc

    # Record independent expected values directly from checkpoint + quant.dequant_fp4.
    args = config(ckpt_dir)
    ckpt = Checkpoint(ckpt_dir, metadata=rules.CHECKPOINT_METADATA)
    w_exp = ckpt.read("layers.0.ffn.experts.1.w1.weight")
    s_exp = ckpt.read("layers.0.ffn.experts.1.w1.scale")
    exp_f32 = quant.dequant_fp4(w_exp, s_exp)

    eng_w0 = ckpt.read("layers.0.engram.embed.weight", rows=range(0, 1))[0].tolist()
    eng_s0 = ckpt.read("layers.0.engram.embed.scale", rows=range(0, 1))[0].tolist()

    expected = {
        "layers": args.n_layers,
        "experts": args.n_routed_experts,
        "hidden": args.dim,
        "intermediate": args.moe_inter_dim,
        "vocab_size": args.vocab_size,
        "candidate_source_layer": args.candidate_source_layer,
        "engram_layer_ids": list(args.engram_layer_ids),
        "engram_num_embeddings": list(args.engram_num_embeddings),
        "multi_shard_count": len(multi_shards),
        "multi_last_shard": multi_shards[-1].name,
        "expert_0_1_gate_row0_first32": [float(x) for x in exp_f32[0, :32]],
        "engram_layer0_row0_bytes": eng_w0 + eng_s0,
    }
    (out / "expected.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(ckpt_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
