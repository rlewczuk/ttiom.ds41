# SPDX-License-Identifier: Apache-2.0
"""The host reference of qwen4_layers_full's free mean KL: the ceiling report's free mode (golden.ceiling's Comparer,
the code that produced c) rerun on a checkpoint, at the ceiling precision, with or without a quant spec, against the
golden sets' fp32 logits on the report's positions (007-QWEN4-35B/QWEN-STACK/FREE-KL-GAP findings.md).

Run in the Teacher's venv, with the ram and gpu locks (docs/REFDATA.md § Qwen Teacher):
  scripts/qwen4-teacher run python test/models/qwen4/free_mxfp4_ref.py --checkpoint DIR [--quant SPEC]... --out F.json
Each --quant is one configuration on the same load (`none` for none); the default is `none` only. On a checkpoint
decoded from the Coded Pack (python/tests/qwen4/convert/decoded_checkpoint.py) with the device's quant spec it gives h,
the constants of layer_drivers.cpp's free KL bound.

No automated test: the only check is that `--quant none` on the original checkpoint reproduces the ceiling report's
free mean KL c (reports/ceiling/<set>.json) to full digits; run it beside every new h. free_logits copies
ceiling.run_mode's free loop (run_mode reconfigures the Teacher and so drops a quant spec) over ceiling.py's private
helpers `_Calls`, `_wrap_gates` and `_unwrap` (and its `Comparer`): a change to them must be mirrored here, and the
R0 check then redone."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from ttiom_qwen4_teacher.golden import capture, ceiling, plans
from ttiom_qwen4_teacher.precision import Precision
from ttiom_qwen4_teacher.teacher import Teacher

PRECISION = "bf16+fp32:hc,qsa,indexer,router"  # the ceiling's (ceiling report manifests)
# REAL-BUILD's mx-set-ceil spec: the Device Pack's dense, KV and Engram mix (docs/MODELS.md § the Device Pack)
DEVICE_QUANT = "dense=bfp8,qsa_o=bf16,gdn_qkv=bf16,gdn_out=bf16,hc_mix_down=bf16,kv=bfp8tc,index_keys=bfp8tc,engram=q8_0"
_REPO = Path(__file__).resolve().parents[3]


def _commit() -> str:
    """HEAD of the checkout holding this script, or `unknown` outside git."""
    if not (_REPO / ".git").exists():
        return "unknown"
    try:
        head = subprocess.run(
            ["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return head or "unknown"


def free_logits(teacher, resolved, set_dir: Path) -> dict:
    """run_mode's free loop, without its reconfiguring (it drops a quant spec): the logits summary per phase key."""
    decode = json.loads((set_dir / "ids.json").read_text())["decode"]
    calls = ceiling._Calls(teacher, resolved)
    comparer, gates = None, []
    try:
        comparer = ceiling.Comparer(teacher, resolved, set_dir, calls, "free")
        gates = ceiling._wrap_gates(teacher, resolved, calls, comparer, None)
        for phase, step, start, end, hidden, cache in capture.run_calls(teacher, resolved, decode=decode):
            if calls.call != (phase, step, start, end):
                raise AssertionError(f"call {(phase, step, start, end)}, the tracker saw {calls.call}")
            comparer.after_call(teacher, hidden, cache)
            del hidden
    finally:
        ceiling._unwrap(gates)
        if comparer is not None:
            comparer.remove()
        calls.remove()
    keep = ("positions", "kl", "mean_kl", "max_kl", "confident", "confident_top1_agreement", "top1_agreement")
    return {k: {f: v[f] for f in keep} for k, v in comparer.logits_summary().items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--quant", action="append", help="a quant spec, `none` or `device` (DEVICE_QUANT)")
    parser.add_argument("--sets", default="s1,l1")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["TTIOM_DATA_DIR"]) / "refdata-qwen4" / "model"
    config = plans.text_config(args.checkpoint / "config.json")
    sets = args.sets.split(",")
    resolved = {name: plans.resolve(plans.PLANS[name], config) for name in sets}
    teacher = Teacher.load(args.checkpoint, device="cuda:0")
    print(f"loaded {args.checkpoint} in {teacher.load_info['seconds']} s", flush=True)
    decoded = args.checkpoint / "decoded.json"
    out = {
        "checkpoint": str(args.checkpoint),
        "decoded": json.loads(decoded.read_text()) if decoded.exists() else None,
        "precision": PRECISION,
        "commit": _commit(),
        "configs": {},
    }
    for label in args.quant or ["none"]:
        quant = {"none": None, "device": DEVICE_QUANT}.get(label, label)
        teacher.configure(precision=Precision.parse(PRECISION), quant=quant)
        runs = {}
        for name in sets:
            t0 = time.monotonic()
            runs[name] = free_logits(teacher, resolved[name], root / name)
            for k, v in runs[name].items():
                print(
                    f"{label} {name} {k}: {len(v['kl'])} positions, mean KL {v['mean_kl']:.5f}, max {v['max_kl']:.3f}, "
                    f"confident {v['confident']}, conf top-1 {v['confident_top1_agreement']:.4f}"
                    f" ({time.monotonic() - t0:.0f} s)",
                    flush=True,
                )
        out["configs"][label] = {"quant": quant, "sets": runs}
    teacher.configure()
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
