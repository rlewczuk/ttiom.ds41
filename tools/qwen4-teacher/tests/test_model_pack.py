# SPDX-License-Identifier: Apache-2.0
"""Opt-in (QWEN-PACKS' Teacher check): the Teacher with the Device Pack's dense tensors (in $TTIOM_QWEN4_MODEL_DIR,
decoded and un-transformed by ttiom.qwen4.convert.unpack) against the Teacher with QUANT-FORMATS' mix faked by its
quant spec (MIX: BFP8_b blocks along K where the Pack's run along N), both against fp32 rows of the same positions
in the same load, on the Teacher set's ids (data/teacher/qwen4.ids.json). Δtop-1 and ΔKL (Pack − MIX) with the
paired block bootstrap of QUANT-FORMATS (95 % percentile interval, 64-position blocks within a segment, 4,000
resamples). Fails when the Pack's run is significantly worse by QUANT-FORMATS' decision rule (the interval excludes
0 and top-1 loses ≥ 0.1 pp or KL grows by ≥ 5 % of MIX's KL). From the Worktree root, no other full-model job running:

  set -a; . .cswd/machine.env; set +a
  N=$TTIOM_TMP_DIR/qwen4-pack.npz
  uv run --project python python -m ttiom.qwen4.convert.unpack $TTIOM_QWEN4_MODEL_DIR $TTIOM_QWEN4_CHECKPOINT_DIR $N
  T="env TTIOM_QWEN4_TEACHER_TREE=$PWD UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/qwen4-teacher HF_HUB_OFFLINE=1
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TTIOM_QWEN4_PACK_NPZ=$N
     uv run --project tools/qwen4-teacher --locked"
  systemd-run --user --scope -p MemoryMax=150G flock -w 600 $TTIOM_LOCK_DIR/ram.lock \\
      flock -w 600 $TTIOM_LOCK_DIR/gpu.lock timeout 3600 $T python -m pytest -m model \\
      tools/qwen4-teacher/tests/test_model_pack.py -v -s
  rm $N
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom_qwen4_teacher import Teacher

from ttiom.quality.ids import read_ids  # isort: skip
from ttiom.quality.metrics import _segment, compare  # isort: skip

pytestmark = pytest.mark.model

MIX = "dense=bfp8,qsa_o=bf16,gdn_qkv=bf16,gdn_out=bf16,hc_mix_down=bf16"
IDS = Path(__file__).resolve().parents[3] / "data" / "teacher" / "qwen4.ids.json"
PREFIX, TEACHER_PREFIX = "model.language_model.", "model."
BLOCK, RESAMPLES = 64, 4000


class PackTransform:
    """The Teacher's weight transform: each parameter the Pack stores → its unpacked values (bf16)."""

    def __init__(self, npz: Path, params: dict[str, torch.Size]):
        self.bits = np.load(npz)
        self.names = {}
        for hf in self.bits.files:
            name = TEACHER_PREFIX + hf.removeprefix(PREFIX) if hf.startswith(PREFIX) else hf
            assert name in params, f"{hf}: no Teacher parameter {name}"
            self.names[name] = hf

    def __call__(self, name: str, w: torch.Tensor) -> torch.Tensor | None:
        hf = self.names.get(name)
        if hf is None:
            return None
        bits = self.bits[hf].view(np.int16).reshape(w.shape)
        return torch.from_numpy(bits).view(torch.bfloat16).to(w.device)


def _by_pos(rows):
    return {name: {r.pos: r for r in seg} for name, seg in rows.items()}


def _per_position(fp32, run) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for s, trows in fp32.items():
        pos = sorted(set(trows) & set(run[s]))
        _, _, _, _, kls = _segment(s, {p: trows[p] for p in pos}, {p: run[s][p] for p in pos})
        agree = np.array([trows[p].argmax == run[s][p].argmax for p in pos], dtype=float)
        out[s] = {"agree": agree, "kl": kls}
    return out


def bootstrap(diff: dict[str, np.ndarray], seed: int = 0) -> dict:
    """mean of the per-position `diff` with a 95 % percentile interval over resampled 64-position blocks (blocks within
    each segment); /v/data2/tmp/qwen4-quant-formats/qf.py's."""
    sums, ns = [], []
    for x in diff.values():
        for i in range(0, len(x), BLOCK):
            sums.append(x[i : i + BLOCK].sum())
            ns.append(len(x[i : i + BLOCK]))
    s, n = np.array(sums), np.array(ns, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(s), size=(RESAMPLES, len(s)))
    lo, hi = np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    return {"delta": float(s.sum() / n.sum()), "lo": float(lo), "hi": float(hi)}


def test_the_pack_agrees_with_the_mix_it_stores():
    npz = Path(os.environ["TTIOM_QWEN4_PACK_NPZ"])
    start = time.monotonic()
    teacher = Teacher.load()
    segments = read_ids(IDS)
    fp32 = _by_pos(teacher.rows(segments, chunk=2048))
    teacher.configure(quant=MIX)
    mix = _by_pos(teacher.rows(segments, chunk=2048))
    params = {n: p.shape for n, p in teacher.model.named_parameters()}
    pack = PackTransform(npz, params)
    teacher.configure(transform=pack, transform_label=f"qwen-packs:{npz.name}")
    packed = _by_pos(teacher.rows(segments, chunk=2048))
    teacher.configure()

    res = {k: compare(fp32, r)["all"] for k, r in (("mix", mix), ("pack", packed))}
    pm, pp = _per_position(fp32, mix), _per_position(fp32, packed)
    delta = {key: bootstrap({s: pp[s][key] - pm[s][key] for s in pm}) for key in ("agree", "kl")}
    for k, r in res.items():
        print(f"\n{k}: top-1 {r['top1'] * 100:.2f} %, KL {r['kl']:.5f} over {r['positions']} positions")
    a, k = delta["agree"], delta["kl"]
    print(
        f"pack − mix: Δtop-1 {a['delta'] * 100:+.2f} pp [{a['lo'] * 100:+.2f}, {a['hi'] * 100:+.2f}], "
        f"ΔKL {k['delta']:+.5f} [{k['lo']:+.5f}, {k['hi']:+.5f}]; {len(pack.names)} tensors, "
        f"wall {time.monotonic() - start:.0f} s"
    )
    worse_top1 = a["hi"] < 0 and -a["delta"] >= 0.001
    worse_kl = k["lo"] > 0 and k["delta"] >= 0.05 * res["mix"]["kl"]
    assert not (worse_top1 or worse_kl), "the Pack is significantly worse than the mix it stores: stop and report"
