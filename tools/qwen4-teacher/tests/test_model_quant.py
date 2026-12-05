# SPDX-License-Identifier: Apache-2.0
"""Opt-in: the starting quant mix on the real checkpoint, against fp32 rows of the same positions in the same load
(~2 min, 123 s on 2026-12-05; host peak ~101 GiB; nothing written). Numbers are printed for docs/REFDATA.md § Qwen
Teacher. From the Worktree root, no build or other full-model job running:

  set -a; . .cswd/machine.env; set +a
  T="env TTIOM_QWEN4_TEACHER_TREE=$PWD UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/qwen4-teacher HF_HUB_OFFLINE=1
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --project tools/qwen4-teacher --locked"
  systemd-run --user --scope -p MemoryMax=150G flock -w 600 $TTIOM_LOCK_DIR/ram.lock \\
      flock -w 600 $TTIOM_LOCK_DIR/gpu.lock timeout 900 $T python -m pytest -m model \\
      tools/qwen4-teacher/tests/test_model_quant.py -v -s
"""

import time

import pytest

from ttiom_qwen4_teacher import Teacher

from ttiom.quality.metrics import compare  # isort: skip

pytestmark = pytest.mark.model

MIX = "experts=mxfp4s,dense=bfp8,kv=bfp8tc,index_keys=bfp8tc,engram=e4m3"


def _by_pos(rows):
    return {name: {r.pos: r for r in seg} for name, seg in rows.items()}


def test_starting_mix_agrees_with_fp32_within_bounds(repo_ids):
    start = time.monotonic()
    teacher = Teacher.load()
    ids = {"repo": repo_ids(2048)}
    fp32 = teacher.rows(ids, chunk=2048)
    wall_fp32 = teacher.run.wall_seconds
    t = time.monotonic()
    teacher.configure(quant=MIX)
    configure_s = time.monotonic() - t
    quantized = teacher.rows(ids, chunk=2048)
    wall_quant = teacher.run.wall_seconds
    wall = time.monotonic() - start
    res = compare(_by_pos(fp32), _by_pos(quantized))["all"]
    share = (wall_quant - wall_fp32) / wall_quant
    print(
        f"\n{MIX}: top-1 {res['top1'] * 100:.2f} %, KL {res['kl']:.4f} over {res['positions']} positions; load "
        f"{teacher.load_info['seconds']} s, configure {configure_s:.1f} s, rows fp32 {wall_fp32} s, quant "
        f"{wall_quant} s (stream-in quantization share {share * 100:.0f} %), wall {wall:.0f} s, peak GPU "
        f"{teacher.run.peak_gpu_bytes / 2**30:.1f} GiB"
    )
    assert 0.80 <= res["top1"] <= 0.999
    assert wall <= 480
