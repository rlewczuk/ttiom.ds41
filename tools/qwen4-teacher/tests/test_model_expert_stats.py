# SPDX-License-Identifier: Apache-2.0
"""Opt-in: the real expert-stats capture (REAL-BUILD runs it; ~60 min budget), scripts/qwen4-teacher in a subprocess
into the default DIR $TTIOM_DATA_DIR/expert-stats-qwen4, the Qwen build's input: the run is not wasted, and a
complete DIR (manifest.json present) is only checked. Writes ≈ 39.4 GB of dump (deleted) and ≈ 182.5 GB of layer
files (kept) to /v/data1. From the Worktree root, nothing else heavy running, no Verification or Recheck while it
writes ($Q as docs/REFDATA.md § Qwen Teacher):

  systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \\
      flock -w 600 $TTIOM_LOCK_DIR/ram.lock flock -w 600 $TTIOM_LOCK_DIR/gpu.lock timeout 4500 \\
      $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_expert_stats.py -v -s

Budgets: wall ≤ 60 min (REAL-BUILD's measured 52.7 min, load ≈ 11, cold checkpoint, + 14 % for load; the user's
decision Q1 of 2026-12-07), peak host ≤ 150 GB, GPU ≤ 30 GiB.
"""

import json
import subprocess
import time

import pytest
import torch
from safetensors.torch import load_file

from ttiom_qwen4_teacher import REPO

from ttiom import paths  # isort: skip

pytestmark = pytest.mark.model
RUNNER = REPO / "scripts" / "qwen4-teacher"
LAYERS, EXPERTS, HIDDEN, INTER, TOP_K, MIN_ROWS = 40, 256, 2048, 512, 8, 256


def test_real_capture_files_manifest_and_budgets():
    out = paths.data_dir() / "expert-stats-qwen4"
    wall = None
    if not (out / "manifest.json").exists():
        t0 = time.monotonic()
        proc = subprocess.run([RUNNER, "expert-stats"], capture_output=True, text=True, timeout=3900)
        wall = time.monotonic() - t0
        print(proc.stdout[-20000:])
        assert proc.returncode == 0, proc.stderr[-5000:]
    m = json.loads((out / "manifest.json").read_text())
    assert (m["method"], m["statistic"], m["layers"], m["experts"]) == ("m2", "hessian", LAYERS, EXPERTS)
    assert (m["hidden"], m["intermediate"], m["min_rows"], m["inputs"], m["precision"]) == (
        HIDDEN, INTER, MIN_ROWS, "bf16", "fp32")  # fmt: skip
    assert len(m["documents"]) == 276 and m["tokens"] == 240_409 == sum(d["tokens"] for d in m["documents"])
    assert len(m["calibration"]) == 64 and m["teacher"] and m["checkpoint"]["dir"]
    assert not (out / "dump").exists()
    assert sorted(p.name for p in out.glob("layer-*.safetensors")) == [f"layer-{i:02d}.safetensors" for i in range(40)]
    fallbacks = 0
    for li in range(LAYERS):
        t = load_file(out / f"layer-{li:02d}.safetensors")
        rows = t["rows"]
        assert rows.dtype == torch.int64 and rows.shape == (EXPERTS,)
        assert int(rows.sum()) == m["tokens"] * TOP_K
        gu = torch.stack([t[f"experts.{e}.gate_up"] for e in range(EXPERTS)])
        d = torch.stack([t[f"experts.{e}.down"] for e in range(EXPERTS)])
        assert gu.dtype == d.dtype == torch.float32
        assert gu.shape == (EXPERTS, HIDDEN, HIDDEN) and d.shape == (EXPERTS, INTER, INTER)
        for h in (gu, d):
            assert bool(torch.isfinite(h).all()) and bool((h.diagonal(dim1=-2, dim2=-1) >= 0).all())
        ok = rows >= MIN_ROWS
        fb = (~ok).nonzero().flatten().tolist()
        fallbacks += len(fb)
        for h in (gu, d):
            mean = h[ok].double().mean(0)
            for e in fb:
                assert float(torch.linalg.norm(h[e].double() - mean) / torch.linalg.norm(mean)) <= 1e-6
        del t, gu, d
    host = max(m["peak_host_bytes"], m["load"]["peak_host_bytes"])
    print(
        f"expert-stats: wall {wall if wall is None else round(wall)} s (manifest {m['wall_seconds']} s + load "
        f"{m['load']['seconds']} s), peak host {host / 1e9:.1f} GB, GPU {m['peak_gpu_bytes'] / 2**30:.1f} GiB, "
        f"{fallbacks} fallback experts"
    )
    total = wall if wall is not None else m["wall_seconds"] + m["load"]["seconds"]
    assert total <= 60 * 60
    assert host <= 150e9 and m["peak_gpu_bytes"] <= 30 * 2**30
