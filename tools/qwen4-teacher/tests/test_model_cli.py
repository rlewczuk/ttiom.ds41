# SPDX-License-Identifier: Apache-2.0
"""Opt-in: scripts/qwen4-teacher on the real checkpoint (~35 min), in subprocesses, so never beside test_model.py's
in-process load. From the Worktree root, nothing else heavy running ($T as in test_model.py):

  flock -w 600 $TTIOM_LOCK_DIR/ram.lock flock -w 600 $TTIOM_LOCK_DIR/gpu.lock timeout 3600 \\
      $T pytest -m model tools/qwen4-teacher/tests/test_model_cli.py -v -s
"""

import json
import subprocess
import time

import pytest

from ttiom_qwen4_teacher import REPO

pytestmark = pytest.mark.model
RUNNER = REPO / "scripts" / "qwen4-teacher"


def _run(*args, timeout):
    t0 = time.monotonic()
    proc = subprocess.run([RUNNER, *map(str, args)], capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, proc.stderr[-5000:]
    print(proc.stdout)
    return time.monotonic() - t0


def _ids_file(path, segments):
    path.write_text(json.dumps({"segments": [{"name": k, "ids": v} for k, v in segments.items()]}))
    return path


def test_teacher_set_timing_5_segments_of_1000(repo_ids, tmp_path):
    ids = repo_ids(5000)
    ids_file = _ids_file(tmp_path / "set.ids.json", {f"s{i}": ids[i * 1000 : (i + 1) * 1000] for i in range(5)})
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"ids": ids_file.name, "runs": [{"out": "fp32"}]}))
    wall = _run("batch", plan, timeout=600)
    m = json.loads((tmp_path / "fp32" / "manifest.json").read_text())
    print(f"teacher set: wall {wall:.0f} s incl. load {m['load']['seconds']} s, rows {m['wall_seconds']} s")
    assert wall <= 5 * 60


def test_long_262144_last_2048(repo_ids, tmp_path):
    ids_file = _ids_file(tmp_path / "long.ids.json", {"long": repo_ids(262144)})
    wall = _run("rows", "--ids", ids_file, "--out", tmp_path / "out", "--last", 2048, timeout=2400)
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    rows = (tmp_path / "out" / "teacher.tsv").read_text().splitlines()
    written = sum(f.stat().st_size for f in (tmp_path / "out").iterdir())
    print(
        f"long 262144: wall {wall:.0f} s, load {m['load']}, rows {m['wall_seconds']} s, peak GPU "
        f"{m['peak_gpu_bytes'] / 2**30:.2f} GiB, peak host {m['peak_host_bytes'] / 2**30:.1f} GiB, "
        f"written {written / 2**20:.2f} MiB"
    )
    assert len(rows) == 2048 and rows[0].split("\t")[0] == str(262143 - 2048)
    assert wall <= 30 * 60
    assert m["peak_gpu_bytes"] <= 30 * 2**30 and max(m["peak_host_bytes"], m["load"]["peak_host_bytes"]) <= 115 * 2**30
    assert written <= 4 << 20
