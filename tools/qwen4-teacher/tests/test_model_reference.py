# SPDX-License-Identifier: Apache-2.0
"""Opt-in: the Teacher's long-sample rows against an independent reference, a plain transformers forward of the
checkpoint (`from_pretrained` bf16 on the CPU, one call; no Teacher code: no placement, hooks, streaming, QSA patch
or chunk loop; lm_head applied in fp32 to its bf16 hidden states, as the Teacher's head). The Epic's rule makes plain
HF the arbiter, so a Teacher-side bug fails this and a model that predicts chat-template prose badly passes it
(007-QWEN4-35B/TEACHER-NON-ASSISTANT-PPL). From the Worktree root, no gpu lock, ~100 GB host, ~2.5 min (load
41 s, forward 99 s), ~2 MiB written:

  set -a; . .cswd/machine.env; set +a
  Q="env TTIOM_QWEN4_TEACHER_TREE=$PWD UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/qwen4-teacher HF_HUB_OFFLINE=1
     uv run --project tools/qwen4-teacher --locked"
  systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=150G -- \\
      flock -w 600 .cswd/locks/ram.lock timeout 3600 nice -n 10 \\
      $Q python -m pytest -m model tools/qwen4-teacher/tests/test_model_reference.py -v -s
"""

import json
import os
import time
from pathlib import Path

import pytest
import torch

from ttiom_qwen4_teacher import load
from ttiom_qwen4_teacher.teacher import EOS

from ttiom.quality.metrics import compare  # isort: skip
from ttiom.quality.rows import read_rows, rows_from_logits, write_rows  # isort: skip

pytestmark = pytest.mark.model

PREFIX = 2048  # the first chunk of the Teacher's long run: its rows 0 … 2,046 are those of a run of this prefix
HEAD_ROWS = 512


def _long_dir() -> Path:
    return Path(os.environ.get("TTIOM_DATA_DIR", "/nonexistent")) / "teacher-qwen4" / "long"


def reference_logits(model, ids: list[int]) -> torch.Tensor:
    """Plain HF: one `model.model` call on the ids, then lm_head in fp32 on the bf16 hidden states -> [n, V] fp32."""
    with torch.no_grad():
        hidden = model.model(input_ids=torch.tensor([ids])).last_hidden_state[0]
        head = model.lm_head.weight.float()
        return torch.cat([hidden[s : s + HEAD_ROWS].float() @ head.T for s in range(0, len(ids), HEAD_ROWS)])


def teacher_prefix_rows(tsv: Path, n: int, out: Path) -> dict:
    """read_rows of the first `n` lines of the one-segment `tsv`, copied to `out` (the whole long file is 273 MB)."""
    with open(tsv) as f, open(out, "w") as o:
        for _ in range(n):
            o.write(f.readline())
    Path(f"{out}.seg.json").write_text(json.dumps({"segments": [{"name": "long", "first_line": 0, "end_line": n}]}))
    return read_rows(out)


def test_plain_hf_reference_agrees_with_the_teacher_rows_on_the_long_prefix(tmp_path):
    long = _long_dir()
    if not (long / "teacher.tsv").exists():
        pytest.skip(f"no Teacher long rows in {long}")
    checkpoint = load.checkpoint_dir(None)
    if not (checkpoint / "config.json").exists():
        pytest.skip(f"no checkpoint at {checkpoint}")
    from transformers import AutoModelForCausalLM

    ids = json.loads((long / "long.ids.json").read_text())["segments"][0]["ids"][:PREFIX]
    torch.set_num_threads(16)
    t0 = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="cpu").eval()
    loaded = time.monotonic()
    rows = rows_from_logits(ids, reference_logits(model, ids), EOS)
    wall = time.monotonic() - loaded
    write_rows(tmp_path / "reference.tsv", {"long": rows}, eos=EOS)
    teacher = teacher_prefix_rows(long / "teacher.tsv", PREFIX - 1, tmp_path / "teacher.tsv")
    res = compare(teacher, read_rows(tmp_path / "reference.tsv"))["all"]
    print(
        f"\nreference (plain HF bf16, CPU) vs Teacher fp32 rows on the first {PREFIX} ids: positions {res['positions']}"
        f" top1 {res['top1']:.4f} (confident {res['top1_confident']:.4f} of {res['confident']}) kl {res['kl']:.4g}"
        f" ppl Teacher {res['ppl_ref']:.4g} reference {res['ppl']:.4g}; load {loaded - t0:.0f} s, forward"
        f" {wall:.0f} s; rows in {tmp_path / 'reference.tsv'}"
    )
    assert res["positions"] == PREFIX - 1
    # The Teacher's own bf16 rows against its fp32 ones here (2026-12-07): top-1 0.578, confident 0.797, KL 0.488, ppl
    # 897 vs 947; the reference measured top-1 0.566, confident 0.782, KL 0.486, ppl 956. The prefix is a system prompt
    # the model predicts badly (docs/REFDATA.md § Qwen Teacher data), where the logits are flat and rounding moves the
    # argmax often; a Teacher-side bug moves ppl and the confident positions far more than that.
    assert res["top1"] >= 0.50 and res["top1_confident"] >= 0.72 and res["kl"] <= 0.6
    assert 1 / 1.15 <= res["ppl"] / res["ppl_ref"] <= 1.15
