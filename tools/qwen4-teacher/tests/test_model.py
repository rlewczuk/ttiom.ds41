# SPDX-License-Identifier: Apache-2.0
"""Opt-in: the real checkpoint on the RTX 5090, one in-process load for every case (~45 min). Numbers are printed
for docs/REFDATA.md § Qwen Teacher. From the Worktree root, nothing else heavy running:

  set -a; . .cswd/machine.env; set +a
  T="env TTIOM_QWEN4_TEACHER_TREE=$PWD UV_PROJECT_ENVIRONMENT=$PWD/.cswd/venv/qwen4-teacher HF_HUB_OFFLINE=1
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --project tools/qwen4-teacher --locked"
  flock -w 600 $TTIOM_LOCK_DIR/ram.lock flock -w 600 $TTIOM_LOCK_DIR/gpu.lock timeout 3600 \\
      $T pytest -m model tools/qwen4-teacher/tests/test_model.py -v -s
"""

import json
import time

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import Precision, Teacher, load

from ttiom.quality.metrics import compare  # isort: skip
from ttiom.quality.rows import read_rows  # isort: skip

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def real():
    return Teacher.load()


def _by_pos(rows):
    return {name: {r.pos: r for r in seg} for name, seg in rows.items()}


def test_load_checks(real):
    print(f"\nload {real.load_info['seconds']} s, peak host {real.load_info['peak_host_bytes'] / 2**30:.1f} GiB")
    assert real.load_info["seconds"] <= 300
    assert real.model.config.tie_word_embeddings is False
    assert torch.equal(real._pristine["lm_head.weight"], load.checkpoint_tensor(real.checkpoint, "lm_head.weight"))
    assert all(load.resolved_gdn_kernels().values())
    load.check_gdn(real.model)


def _digest(indices: torch.Tensor) -> torch.Tensor:
    """One int64 per query of the sorted selection (a wrapping polynomial hash)."""
    s = indices[0].long().sort(-1).values
    powers = torch.full((s.size(-1),), 1_000_003, dtype=torch.long, device=s.device).cumprod(0)
    return (s * powers).sum(-1).cpu()


FIRST_QSA = "model.layers.3.self_attn"  # the first QSA layer: its inputs are equal in both modes


def _rows_and_digests(teacher, ids, chunk, first_attention):
    """Rows, {indexer: selection digest per position}; `first_attention(out)` sees FIRST_QSA's attention output of
    each chunk."""
    digests, handles = {}, []
    for name, module in teacher.model.named_modules():
        if isinstance(module, M.Qwen4MoeTextQSAIndexer):
            hook = lambda m, a, out, name=name: digests.setdefault(name, []).append(_digest(out))  # noqa: E731
            handles.append(module.register_forward_hook(hook))
        if name == FIRST_QSA:
            handles.append(module.register_forward_hook(lambda m, a, out: first_attention(out[0][0])))
    try:
        rows = teacher.rows({"text": ids}, chunk=chunk)
    finally:
        for h in handles:
            h.remove()
    return rows, {k: torch.cat(v) for k, v in digests.items()}


def test_qsa_patch_against_hf_at_65536(real, repo_ids):
    ids = repo_ids(65536)
    t0 = time.monotonic()
    patched = []  # FIRST_QSA's output per chunk on the host (512 MiB at 65,536), each dropped once compared
    rel = []

    def against_patched(out):
        a = patched.pop(0).to(out.device)
        rel.append(float(((out.float() - a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-30)).max()))

    real.configure(qsa="sparse")
    sparse, d_sparse = _rows_and_digests(real, ids, 2048, lambda out: patched.append(out.float().cpu()))
    real.configure(qsa="hf")
    hf, d_hf = _rows_and_digests(real, ids, 2048, against_patched)
    real.configure()
    wall = time.monotonic() - t0
    res = compare(_by_pos(hf), _by_pos(sparse))["all"]
    dlogp = max(abs(a.logp_target - b.logp_target) for a, b in zip(hf["text"], sparse["text"], strict=True))
    differ = torch.zeros(len(ids), dtype=torch.bool)
    for layer, d in d_sparse.items():
        differ |= d != d_hf[layer]
    first_differ = int((d_sparse[FIRST_QSA + ".indexer"] != d_hf[FIRST_QSA + ".indexer"]).sum())
    print(
        f"\nQSA 65536: layer 3 selection differs at {first_differ} positions, attention max rel diff "
        f"{max(rel):.3g}; top1 {res['top1']:.5f} kl {res['kl']:.3g} max|dlogp(target)| {dlogp:.3g} "
        f"positions whose selection differs in any layer {int(differ.sum())} wall {wall:.0f} s"
    )
    assert first_differ == 0 and len(rel) == len(ids) // 2048 and max(rel) <= 1e-5
    assert res["top1"] >= 0.985 and res["kl"] <= 2e-3
    assert wall <= 25 * 60


def test_chunking_8192_one_shot_against_4_chunks(real, repo_ids):
    ids = repo_ids(8192)
    t0 = time.monotonic()
    real.configure()
    one = real.rows({"text": ids}, chunk=8192)
    four = real.rows({"text": ids}, chunk=2048)
    wall = time.monotonic() - t0
    res = compare(_by_pos(one), _by_pos(four))["all"]
    print(f"\nchunking 8192: top1 {res['top1']:.5f} kl {res['kl']:.3g} wall {wall:.0f} s")
    assert res["top1"] >= 0.99 and res["kl"] <= 1.5e-3 and wall <= 8 * 60


def test_determinism_and_bf16_at_2048(real, repo_ids, tmp_path):
    ids = repo_ids(2048)
    ids_file = tmp_path / "ids.json"
    ids_file.write_text(json.dumps({"segments": [{"name": "text", "ids": ids}]}))
    t0 = time.monotonic()
    real.configure()
    for run in ("a", "b"):
        real.write(tmp_path / run, ids_file, real.rows({"text": ids}))
    first = (tmp_path / "a" / "teacher.tsv").read_bytes()
    assert first == (tmp_path / "b" / "teacher.tsv").read_bytes()
    real.configure(precision=Precision("bf16"))
    bf16 = real.rows({"text": ids})
    real.configure()
    res = compare(read_rows(tmp_path / "a" / "teacher.tsv"), _by_pos(bf16))["all"]
    wall = time.monotonic() - t0
    print(f"\nbf16 vs fp32 at 2048: top1 {res['top1']:.4f} kl {res['kl']:.3g}; determinism + bf16 wall {wall:.0f} s")
    assert 0.80 <= res["top1"] <= 0.995
    assert len(first) <= 8 << 20 and wall <= 5 * 60
