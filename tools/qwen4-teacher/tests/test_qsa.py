# SPDX-License-Identifier: Apache-2.0
"""The QSA patch against HF's unpatched QSA, and chunking, at 96 positions (selection sparse past 19), fp32."""

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import qsa

N = 96


def _run(teacher, ids, chunk):
    """(logits, {layer: topk indices per position}) of one forward."""
    selections, handles = {}, []
    for name, module in teacher.model.named_modules():
        if isinstance(module, M.Qwen4MoeTextQSAIndexer):
            handles.append(
                module.register_forward_hook(
                    lambda m, a, out, name=name: selections.setdefault(name, []).append(out[0])
                )
            )
    try:
        h = torch.cat([x for _, x in teacher.forward(ids, chunk)])
    finally:
        for handle in handles:
            handle.remove()
    return teacher.logits(h).float(), {k: torch.cat(v) for k, v in selections.items()}


@pytest.mark.parametrize("block", [None, 7], ids=["one-block", "blocks-of-7"])
def test_patched_qsa_selects_as_hf_and_matches_its_logits(teacher, make_ids, monkeypatch, block):
    """blocks-of-7: the query-block loop over 14 blocks, the last partial (96 = 13 * 7 + 5), as the real model runs
    it (~100 queries per block at 2,048-position chunks); the tiny model's 1 GiB budget is one block."""
    if block is not None:
        # gathered K and V per query: 2 x batch 1 x 2 KV heads x (budget 16 + 3) entries x head_dim 16 x fp32
        monkeypatch.setattr(qsa, "GATHER_BYTES", block * 2 * 1 * 2 * 19 * 16 * 4)
    ids = make_ids(N, seed=5)
    teacher.configure(qsa="sparse")
    sparse, sel_sparse = _run(teacher, ids, N)
    teacher.configure(qsa="hf")
    hf, sel_hf = _run(teacher, ids, N)
    teacher.configure()
    assert sel_sparse and sel_sparse.keys() == sel_hf.keys()
    for layer, sel in sel_sparse.items():
        assert torch.equal(sel, sel_hf[layer]), layer
        valid = (sel >= 0).sum(-1)
        assert (valid[40:] < torch.arange(41, N + 1)).all()  # sparse: fewer entries than the causal context
    assert (sparse - hf).abs().max() <= 1e-4


@pytest.mark.parametrize("mode", ["sparse", "hf"])
def test_chunks_of_16_match_one_chunk(teacher, make_ids, mode):
    ids = make_ids(N, seed=6)
    teacher.configure(qsa=mode)
    one, _ = _run(teacher, ids, N)
    chunked, _ = _run(teacher, ids, 16)
    teacher.configure()
    assert (one - chunked).abs().max() <= 1e-4
