# SPDX-License-Identifier: Apache-2.0
"""Precision parts on the tiny checkpoint: fp32 ≡ bf16 + all, bf16 differs, and per part P a hook check that P's
modules run on fp32 weights and inputs and every other part's on bf16, against this file's own table."""

import re

import pytest
import torch

from ttiom_qwen4_teacher import PARTS, Precision

# independent of precision.py: parameter names and module class names per part
PARAMS = {
    "hc": r"(hyper_connection\.|hyper_connection_mixer\.|embed_tokens\.)",
    "qsa": r"self_attn\.(q_proj|k_proj|v_proj|o_proj|q_norm|k_norm)\.",
    "indexer": r"self_attn\.indexer\.",
    "router": r"mlp\.gate\.weight$",
    "gdn": r"linear_attn\.",
    "moe": r"mlp\.(experts\.|shared_expert\.|shared_expert_gate\.)",
    "engram": r"\.ple\.(?!ple_embedding\.ngram_embedding)",
    "head": r"^lm_head\.",
}
CLASSES = {
    "Qwen4MoeTextGatedResidual": "hc",
    "Qwen4MoeTextAttention": "qsa",
    "Qwen4MoeTextQSAIndexer": "indexer",
    "Qwen4MoeTextTopKRouter": "router",
    "Qwen4MoeTextGatedDeltaNet": "gdn",
    "Qwen4MoeTextSparseMoeBlock": "moe",
    "Qwen4MoeTextExperts": "moe",
    "Qwen4MoeTextPLELayer": "engram",
}
TABLE = "ple_embedding.ngram_embedding.weight"


def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (tuple, list)):
        for v in x:
            yield from _tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v)


def _logits(teacher, ids):
    return teacher.logits(torch.cat([h for _, h in teacher.forward(ids, 32)]))


def test_precision_normalises_and_refuses_unknown_parts():
    assert Precision("fp32") == Precision("bf16", fp32="all") == Precision("bf16", fp32=PARTS)
    assert str(Precision("bf16", fp32={"moe", "hc"})) == "bf16+fp32:hc,moe"
    with pytest.raises(ValueError):
        Precision("bf16", fp32={"nope"})
    with pytest.raises(ValueError):
        Precision("fp16")


@pytest.mark.parametrize(
    "p", [Precision("fp32"), Precision("bf16"), *(Precision("bf16", fp32={part}) for part in PARTS)], ids=str
)
def test_parse_is_the_inverse_of_str(p):
    assert Precision.parse(str(p)) == p


def test_parse_takes_the_parts_in_any_order():
    assert Precision.parse("bf16+fp32:router,hc,qsa") == Precision("bf16", fp32={"hc", "qsa", "router"})
    assert Precision.parse("bf16+fp32:" + ",".join(PARTS)) == Precision("fp32")


@pytest.mark.parametrize(
    "text", ["fp16", "bf16+", "bf16+fp32:", "bf16+fp32:hc,nope", "bf16+fp32:all", "bf16+fp32:hc,hc", "", "bf16+fp32"]
)
def test_parse_refuses_anything_else_naming_the_text(text):
    with pytest.raises(ValueError, match=re.escape(repr(text))):
        Precision.parse(text)


def test_fp32_equals_bf16_with_all_parts_and_bf16_differs(teacher, make_ids):
    ids = make_ids(32)
    teacher.configure(precision=Precision("fp32"))
    fp32 = _logits(teacher, ids)
    teacher.configure(precision=Precision("bf16", fp32={"all"}))
    assert torch.equal(_logits(teacher, ids), fp32)
    teacher.configure(precision=Precision("bf16"))
    bf16 = _logits(teacher, ids)
    assert bf16.dtype == torch.bfloat16 and not torch.equal(bf16.float(), fp32)
    teacher.configure()


@pytest.mark.parametrize("part", PARTS)
def test_only_the_named_part_runs_in_fp32(teacher, make_ids, part):
    teacher.configure(precision=Precision("bf16", fp32={part}))
    want = {p: torch.float32 if p == part else torch.bfloat16 for p in PARTS}
    seen, handles = [], []

    def check(name, module):
        def hook(m, args, kwargs):
            for pn, p in m.named_parameters(recurse=False):
                full = f"{name}.{pn}"
                if full.endswith(TABLE):
                    continue
                owner = [k for k, rx in PARAMS.items() if re.search(rx, full)]
                assert len(owner) == 1, full
                seen.append((full, p.dtype, want[owner[0]]))
            if type(m).__name__ in CLASSES:
                for a in _tensors((args, kwargs)):
                    if a.is_floating_point():
                        seen.append((name + " input", a.dtype, want[CLASSES[type(m).__name__]]))

        return hook

    for name, module in teacher.model.named_modules():
        handles.append(module.register_forward_pre_hook(check(name, module), with_kwargs=True))
    try:
        logits = _logits(teacher, make_ids(32))
    finally:
        for h in handles:
            h.remove()
    assert logits.dtype == want["head"] and teacher.model.lm_head.weight.dtype == want["head"]
    wrong = [s for s in seen if s[1] != s[2]]
    assert not wrong, wrong[:5]
    assert {re.sub(r"\d+", "N", s[0]) for s in seen} >= {
        "model.layers.N.mlp.experts.gate_up_proj",
        "model.layers.N.self_attn.indexer input",
    }
    teacher.configure()
