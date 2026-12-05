# SPDX-License-Identifier: Apache-2.0
"""The QSA patch: attention over each query's selected KV entries only.

HF's indexer and its `topk_indices` ([b, q, budget + group_size - 1] KV indices shared by all heads, -1 for none) stay
unchanged. Replaced: `build_attention_mask_from_topk` (a dense [q, L] mask) and SDPA over all L keys, which OOM at long
contexts. The replacement is an AttentionInterface function, so HF's attention module calls it with `indices=`; the
modeling module's own reference to the mask builder is wrapped to return no mask for it. No HF code is copied.
"""

import torch
from transformers import AttentionInterface
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

NAME = "ttiom_qsa_sparse"
MODES = ("sparse", "hf")
GATHER_BYTES = 1 << 30  # gathered K/V per query block


def sparse_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, indices=None, **kwargs):
    """query [b, h, q, d], key/value [b, kv, L, d], indices [b, q, k] -> ([b, q, h, d], None), eager's layout. Per
    block of queries: gather the selected rows, broadcast the GQA groups, mask the invalid entries (idx < 0 or >= L),
    scores at `scaling`, softmax in fp32 cast to the query dtype, weighted sum."""
    if indices is None:
        raise ValueError(f"{NAME} needs the QSA indexer's indices")
    b, h, q, d = query.shape
    kv, length = key.shape[1], key.shape[2]
    groups = h // kv
    k_sel = indices.shape[-1]
    per_query = 2 * b * kv * k_sel * d * key.element_size()
    block = max(1, min(q, GATHER_BYTES // max(1, per_query)))
    out = query.new_empty(b, q, h, d)
    for s in range(0, q, block):
        e = min(q, s + block)
        idx = indices[:, s:e].long()  # [b, n, k]
        valid = (idx >= 0) & (idx < length)
        safe = idx.clamp(0, max(0, length - 1)).reshape(b, 1, -1, 1).expand(b, kv, -1, d)
        ks = key.gather(2, safe).view(b, kv, e - s, k_sel, d)  # [b, kv, n, k, d]
        vs = value.gather(2, safe).view(b, kv, e - s, k_sel, d)
        qs = query[:, :, s:e].reshape(b, kv, groups, e - s, d)  # GQA: heads h = kv * groups, as repeat_kv
        scores = torch.einsum("bxgnd,bxnkd->bxgnk", qs, ks) * scaling
        scores = scores.masked_fill(~valid[:, None, None], float("-inf"))
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        o = torch.einsum("bxgnk,bxnkd->bxgnd", probs, vs)  # [b, kv, g, n, d]
        out[:, s:e] = o.reshape(b, h, e - s, d).transpose(1, 2)
    return out, None


_hf_build_mask = M.build_attention_mask_from_topk


def _build_mask(config, *args, **kwargs):
    if config._attn_implementation == NAME:
        return None
    return _hf_build_mask(config, *args, **kwargs)


def register() -> None:
    """Registers the attention function and wraps the modeling module's mask builder; idempotent."""
    AttentionInterface.register(NAME, sparse_attention)
    M.build_attention_mask_from_topk = _build_mask


def set_mode(model, mode: str) -> None:
    """`sparse`: the patch; `hf`: HF's unpatched SDPA over the dense mask (validation only)."""
    if mode not in MODES:
        raise ValueError(f"qsa {mode!r}: {' or '.join(MODES)}")
    register()
    model.set_attn_implementation(NAME if mode == "sparse" else "sdpa")
