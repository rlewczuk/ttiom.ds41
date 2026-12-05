# SPDX-License-Identifier: Apache-2.0
"""Fake quantization: the quant spec, its tensor classes, and the weight transform, cache and hook that apply
ttiom.convert.rtn's formats (docs/REFDATA.md § Qwen Teacher).

A parameter's class comes from its owning module's class and attribute, never from its name, so the tiny and the
real checkpoint classify alike. Blocks lie along the HF tensor's last dim; the fused `gate_up_proj` is quantized as its
gate rows (first half) and up rows (second half) separately.
"""

from collections.abc import Callable

import torch
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom.convert import rtn  # isort: skip  (python/src: the package puts it on sys.path)

WEIGHT_CLASSES = (
    "expert_gate",
    "expert_up",
    "expert_down",
    "shared_gate",
    "shared_up",
    "shared_down",
    "router",
    "shared_expert_gate",
    "hc_mix_down",
    "hc_mix_up",
    "hc_block_inject",
    "gdn_qkv",
    "gdn_z",
    "gdn_a",
    "gdn_b",
    "gdn_out",
    "qsa_q",
    "qsa_k",
    "qsa_v",
    "qsa_o",
    "indexer_qk",
    "engram_key",
    "engram_value",
    "lm_head",
    "embed",
)
ACTIVATION_CLASSES = ("kv", "index_keys", "engram")
CLASSES = WEIGHT_CLASSES + ACTIVATION_CLASSES
_SHARED = ("shared_gate", "shared_up", "shared_down")
_ENGRAM_PROJ = ("engram_key", "engram_value")
ALIASES = {
    "experts": ("expert_gate", "expert_up", "expert_down"),
    "shared": _SHARED,
    "engram_proj": _ENGRAM_PROJ,
    "dense": (
        *("qsa_q", "qsa_k", "qsa_v", "qsa_o", "indexer_qk", "gdn_qkv", "gdn_z", "gdn_out"),
        *_SHARED,
        *("hc_mix_down", "hc_mix_up"),
        *_ENGRAM_PROJ,
        "lm_head",
    ),
}
NEVER = ("norm", "conv1d", "A_log", "dt_bias")  # never quantized; buffers are not parameters
SLICE_ELEMENTS = 32 << 20  # tensors are quantized in dim-0 slices of at most this many elements (or one row): the
# codecs' temporaries are ~10-45 B an element, and blocks lie within a row, so slicing leaves the values unchanged

# (owning module class, attribute) -> class; a Linear child is named by its parent's class and the child's attribute
_OWNED: dict[tuple[type[nn.Module], str], str | tuple[str, str]] = {
    (M.Qwen4MoeTextExperts, "gate_up_proj"): ("expert_gate", "expert_up"),
    (M.Qwen4MoeTextExperts, "down_proj"): "expert_down",
    (M.Qwen4MoeTextMLP, "gate_proj"): "shared_gate",
    (M.Qwen4MoeTextMLP, "up_proj"): "shared_up",
    (M.Qwen4MoeTextMLP, "down_proj"): "shared_down",
    (M.Qwen4MoeTextTopKRouter, "weight"): "router",
    (M.Qwen4MoeTextSparseMoeBlock, "shared_expert_gate"): "shared_expert_gate",
    (M.Qwen4MoeTextGatedResidual, "input_mix_weight_down"): "hc_mix_down",
    (M.Qwen4MoeTextGatedResidual, "input_mix_weight_up"): "hc_mix_up",
    (M.Qwen4MoeTextGatedResidual, "block_inject_weight"): "hc_block_inject",
    (M.Qwen4MoeTextGatedDeltaNet, "in_proj_qkv"): "gdn_qkv",
    (M.Qwen4MoeTextGatedDeltaNet, "in_proj_z"): "gdn_z",
    (M.Qwen4MoeTextGatedDeltaNet, "in_proj_a"): "gdn_a",
    (M.Qwen4MoeTextGatedDeltaNet, "in_proj_b"): "gdn_b",
    (M.Qwen4MoeTextGatedDeltaNet, "out_proj"): "gdn_out",
    (M.Qwen4MoeTextGatedDeltaNet, "A_log"): "A_log",
    (M.Qwen4MoeTextGatedDeltaNet, "dt_bias"): "dt_bias",
    (M.Qwen4MoeTextAttention, "q_proj"): "qsa_q",
    (M.Qwen4MoeTextAttention, "k_proj"): "qsa_k",
    (M.Qwen4MoeTextAttention, "v_proj"): "qsa_v",
    (M.Qwen4MoeTextAttention, "o_proj"): "qsa_o",
    (M.Qwen4MoeTextQSAIndexer, "index_qk_proj"): "indexer_qk",
    (M.Qwen4MoeTextPLELayer, "key_proj"): "engram_key",
    (M.Qwen4MoeTextPLELayer, "value_proj"): "engram_value",
    (M.Qwen4MoeTextNGramEmbedding, "ngram_embedding"): "engram",  # the table: an activation class, by its rows
    (M.Qwen4MoeForCausalLM, "lm_head"): "lm_head",
    (M.Qwen4MoeTextModel, "embed_tokens"): "embed",
}
_NORMS = (M.Qwen4MoeTextRMSNorm, M.Qwen4MoeTextRMSNormGated)

Spec = dict[str, str]  # class -> format


class QuantError(ValueError):
    pass


def parse(spec: str) -> Spec:
    """`CLASS=FORMAT[,CLASS=FORMAT...]`, aliases expanded, applied left to right; a QuantError names an unknown class
    or format."""
    out: Spec = {}
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        cls, sep, fmt = item.partition("=")
        if not sep:
            raise QuantError(f"quant {item!r}: need CLASS=FORMAT")
        if fmt not in rtn.FORMATS:
            raise QuantError(f"unknown quant format {fmt!r}: {', '.join(rtn.FORMATS)}")
        if cls in ALIASES:
            out.update(dict.fromkeys(ALIASES[cls], fmt))
        elif cls in CLASSES:
            out[cls] = fmt
        else:
            raise QuantError(f"unknown quant class {cls!r}: {', '.join((*CLASSES, *ALIASES))}")
    return out


def resolve(spec: Spec) -> Spec:
    """Every class with its format, bf16 where the spec names none."""
    return {c: spec.get(c, "bf16") for c in CLASSES}


def classify(model: nn.Module) -> dict[str, str | tuple[str, str]]:
    """{parameter name: weight class, (gate, up) for gate_up_proj, `engram` for the n-gram table, or a NEVER label}
    for every parameter of the CausalLM `model`. A parameter it cannot place raises."""
    out: dict[str, str | tuple[str, str]] = {}
    for mname, module in model.named_modules():
        for attr, _ in module.named_parameters(recurse=False):
            name = f"{mname}.{attr}" if mname else attr
            if isinstance(module, _NORMS):
                out[name] = "norm"
                continue
            if isinstance(module, nn.Conv1d):
                out[name] = "conv1d"
                continue
            cls = _OWNED.get((type(module), attr))
            if cls is None and attr in ("weight", "bias") and "." in mname:
                parent_name, child = mname.rsplit(".", 1)
                cls = _OWNED.get((type(model.get_submodule(parent_name)), child))
            elif cls is None and attr == "weight":
                cls = _OWNED.get((type(model), mname))
            if cls is None:
                raise QuantError(f"parameter {name} ({type(module).__name__}) has no quant class")
            out[name] = cls
    return out


def _fake(w: torch.Tensor, fmt: str) -> torch.Tensor:
    return w if fmt == "bf16" else rtn.fake(w, fmt)


def _exact_in_bf16(fmts) -> bool:
    return all(f not in ("q8_0", "iq4_nl") for f in fmts)


def weight_transform(spec: Spec, classes: dict[str, str | tuple[str, str]]) -> Callable:
    """The Teacher's weight transform of `spec`: (name, pristine bf16) -> the fake values (bf16 when exact in bf16,
    else fp32) or None when the tensor's classes are all bf16."""

    def transform(name: str, w: torch.Tensor) -> torch.Tensor | None:
        cls = classes.get(name)
        if cls is None or cls in NEVER or cls == "engram":
            return None
        if isinstance(cls, tuple):
            gate, up = spec.get(cls[0], "bf16"), spec.get(cls[1], "bf16")
            if gate == up == "bf16":
                return None
            half = w.shape[-2] // 2
            parts = ((slice(None, half), gate), (slice(half, None), up))
        else:
            fmt = spec.get(cls, "bf16")
            if fmt == "bf16":
                return None
            parts = ((slice(None), fmt),)
        out = torch.empty_like(w, dtype=torch.bfloat16 if _exact_in_bf16(f for _, f in parts) else torch.float32)
        step = max(1, SLICE_ELEMENTS // max(1, w[0].numel()))
        for g in range(0, w.shape[0], step):
            sel = slice(g, g + step)
            for rows, fmt in parts:
                out[sel][..., rows, :] = _fake(w[sel][..., rows, :], fmt)
        return out

    return transform


class QuantCache(DynamicCache):
    """A DynamicCache storing K and V (`kv`) and the pooled index keys (`index_keys`) in their formats' fake
    values, in the dtype they come in: every read, also of the same chunk, sees the stored form."""

    def __init__(self, config, kv: str = "bf16", index_keys: str = "bf16"):
        super().__init__(config=config)
        self.kv_format, self.index_keys_format = kv, index_keys

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.kv_format != "bf16":
            key_states = rtn.fake(key_states, self.kv_format).to(key_states.dtype)
            value_states = rtn.fake(value_states, self.kv_format).to(value_states.dtype)
        return super().update(key_states, value_states, layer_idx, *args, **kwargs)

    def update_compressed_states(self, states, layer_idx, *args, **kwargs):
        if self.index_keys_format != "bf16":
            states = rtn.fake(states, self.index_keys_format).to(states.dtype)
        return super().update_compressed_states(states, layer_idx, *args, **kwargs)


def engram_hooks(model: nn.Module, fmt: str) -> list[torch.utils.hooks.RemovableHandle]:
    """Forward hooks on every n-gram table's lookup: the gathered rows (bf16, on the table's device) -> their fake
    values (fp32; the engram part's exit cast follows). Equal to quantizing the table, since blocks lie in a row."""
    if fmt == "bf16":
        return []
    return [
        m.ngram_embedding.register_forward_hook(lambda mod, args, out: rtn.fake(out, fmt))
        for m in model.modules()
        if isinstance(m, M.Qwen4MoeTextNGramEmbedding)
    ]
