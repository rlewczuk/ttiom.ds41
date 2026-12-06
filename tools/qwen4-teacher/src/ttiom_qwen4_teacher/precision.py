# SPDX-License-Identifier: Apache-2.0
"""Precision parts: which modules of HF's Qwen4 a part is, its dtype, and the cast hooks that keep a part in fp32
inside bf16 compute (docs/REFDATA.md § Qwen Teacher).

A part in fp32 has its weights upcast, its floating inputs cast to fp32 at its entry and its floating outputs cast to
the stream's dtype at its exit: fp32 when `hc` is fp32, else bf16. `--compute fp32` is bf16 with every part fp32, so
nothing is rounded to bf16 on the way. The RoPE tables are computed in fp32 and cast at each part's entry.
"""

import dataclasses
from collections.abc import Callable, Iterable

import torch
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

PARTS = ("hc", "qsa", "indexer", "router", "gdn", "moe", "engram", "head")

# The module classes of each part (head is lm_head, applied by Teacher itself). A parameter belongs to the part of
# its innermost enclosing part module; embed_tokens' output is the stream, so it takes hc's dtype.
PART_CLASSES: dict[str, type[nn.Module]] = {
    "hc": M.Qwen4MoeTextGatedResidual,
    "qsa": M.Qwen4MoeTextAttention,
    "indexer": M.Qwen4MoeTextQSAIndexer,
    "router": M.Qwen4MoeTextTopKRouter,
    "gdn": M.Qwen4MoeTextGatedDeltaNet,
    "moe": M.Qwen4MoeTextSparseMoeBlock,
    "engram": M.Qwen4MoeTextPLELayer,
}


@dataclasses.dataclass(frozen=True, init=False)
class Precision:
    """`Precision("fp32")`: the Teacher. `Precision("bf16", fp32={"hc"})`: bf16 compute with the named parts fp32
    ("all" names every part). Normalised, so Precision("fp32") == Precision("bf16", fp32="all")."""

    fp32: frozenset[str]

    def __init__(self, compute: str = "fp32", fp32: str | Iterable[str] = ()):
        if compute not in ("fp32", "bf16"):
            raise ValueError(f"compute {compute!r}: fp32 or bf16")
        names = {fp32} if isinstance(fp32, str) else set(fp32)
        unknown = sorted(names - {*PARTS, "all"})
        if unknown:
            raise ValueError(f"unknown precision parts {unknown}: {', '.join(PARTS)} or all")
        if compute == "fp32" or "all" in names:
            names = set(PARTS)
        object.__setattr__(self, "fp32", frozenset(names))

    def dtype(self, part: str) -> torch.dtype:
        if part not in PARTS:
            raise ValueError(f"unknown precision part {part!r}")
        return torch.float32 if part in self.fp32 else torch.bfloat16

    @property
    def stream(self) -> torch.dtype:
        """The residual stream's dtype between layers, and every part's exit dtype."""
        return self.dtype("hc")

    def __str__(self) -> str:
        if self.fp32 == set(PARTS):
            return "fp32"
        return "bf16" + (f"+fp32:{','.join(p for p in PARTS if p in self.fp32)}" if self.fp32 else "")

    @classmethod
    def parse(cls, text: str) -> "Precision":
        """The inverse of str: `fp32`, `bf16` or `bf16+fp32:P[,P...]` (P in PARTS, any order, each once). Anything
        else is a ValueError naming the text."""
        if text in ("fp32", "bf16"):
            return cls(text)
        head, sep, tail = text.partition("+fp32:")
        names = tail.split(",")
        if head != "bf16" or not sep or not all(n in PARTS for n in names) or len(set(names)) != len(names):
            raise ValueError(f"precision {text!r}: fp32, bf16 or bf16+fp32:PART[,PART...] with PART in {PARTS}")
        return cls("bf16", fp32=names)


def param_parts(model: nn.Module) -> dict[str, str]:
    """{parameter name: part} for every parameter of the CausalLM `model` (names as in named_parameters()). A
    parameter in no part raises: a new module class must be given a part before it is computed in some dtype."""
    owner: dict[str, str] = {}
    for name, module in model.named_modules():
        for part, cls in PART_CLASSES.items():
            if isinstance(module, cls):
                owner[name] = part
    out = {}
    for name, _ in model.named_parameters():
        if name == "lm_head.weight":
            out[name] = "head"
            continue
        if name.endswith("embed_tokens.weight"):
            out[name] = "hc"
            continue
        prefix = name.rsplit(".", 1)[0]
        while prefix and prefix not in owner:
            prefix = prefix.rsplit(".", 1)[0] if "." in prefix else ""
        if not prefix:
            raise ValueError(f"parameter {name} belongs to no precision part")
        out[name] = owner[prefix]
    return out


def _cast(x, dtype: torch.dtype):
    """Floating tensors in x (nested tuples and lists too) cast to dtype; everything else unchanged."""
    if isinstance(x, torch.Tensor):
        return x.to(dtype) if x.is_floating_point() and x.dtype != dtype else x
    if isinstance(x, tuple) and not hasattr(x, "_fields"):
        return tuple(_cast(v, dtype) for v in x)
    if isinstance(x, list):
        return [_cast(v, dtype) for v in x]
    if isinstance(x, dict):
        return {k: _cast(v, dtype) for k, v in x.items()}
    return x


def _entry(dtype: torch.dtype) -> Callable:
    def hook(module, args, kwargs):
        return _cast(args, dtype), _cast(kwargs, dtype)

    return hook


def _exit(dtype: torch.dtype) -> Callable:
    def hook(module, args, output):
        return _cast(output, dtype)

    return hook


def install(model: nn.Module, precision: Precision) -> list[torch.utils.hooks.RemovableHandle]:
    """The cast hooks of `precision` on the CausalLM `model`, registered first (prepend), so caller hooks see inputs
    in their part's dtype. Returns the handles; removing them undoes this."""
    handles = []

    def pre(module, hook):
        handles.append(module.register_forward_pre_hook(hook, prepend=True, with_kwargs=True))

    def post(module, hook):
        handles.append(module.register_forward_hook(hook, prepend=True))

    stream = precision.stream
    rope: dict[str, tuple] = {}
    for module in model.modules():
        if isinstance(module, M.Qwen4MoeTextRotaryEmbedding):
            # fp32 tables: the rotary module returns cos/sin in its input's dtype; the indexer takes them from here,
            # since its parent (qsa) has already cast its own copy to qsa's dtype
            handles.append(module.register_forward_pre_hook(lambda m, a: (a[0].float(), *a[1:]), prepend=True))
            handles.append(module.register_forward_hook(lambda m, a, o: rope.update(tables=o), prepend=True))
        elif isinstance(module, M.Qwen4MoeTextQSAIndexer):
            dtype = precision.dtype("indexer")

            def indexer_entry(m, args, kwargs, dtype=dtype):
                if "position_embeddings" in kwargs and "tables" in rope:
                    kwargs = {**kwargs, "position_embeddings": rope["tables"]}
                return _cast(args, dtype), _cast(kwargs, dtype)

            pre(module, indexer_entry)
            post(module, _exit(stream))
        elif isinstance(module, M.Qwen4MoeTextExperts):
            pre(module, _entry(precision.dtype("moe")))  # top_k_weights come from the router, in the stream's dtype
        elif isinstance(module, M.Qwen4MoeTextNGramEmbedding):
            post(module, _exit(precision.dtype("engram")))  # the bf16 table lookup, into engram's dtype
        else:
            for part, cls in PART_CLASSES.items():
                if isinstance(module, cls):
                    pre(module, _entry(precision.dtype(part)))
                    post(module, _exit(stream))
    return handles
