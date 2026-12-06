# SPDX-License-Identifier: Apache-2.0
"""The golden points and where HF's Qwen4 computes them (docs/REFDATA.md § Qwen golden data).

A point's site is data: a module output or input by index, at a module path relative to the decoder layer (or, for
the top points, the text model; "" is the module itself, `mixer` is the layer's `linear_attn` or `self_attn`), or
one of two kinds `attach` cannot hook: `cache` (read from the cache after a call) and `driver` (the call's ids, and
the head the capture runs itself). `attach` registers ordinary forward hooks and pre-hooks, so they run after the
Teacher's own (its cast hooks are prepended; embed_tokens' move to the device is registered first).
"""

import dataclasses
from collections.abc import Callable

import torch

# a text config dict (config.json's text_config) -> one row's shape
Shape = Callable[[dict], tuple[int, ...]]
TIERS = ("core", "kv", "top")
WHERE = ("every", "gdn", "qsa", "engram", "top")


@dataclasses.dataclass(frozen=True)
class Point:
    """`tier` (`core`, `kv`, `top`), `where` (`every`, `gdn`, `qsa`, `engram`, `top`), `dtype`, `shape(cfg)` (the
    per-row shape) and `site`: ("out" | "in", module path, index), ("cache", "keys" | "values") or ("driver", what)."""

    tier: str
    where: str
    dtype: torch.dtype
    shape: Shape
    site: tuple


def _hidden(c):
    return (c["hidden_size"],)


def _stream(c):
    return (c["hc_count"] * c["hidden_size"],)


def _hc(c):
    return (c["hc_count"],)


def _picks(c):
    return (c["num_experts_per_tok"],)


def _kv(c):
    return (c["num_key_value_heads"], c["head_dim"])


F32, I64 = torch.float32, torch.int64


def _core(where, shape, site, dtype=F32):
    return Point("core", where, dtype, shape, site)


POINTS: dict[str, Point] = {
    "in": _core("every", _stream, ("in", "", 0)),
    "attn.x": _core("every", _hidden, ("out", "attn_hyper_connection", 0)),
    "attn.post": _core("every", _hc, ("out", "attn_hyper_connection", 2)),
    "attn.y": _core("every", _hidden, ("out", "mixer", 0)),
    "mid": _core("every", _stream, ("in", "mlp_hyper_connection", 0)),
    "ffn.x": _core("every", _hidden, ("out", "mlp_hyper_connection", 0)),
    "ffn.post": _core("every", _hc, ("out", "mlp_hyper_connection", 2)),
    "router.logits": _core("every", lambda c: (c["num_experts"],), ("out", "mlp.gate", 0)),
    "router.weights": _core("every", _picks, ("out", "mlp.gate", 1)),
    "router.picks": _core("every", _picks, ("out", "mlp.gate", 2), I64),
    "shared.out": _core("every", _hidden, ("out", "mlp.shared_expert", 0)),
    "shared.gate": _core("every", lambda c: (1,), ("out", "mlp.shared_expert_gate", 0)),
    "routed.out": _core("every", _hidden, ("out", "mlp.experts", 0)),
    "ffn.y": _core("every", _hidden, ("out", "mlp", 0)),
    "out": _core("every", _stream, ("out", "", 0)),
    "engram.ids": _core(
        "engram",
        lambda c: ((c["ngram_size"] - 1) * c["heads_per_ngram"],),
        ("in", "ple.ple_embedding.ngram_embedding", 0),
        I64,
    ),
    "engram.rows": _core("engram", lambda c: (c["ple_embed_dim"],), ("out", "ple.ple_embedding", 0)),
    "engram.key": _core("engram", _stream, ("out", "ple.norm_key", 0)),
    "engram.query": _core("engram", _stream, ("out", "ple.norm_query", 0)),
    "engram.value": _core("engram", _hidden, ("out", "ple.value_proj", 0)),
    "engram.gated": _core("engram", _stream, ("in", "ple.norm_conv", 0)),
    "engram.conv_in": _core("engram", _stream, ("out", "ple.norm_conv", 0)),
    "engram.out": _core("engram", _stream, ("out", "ple", 0)),
    "qsa.k": Point("kv", "qsa", F32, _kv, ("cache", "keys")),
    "qsa.v": Point("kv", "qsa", F32, _kv, ("cache", "values")),
    "ids": Point("top", "top", I64, lambda c: (), ("driver", "ids")),
    "embed": Point("top", "top", F32, _hidden, ("out", "embed_tokens", 0)),
    "final.x": Point("top", "top", F32, _hidden, ("out", "hyper_connection_mixer", 0)),
    "logits": Point("top", "top", F32, lambda c: (c["vocab_size"],), ("driver", "logits")),
    "argmax": Point("top", "top", I64, lambda c: (), ("driver", "argmax")),
}


def _module(teacher, layer: int | None, path: str) -> torch.nn.Module:
    text = teacher.model.model
    module = text if layer is None else text.layers[layer]
    for part in path.split(".") if path else ():
        if part == "mixer":
            part = "linear_attn" if hasattr(module, "linear_attn") else "self_attn"
        module = getattr(module, part, None)
        if module is None:
            raise ValueError(f"layer {layer} has no {path}")
    return module


def _replaced(value, index: int, new: torch.Tensor):
    if isinstance(value, tuple):
        return (*value[:index], new, *value[index + 1 :])
    return new


def attach(teacher, layer: int | None, name: str, fn: Callable[[torch.Tensor], torch.Tensor | None]):
    """Installs fn(value) at the point's site in `layer` (None for a top point): None observes, a tensor replaces
    the value. Returns the hook's handle (`remove()` undoes it). A point read from the cache or made by the driver
    is not a hook (ValueError), nor is a site the layer lacks."""
    point = POINTS[name]
    kind, path, index = (*point.site, None)[:3]
    if kind not in ("out", "in"):
        raise ValueError(f"{name}: not a hook (its site is the {kind})")
    if (layer is None) != (point.where == "top"):
        raise ValueError(f"{name}: " + ("a top point takes no layer" if point.where == "top" else "needs a layer"))
    module = _module(teacher, layer, path)
    if kind == "out":

        def hook(m, args, output):
            value = output[index] if isinstance(output, tuple) else output
            new = fn(value)
            return None if new is None else _replaced(output, index, new)

        return module.register_forward_hook(hook)

    def pre(m, args):
        new = fn(args[index])
        return None if new is None else _replaced(args, index, new)

    return module.register_forward_pre_hook(pre)
