# SPDX-License-Identifier: Apache-2.0
"""The golden points and where HF's Qwen4 computes them (docs/REFDATA.md § Qwen golden data).

A point's site is data: a module output or input by index, at a module path relative to the decoder layer (or, for
the top points, the text model; "" is the module itself, `mixer` is the layer's `linear_attn` or `self_attn`); a
module-level function HF's layer calls by name (`fn`: an argument or output of a function of `modeling_qwen4_moe`,
or of the attention function registered under `qsa.NAME`); or one of two kinds `attach` cannot hook: `cache` (read
from the cache after a call) and `driver` (the call's ids, and the head the capture runs itself). `attach` registers
ordinary forward hooks and pre-hooks, so they run after the Teacher's own (its cast hooks are prepended;
embed_tokens' move to the device is registered first).

A function site's wrapper is installed while some point of it is attached, and the original is put back when the
last handle is removed. A forward pre-hook on the function's owner module (the layer's mixer or indexer) tells the
wrapper which layer calls it, so the wrapper only touches the layers attached and passes straight through elsewhere.

`ABSENT` and `DERIVED` name the points of docs/REFDATA.md § Qwen golden data that no set stores, with the reason.
"""

import dataclasses
import inspect
from collections.abc import Callable

import torch
from transformers import AttentionInterface
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import qsa

# a text config dict (config.json's text_config) -> one row's shape
Shape = Callable[[dict], tuple[int, ...]]
TIERS = ("core", "kv", "top", "all")
WHERE = ("every", "gdn", "qsa", "engram", "top")


@dataclasses.dataclass(frozen=True)
class Point:
    """`tier` (`core`, `kv`, `top`, `all`), `where` (`every`, `gdn`, `qsa`, `engram`, `top`), `dtype`, `shape(cfg)`
    (the per-row shape; with `by_end`, `shape(cfg, end)`, end being the file's end) and `site`: ("out" | "in",
    module path, index), ("fn", owner path, function names, "in" | "out", argument name or output index (None: the
    result itself)), ("cache", "keys" | "values") or ("driver", what). `view(value, config)`, if any, is applied
    to the site's value before `attach`'s fn sees it (HF's text config); such a point only observes."""

    tier: str
    where: str
    dtype: torch.dtype
    shape: Callable[..., tuple[int, ...]]
    site: tuple
    view: Callable | None = None
    by_end: bool = False

    def dims(self, cfg: dict, end: int | None = None) -> tuple[int, ...]:
        """The per-row shape in a file ending at `end` (only `by_end` points use it)."""
        return self.shape(cfg, end) if self.by_end else self.shape(cfg)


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


F32, I32, I64 = torch.float32, torch.int32, torch.int64


def _core(where, shape, site, dtype=F32):
    return Point("core", where, dtype, shape, site)


def _all(where, shape, site, dtype=F32, view=None):
    return Point("all", where, dtype, shape, site, view)


def _key_dim(c):
    return c["linear_num_key_heads"] * c["linear_key_head_dim"]


def _value_dim(c):
    return c["linear_num_value_heads"] * c["linear_value_head_dim"]


def _v_heads(c):
    return (c["linear_num_value_heads"],)


def _gdn_k(c):
    return (c["linear_num_key_heads"], c["linear_key_head_dim"])


def _gdn_v(c):
    return (c["linear_num_value_heads"], c["linear_value_head_dim"])


def _heads(c):
    return (c["num_attention_heads"], c["head_dim"])


def _heads_flat(c):
    return (c["num_attention_heads"] * c["head_dim"],)


def _gate(value, config):
    """q_proj's output [.., heads · 2 · head_dim] -> the gate half of each head, as HF's view and chunk."""
    return value.view(*value.shape[:-1], -1, 2 * config.head_dim)[..., config.head_dim :]


GDN_RULES = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule")
SELECT = ("select_compression_indices",)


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
    **{
        f"{h}.gr.{part}": Point("all", "every", F32, shape, ("out", f"{gr}.{module}", 0))
        for h, gr in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection"))
        for part, module, shape in (
            ("norm", "hc_norm", _stream),
            ("down", "input_mix_weight_down", lambda c: (c["hc_lowrank"],)),
            ("up", "input_mix_weight_up", _stream),
            ("inject", "block_inject_weight", _hc),
        )
    },
    "gdn.qkv": _all("gdn", lambda c: (2 * _key_dim(c) + _value_dim(c),), ("out", "mixer.in_proj_qkv", 0)),
    "gdn.z": _all("gdn", lambda c: (_value_dim(c),), ("out", "mixer.in_proj_z", 0)),
    "gdn.a": _all("gdn", _v_heads, ("out", "mixer.in_proj_a", 0)),
    "gdn.b": _all("gdn", _v_heads, ("out", "mixer.in_proj_b", 0)),
    "gdn.q": _all("gdn", _gdn_k, ("fn", "mixer", GDN_RULES, "in", "query")),
    "gdn.k": _all("gdn", _gdn_k, ("fn", "mixer", GDN_RULES, "in", "key")),
    "gdn.v": _all("gdn", _gdn_v, ("fn", "mixer", GDN_RULES, "in", "value")),
    "gdn.g": _all("gdn", _v_heads, ("fn", "mixer", GDN_RULES, "in", "g")),
    "gdn.beta": _all("gdn", _v_heads, ("fn", "mixer", GDN_RULES, "in", "beta")),
    "gdn.core": _all("gdn", _gdn_v, ("fn", "mixer", GDN_RULES, "out", 0)),
    "gdn.normed": _all("gdn", lambda c: (_value_dim(c),), ("in", "mixer.out_proj", 0)),
    "qsa.q_normed": _all("qsa", _heads, ("out", "mixer.q_norm", 0)),
    "qsa.k_normed": _all("qsa", _kv, ("out", "mixer.k_norm", 0)),
    "qsa.q": _all("qsa", _heads, ("fn", "mixer", (qsa.NAME,), "in", "query"), view=lambda v, c: v.transpose(1, 2)),
    "qsa.gate": _all("qsa", _heads_flat, ("out", "mixer.q_proj", 0), view=_gate),
    "qsa.attn": _all("qsa", _heads, ("fn", "mixer", (qsa.NAME,), "out", 0)),
    "qsa.gated": _all("qsa", _heads_flat, ("in", "mixer.o_proj", 0)),
    "indexer.qk": _all(
        "qsa",
        lambda c: ((c["indexer_n_heads"] + c["indexer_kv_heads"]) * c["indexer_head_dim"],),
        ("out", "mixer.indexer.index_qk_proj", 0),
    ),
    "indexer.q_normed": _all(
        "qsa", lambda c: (c["indexer_n_heads"], c["indexer_head_dim"]), ("out", "mixer.indexer.q_layernorm", 0)
    ),
    # HF's width at the file's last call: the blocks of `end` positions (rows of earlier calls padded with 0)
    "indexer.scores": Point(
        "all",
        "qsa",
        F32,
        lambda c, end: (-(-end // c["indexer_compress_ratio"]),),
        ("fn", "mixer.indexer", SELECT, "in", "scores"),
        by_end=True,
    ),
    "indexer.topk": _all(
        "qsa",
        lambda c: (c["indexer_budget"] + c["indexer_compress_ratio"] - 1,),
        ("fn", "mixer.indexer", SELECT, "out", None),
        I32,
    ),
    "qsa.k": Point("kv", "qsa", F32, _kv, ("cache", "keys")),
    "qsa.v": Point("kv", "qsa", F32, _kv, ("cache", "values")),
    "ids": Point("top", "top", I64, lambda c: (), ("driver", "ids")),
    "embed": Point("top", "top", F32, _hidden, ("out", "embed_tokens", 0)),
    "final.x": Point("top", "top", F32, _hidden, ("out", "hyper_connection_mixer", 0)),
    "logits": Point("top", "top", F32, lambda c: (c["vocab_size"],), ("driver", "logits")),
    "argmax": Point("top", "top", I64, lambda c: (), ("driver", "argmax")),
}


ALL_QSA = tuple(p for p, point in POINTS.items() if point.tier == "all" and point.where == "qsa")


@dataclasses.dataclass(frozen=True)
class StatePoint:
    """A state point of docs/REFDATA.md § Qwen golden data: `where` (`gdn`, `engram`, `qsa`), `dtype`, `shape(cfg,
    R)` (HF's cached layout without B), `read(cache, layer, R, ratio)` (the cached tensor at R, B included),
    `write(cache, layer, s, R, ratio)` (`restore`'s setter call on a fresh layer; `s` the state file's tensors; None:
    another point's write sets it) and the `get` and `set` calls naming `read` and `write` in the manifest's
    `cache_layout`."""

    where: str
    dtype: torch.dtype
    shape: Callable[[dict, int], tuple[int, ...]]
    read: Callable
    write: Callable | None
    get: str
    set: str


def _rotary(c) -> int:
    """The width of the model's one RoPE table."""
    return int(c["head_dim"] * (c.get("rope_parameters") or {}).get("partial_rotary_factor", 1.0))


def _engram_conv_width(c) -> int:
    return (c.get("ple_conv_kernel_size", 4) - 1) * c["ngram_size"]


def _set_conv(name: str, idx: int) -> Callable:
    def write(cache, layer, s, R, ratio):
        x = s[name]
        cache.update_conv_state(x[None], layer, state_idx=idx, conv_kernel_size=x.size(-1))

    return write


def _set_indexer(cache, layer, s, R, ratio):
    cache.update_compressed_states(
        s["indexer.keys"][None], layer, None, R, group_size=ratio, name="indexer", tail=s["indexer.tail"][None]
    )


# in `restore`'s order: a GDN layer's conv state first (it sets the layer's device)
STATE: dict[str, StatePoint] = {
    "gdn.conv": StatePoint(
        "gdn",
        F32,
        lambda c, R: (2 * _key_dim(c) + _value_dim(c), c["linear_conv_kernel_dim"]),
        lambda cache, layer, R, ratio: cache.get_conv_state(layer, 0),
        _set_conv("gdn.conv", 0),
        "get_conv_state(l, 0)",
        "update_conv_state(x[None], l, state_idx=0, conv_kernel_size=w)",
    ),
    "gdn.state": StatePoint(
        "gdn",
        F32,
        lambda c, R: (c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]),
        lambda cache, layer, R, ratio: cache.get_recurrent_state(layer, 0),
        lambda cache, layer, s, R, ratio: cache.update_recurrent_state(s["gdn.state"][None], layer, state_idx=0),
        "get_recurrent_state(l, 0)",
        "update_recurrent_state(x[None], l, state_idx=0)",
    ),
    "engram.conv": StatePoint(
        "engram",
        F32,
        lambda c, R: (c["hc_count"] * c["hidden_size"], _engram_conv_width(c)),
        lambda cache, layer, R, ratio: cache.get_conv_state(layer, 1),
        _set_conv("engram.conv", 1),
        "get_conv_state(l, 1)",
        "update_conv_state(x[None], l, state_idx=1, conv_kernel_size=w)",
    ),
    "engram.history": StatePoint(
        "engram",
        I64,
        lambda c, R: (c["ngram_size"] - 1,),
        lambda cache, layer, R, ratio: cache.get_conv_state(layer, 2),
        _set_conv("engram.history", 2),
        "get_conv_state(l, 2)",
        "update_conv_state(x[None], l, state_idx=2, conv_kernel_size=w)",
    ),
    # HF keeps more rows than R // ratio (a partial group's pool and capacity padding), which the next call
    # overwrites before it reads them
    "indexer.keys": StatePoint(
        "qsa",
        F32,
        lambda c, R: (R // c["indexer_compress_ratio"], c["indexer_head_dim"]),
        lambda cache, layer, R, ratio: cache.layers[layer].compressed_states["indexer"][:, : R // ratio],
        _set_indexer,
        'layers[l].compressed_states["indexer"][:, : R // ratio]',
        'update_compressed_states(x[None], l, mask, R, group_size=ratio, name="indexer", tail=tail[None])',
    ),
    "indexer.tail": StatePoint(
        "qsa",
        F32,
        lambda c, R: (c["indexer_compress_ratio"], c["indexer_head_dim"] + 2 * _rotary(c)),
        lambda cache, layer, R, ratio: cache.get_compression_tail(layer, "indexer"),
        None,
        'get_compression_tail(l, "indexer")',
        "the tail= argument of indexer.keys' update_compressed_states",
    ),
}

ABSENT = {
    "routed.each": "HF's grouped expert kernel has no per-expert site",
    "indexer.q": "the indexer's q after RoPE: HF applies RoPE inline after q_layernorm",
}
DERIVED = {
    "router.probs": "fp32 softmax of router.logits",
    "indexer.blocks": "indexer.topk's first budget entries >= 0, divided by the compress ratio (4)",
    "attn.gr.in": "the attention GR's input: in + engram.out at the Engram layer, in elsewhere",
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


def _replaced(value, index: int | None, new: torch.Tensor):
    if isinstance(value, tuple) and index is not None:
        return (*value[:index], new, *value[index + 1 :])
    return new


def _function(name: str) -> Callable:
    """The object HF's layer calls under `name`: a modeling_qwen4_moe global, or the registered attention function."""
    return ALL_ATTENTION_FUNCTIONS[name] if name == qsa.NAME else getattr(M, name)


def _install(name: str, fn: Callable) -> None:
    if name == qsa.NAME:
        AttentionInterface.register(name, fn)
    else:
        setattr(M, name, fn)


class _FnSite:
    """The wrappers of one function site (a names tuple): the originals, the layer its owner is running (None
    outside), the calls in that owner forward and the attached (direction, key, view, fn) per layer."""

    def __init__(self, names: tuple[str, ...]):
        self.names = names
        self.originals = {n: _function(n) for n in names}
        self.current: int | None = None
        self.calls = 0
        self.attached: dict[int, list] = {}
        for n in names:
            _install(n, self._wrapper(n, self.originals[n]))

    def restore(self):
        for n, fn in self.originals.items():
            _install(n, fn)

    def _wrapper(self, name: str, original: Callable) -> Callable:
        signature = _signature(original)

        def wrapper(*args, **kwargs):
            hooks = self.attached.get(self.current) if self.current is not None else None
            if not hooks:
                return original(*args, **kwargs)
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError(f"{name}: a second call in one forward of layer {self.current}'s owner")
            bound = signature.bind(*args, **kwargs)
            for direction, key, view, fn, config in hooks:
                if direction == "in":
                    new = _apply(fn, bound.arguments[key], view, config)
                    if new is not None:
                        bound.arguments[key] = new
            out = original(*bound.args, **bound.kwargs)
            for direction, key, view, fn, config in hooks:
                if direction == "out":
                    value = out if key is None else out[key]
                    new = _apply(fn, value, view, config)
                    if new is not None:
                        out = _replaced(out, key, new)
            return out

        return wrapper


_FN_SITES: dict[tuple[str, ...], _FnSite] = {}


def _delta_rule(query, key, value, g, beta, *args, **kwargs):
    """The leading parameters of HF's torch_*_gated_delta_rule, for binding their calls' arguments."""


def _signature(fn: Callable) -> inspect.Signature:
    """fn's signature; HF's kernel-hub wrapper of a delta rule (an nn.Module taking (*args, **kwargs)) gets the
    reference function's leading parameters."""
    signature = inspect.signature(fn)
    if all(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in signature.parameters.values()):
        return inspect.signature(_delta_rule)
    return signature


def _apply(fn, value, view, config):
    new = fn(value if view is None else view(value, config))
    if new is not None and view is not None:
        raise ValueError("a point with a view only observes: its fn must return None")
    return new


class _Handle:
    """Undoes an `attach` (once)."""

    def __init__(self, undo: list[Callable[[], None]]):
        self._undo = undo

    def remove(self):
        undo, self._undo = self._undo, []
        for u in reversed(undo):
            u()


def _attach_fn(teacher, layer: int, point: Point, fn) -> _Handle:
    _, owner_path, names, direction, key = point.site
    owner = _module(teacher, layer, owner_path)
    site = _FN_SITES.get(names)
    if site is None:
        site = _FN_SITES[names] = _FnSite(names)
    entry = (direction, key, point.view, fn, teacher.model.model.config)
    site.attached.setdefault(layer, []).append(entry)

    def enter(m, args):
        site.current, site.calls = layer, 0

    def leave(m, args, output):
        site.current = None

    # always_call: a forward that raises must not leave `current` set for the next forward's other owners
    hooks = [owner.register_forward_pre_hook(enter), owner.register_forward_hook(leave, always_call=True)]

    def undo():
        for h in hooks:
            h.remove()
        site.attached[layer].remove(entry)
        if not site.attached[layer]:
            del site.attached[layer]
        if not site.attached:
            site.restore()
            del _FN_SITES[names]

    return _Handle([undo])


def attach(teacher, layer: int | None, name: str, fn: Callable[[torch.Tensor], torch.Tensor | None]):
    """Installs fn(value) at the point's site in `layer` (None for a top point): None observes, a tensor replaces
    the value (not for a point with a view: ValueError when it returns one). Returns the handle (`remove()` undoes
    it; the last handle of a function site puts the original function back). A point read from the cache or made by
    the driver is not a hook (ValueError), nor is a site the layer lacks.

    `Teacher.configure()` re-registers the QSA attention function, which drops a wrapper installed before it:
    attach after configuring."""
    point = POINTS[name]
    kind = point.site[0]
    if kind not in ("out", "in", "fn"):
        raise ValueError(f"{name}: not a hook (its site is the {kind})")
    if (layer is None) != (point.where == "top"):
        raise ValueError(f"{name}: " + ("a top point takes no layer" if point.where == "top" else "needs a layer"))
    if point.where in ("gdn", "qsa") and hasattr(_module(teacher, layer, ""), "linear_attn") != (point.where == "gdn"):
        raise ValueError(f"{name}: layer {layer} is not a {point.where} layer")
    if kind == "fn":
        return _attach_fn(teacher, layer, point, fn)
    _, path, index = point.site
    module = _module(teacher, layer, path)
    config = teacher.model.model.config
    if kind == "out":

        def hook(m, args, output):
            value = output[index] if isinstance(output, tuple) else output
            new = _apply(fn, value, point.view, config)
            return None if new is None else _replaced(output, index, new)

        return module.register_forward_hook(hook)

    def pre(m, args):
        new = _apply(fn, args[index], point.view, config)
        return None if new is None else _replaced(args, index, new)

    return module.register_forward_pre_hook(pre)
