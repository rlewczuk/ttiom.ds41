# SPDX-License-Identifier: Apache-2.0
"""`restore`: HF's cache at a state position R, rebuilt from a set's `state/{R}` files and its `kv` rows [0, R)
(docs/REFDATA.md § Qwen golden data, the manifest's `cache_layout`).

Each layer is filled through HF's own setters. On a fresh layer, each setter's first-update branch stores the given
tensor (`update_conv_state` and `update_recurrent_state` copy it into a zeroed state of its shape,
`update_compressed_states` keeps it); `update_conv_state` also adds the state's width to the layer's counter, which is
then set to R.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import DynamicCache

from ttiom_qwen4_teacher.golden.sites import STATE


def _kv_rows(set_dir: Path, layer: int, R: int) -> tuple[torch.Tensor, torch.Tensor]:
    """qsa.k and qsa.v of `layer`, rows [0, R) gathered from the prefill and decode files by first_pos, as
    [1, kv_heads, R, head_dim]."""
    stem = f"L{layer:02d}.safetensors"
    out = []
    for name in ("qsa.k", "qsa.v"):
        parts = []
        for path in [set_dir / "prefill" / stem, *sorted((set_dir / "decode").glob(f"*/{stem}"))]:
            with safe_open(path, "pt") as f:
                meta = f.metadata()
                if name in f.keys():
                    parts.append((int(meta.get(f"first_pos.{name}", meta["first_pos"])), f.get_tensor(name)))
        parts.sort(key=lambda p: p[0])
        at = 0
        for first, t in parts:
            if first != at:
                raise ValueError(f"{set_dir}: {name} at layer {layer} has no rows [{at}, {first})")
            at += t.size(0)
        if at < R:
            raise ValueError(f"{set_dir}: {name} at layer {layer} has {at} rows, R = {R}")
        rows = torch.cat([t for _, t in parts])[:R]  # [R, kv_heads, d]
        out.append(rows.transpose(0, 1)[None].contiguous())
    return out[0], out[1]


def restore(set_dir: Path | str, R: int, model) -> DynamicCache:
    """A `DynamicCache` for `model` (the Teacher's CausalLM) holding the set's state at R, on the CPU: the next
    calls from R reproduce the set's rows bitwise."""
    set_dir = Path(set_dir)
    manifest = json.loads((set_dir / "manifest.json").read_text())
    if R not in manifest["state_at"]:
        raise ValueError(f"{set_dir}: no state at {R}; state_at {manifest['state_at']}")
    layout = manifest["cache_layout"]
    ratio = model.config.get_text_config().indexer_compress_ratio
    cache = DynamicCache(config=model.config)
    for layer in layout["kv"]["layers"]:
        cache.update(*_kv_rows(set_dir, layer, R), layer)
    for path in sorted((set_dir / "state" / f"{R:05d}").glob("L*.safetensors")):
        layer = int(path.stem[1:])
        s = load_file(path)
        for name, sp in STATE.items():
            if name in s and sp.write is not None:
                sp.write(cache, layer, s, R, ratio)
    for layer in layout["gdn.conv"]["layers"]:  # update_conv_state added w: the counter must hold R
        cache.layers[layer].cumulative_length_linear.fill_(R)
    return cache
