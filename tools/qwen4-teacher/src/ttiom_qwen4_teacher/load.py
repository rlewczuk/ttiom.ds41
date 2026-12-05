# SPDX-License-Identifier: Apache-2.0
"""Loading the checkpoint text-only and the checks that make the Teacher trustworthy: every text key loaded, lm_head
untied and equal to the checkpoint's tensor, the GDN kernels on transformers' torch path."""

import inspect
import json
import os
import re
from importlib.machinery import PathFinder
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

ENV = "TTIOM_QWEN4_CHECKPOINT_DIR"
IGNORED = re.compile(r"^(mtp\.|model\.visual\.)")
# the module-level kernels transformers resolves at import between fla / causal_conv1d and its torch fallback
GDN_KERNELS = (
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
    "causal_conv1d_fn",
    "causal_conv1d_update",
)
GDN_PACKAGES = ("fla", "causal_conv1d")


class LoadError(ValueError):
    pass


def checkpoint_dir(checkpoint: Path | str | None) -> Path:
    """`checkpoint`, else $TTIOM_QWEN4_CHECKPOINT_DIR; a LookupError naming the variable when neither is set."""
    if checkpoint is not None:
        return Path(checkpoint)
    value = os.environ.get(ENV)
    if not value:
        raise LookupError(f"no checkpoint: pass --checkpoint or set {ENV} (.cswd/machine.env)")
    return Path(value)


def checkpoint_tensor(checkpoint: Path, key: str) -> torch.Tensor:
    """One tensor of the checkpoint, through its safetensors index when it has one."""
    index = checkpoint / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][key] if index.exists() else "model.safetensors"
    with safe_open(checkpoint / file, "pt") as f:
        return f.get_tensor(key)


def load_model(checkpoint: Path) -> torch.nn.Module:
    """Qwen4MoeForCausalLM in bf16 on the CPU, after check_keys, check_lm_head and check_gdn."""
    model, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map="cpu", output_loading_info=True
    )
    if not isinstance(model, M.Qwen4MoeForCausalLM):
        raise LoadError(f"{checkpoint}: loaded {type(model).__name__}, not Qwen4MoeForCausalLM")
    check_keys(info)
    check_lm_head(model, checkpoint)
    check_gdn(model)
    return model


def check_keys(info: dict) -> None:
    missing = sorted(info.get("missing_keys") or ())
    unexpected = sorted(k for k in info.get("unexpected_keys") or () if not IGNORED.match(k))
    mismatched = sorted(str(k) for k in info.get("mismatched_keys") or ())
    if missing or unexpected or mismatched:
        raise LoadError(f"checkpoint keys: missing {missing}, unexpected {unexpected}, mismatched {mismatched}")


def check_lm_head(model: torch.nn.Module, checkpoint: Path) -> None:
    """The class declares lm_head tied to embed_tokens; the checkpoint ships both and says untied."""
    if model.config.tie_word_embeddings:
        raise LoadError("lm_head: config tie_word_embeddings is true; the Teacher needs the untied lm_head")
    head, embed = model.lm_head.weight, model.model.embed_tokens.weight
    if head.untyped_storage().data_ptr() == embed.untyped_storage().data_ptr():
        raise LoadError("lm_head: shares its storage with embed_tokens")
    if not torch.equal(head.detach(), checkpoint_tensor(checkpoint, "lm_head.weight")):
        raise LoadError("lm_head: differs from the checkpoint's lm_head.weight")
    if head.shape == embed.shape and torch.equal(head.detach(), embed.detach()):
        raise LoadError("lm_head: equal to embed_tokens")


def resolved_gdn_kernels() -> dict[str, bool]:
    """{kernel: True when transformers resolved it to its own torch fallback} for GDN_KERNELS. The choice is in the
    closure of use_kernel_func_from_hub_with_fallback's wrapper, inside the kernels hub module's forward."""
    out = {}
    for name in GDN_KERNELS:
        func = inspect.getclosurevars(type(getattr(M, name)).forward).nonlocals["func"]
        out[name] = inspect.getclosurevars(func).nonlocals["is_new_implementation"] is False
    return out


def check_gdn(model: torch.nn.Module) -> None:
    # on sys.path, not through import: the package itself hides fla from import (sys.modules["fla"] = None)
    for package in GDN_PACKAGES:
        if PathFinder.find_spec(package) is not None:
            raise LoadError(f"GDN: {package} is installed; the Teacher runs transformers' torch GDN path")
    off = [k for k, torch_path in resolved_gdn_kernels().items() if not torch_path]
    if off:
        raise LoadError(f"GDN: {off} do not resolve to transformers' torch fallbacks")
    for layer in model.model.layers:
        if layer.layer_type == "linear_attention" and type(layer.linear_attn) is not M.Qwen4MoeTextGatedDeltaNet:
            raise LoadError(f"GDN: layer {layer.linear_attn} is not Qwen4MoeTextGatedDeltaNet")
