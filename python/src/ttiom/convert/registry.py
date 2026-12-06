# SPDX-License-Identifier: Apache-2.0
"""The Models the converter knows (the counterpart of src/models/registry.cpp): the only module of ttiom.convert
that names one. Each Model's rules module is imported on its first lookup, so no Model's package is imported by
ttiom.convert's own imports."""

import importlib
import json
from pathlib import Path

from ttiom.convert.plan import PlanError
from ttiom.convert.rules import ModelRules

# model_type -> the module whose RULES are the Model's rules (a test may put a rules object in its place)
_MODELS: dict[str, "str | ModelRules"] = {
    "deepseek_v41": "ttiom.deepseek.convert.rules",
    "qwen4_moe": "ttiom.qwen4.convert.rules",
}


def _load(entry) -> ModelRules:
    return importlib.import_module(entry).RULES if isinstance(entry, str) else entry


def known() -> list[ModelRules]:
    """Every registered Model's rules, in registration order."""
    return [_load(entry) for entry in _MODELS.values()]


def by_model_type(model_type: str) -> ModelRules:
    if not isinstance(model_type, str) or model_type not in _MODELS:
        raise PlanError(f"model_type {model_type!r} is no known Model; known: {', '.join(_MODELS)}")
    return _load(_MODELS[model_type])


def by_manifest_name(name: str) -> ModelRules | None:
    """The rules whose manifest_name is `name`, None for none."""
    return next((r for r in known() if r.manifest_name == name), None)


def for_checkpoint(checkpoint_dir: Path | str) -> ModelRules:
    """The Model of the checkpoint's config.json model_type; PlanError naming the file, the value and the known types
    for a missing or unknown one."""
    path = Path(checkpoint_dir) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlanError(f"{path}: no readable config.json to take the Model from: {e}") from e
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if model_type is None:
        raise PlanError(f"{path}: no model_type; known: {', '.join(_MODELS)}")
    if not isinstance(model_type, str) or model_type not in _MODELS:
        raise PlanError(f"{path}: model_type {model_type!r} is no known Model; known: {', '.join(_MODELS)}")
    return _load(_MODELS[model_type])
