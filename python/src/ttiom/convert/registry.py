# SPDX-License-Identifier: Apache-2.0
"""The Model the converter knows (DeepSeek-V4.1-Flash): lazily imports ttiom.deepseek.convert.rules on call so
ttiom.convert's own imports stay free of circular dependencies."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

from ttiom.convert.plan import PlanError

if TYPE_CHECKING:
    from ttiom.deepseek.convert.rules import DeepSeekRules

MODEL_TYPE = "deepseek_v41"


def _rules() -> "DeepSeekRules":
    from ttiom.deepseek.convert.rules import RULES

    return RULES


def known() -> "list[DeepSeekRules]":
    """The registered Model's rules."""
    return [_rules()]


def by_model_type(model_type: str) -> "DeepSeekRules":
    if not isinstance(model_type, str) or model_type != MODEL_TYPE:
        raise PlanError(f"model_type {model_type!r} is no known Model; known: {MODEL_TYPE}")
    return _rules()


def by_manifest_name(name: str) -> "DeepSeekRules | None":
    """The rules if `name` is the known manifest_name, None otherwise."""
    rules = _rules()
    return rules if rules.manifest_name == name else None


def for_checkpoint(checkpoint_dir: Path | str) -> "DeepSeekRules":
    """The Model of the checkpoint's config.json model_type; PlanError naming the file, the value and the known type
    for a missing or unknown one."""
    path = Path(checkpoint_dir) / "config.json"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PlanError(f"{path}: no readable config.json to take the Model from: {e}") from e
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if model_type is None:
        raise PlanError(f"{path}: no model_type; known: {MODEL_TYPE}")
    if not isinstance(model_type, str) or model_type != MODEL_TYPE:
        raise PlanError(f"{path}: model_type {model_type!r} is no known Model; known: {MODEL_TYPE}")
    return _rules()
