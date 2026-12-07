# SPDX-License-Identifier: Apache-2.0
"""Qwen's expert statistics, the input of its MXFP4 Coded Pack (QWEN-EXPERT-PACKS plan.md § Expert statistics format):
DIR/manifest.json, checked at plan time, and DIR/layer-LL.safetensors, one Hessian read at a time by the build worker
that quantizes its matrix. The manifest's sha256 enters ttiom-coded.quant, and so the plan hash."""

import dataclasses
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open

from ttiom.convert.plan import PlanError
from ttiom.convert.sources import SourceError

MANIFEST = "manifest.json"
# manifest key -> its value; layers, experts (and hidden, intermediate when present) are the checkpoint's
_REQUIRED = {"method": "m2", "statistic": "hessian"}
_SHAPE_KEYS = ("layers", "experts")
_OPTIONAL_SHAPE_KEYS = ("hidden", "intermediate")
WHICH = ("gate_up", "down")  # gate_up: the input of w1 and w3, [hidden, hidden]; down: w2's, [inter, inter]


def layer_file(layer: int) -> str:
    return f"layer-{layer:02d}.safetensors"


@dataclasses.dataclass(frozen=True)
class ExpertStats:
    dir: Path
    sha256: str  # of manifest.json's bytes
    hidden: int
    intermediate: int

    def hessian(self, layer: int, expert: int, which: str) -> torch.Tensor:
        """H fp32 [K, K] of the expert's gate_up (K = hidden) or down (K = intermediate) input, read alone from its
        layer file; SourceError naming file and tensor for a missing file or tensor, another dtype or shape, or a
        non-finite value."""
        if which not in WHICH:
            raise ValueError(f"{which}: no expert statistic, expected one of {', '.join(WHICH)}")
        path, name = self.dir / layer_file(layer), f"experts.{expert}.{which}"
        k = self.hidden if which == "gate_up" else self.intermediate
        where = f"{path}: {name}"
        if not path.is_file():
            raise SourceError(f"{where}: missing file")
        try:
            with safe_open(path, "pt") as f:
                if name not in f.keys():
                    raise SourceError(f"{where}: missing")
                info = f.get_slice(name)
                dtype, shape = info.get_dtype(), info.get_shape()
                if dtype != "F32":
                    raise SourceError(f"{where}: {dtype}, expected F32")
                if list(shape) != [k, k]:
                    raise SourceError(f"{where}: shape {list(shape)}, expected [{k}, {k}]")
                h = f.get_tensor(name)
        except SourceError:
            raise
        except Exception as e:  # safetensors raises its own error types on a damaged file
            raise SourceError(f"{where}: unreadable: {e}") from e
        if not bool(torch.isfinite(h).all()):
            raise SourceError(f"{where}: non-finite values")
        return h


def open(dir: Path | str, shape: dict) -> ExpertStats:  # noqa: A001 (the module's verb, as sources.open_sources)
    """DIR's statistics for a checkpoint of `shape` (Sources.shape: layers, experts, hidden, intermediate): its
    manifest checked (method m2, statistic hessian, layers and experts, and hidden and intermediate when present,
    equal to the checkpoint's; other keys ignored), PlanError naming manifest.json and the key. The layer files are
    read only by hessian()."""
    d = Path(dir)
    path = d / MANIFEST
    if not path.is_file():
        raise PlanError(f"{path}: missing: no expert statistics in {d}")
    data = path.read_bytes()
    try:
        m = json.loads(data)
    except ValueError:
        m = None
    if not isinstance(m, dict):
        raise PlanError(f"{path}: no JSON object")
    want = dict(_REQUIRED) | {k: shape[k] for k in _SHAPE_KEYS}
    want |= {k: shape[k] for k in _OPTIONAL_SHAPE_KEYS if k in m}
    for key, value in want.items():
        if key not in m:
            raise PlanError(f"{path}: {key}: missing")
        if m[key] != value or type(m[key]) is not type(value):
            raise PlanError(f"{path}: {key}: {m[key]!r}, expected {value!r}")
    return ExpertStats(d, hashlib.sha256(data).hexdigest(), shape["hidden"], shape["intermediate"])
