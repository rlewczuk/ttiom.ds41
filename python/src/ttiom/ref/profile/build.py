# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile build: check the routing traces of a trace run and count them into the Usage Profile.

Checks (any violation fails, naming file, session, layer and pos), with the set's Model's numbers (models.py): every
token of every document in index.json is covered exactly once at each of the L layers; every row has k distinct
experts in 0..experts-1; every row's gate weights sum to the Model's weight sum +- 1e-3; every trace's header names
the Model and its experts. Deterministic in its inputs, with no timestamps: a rerun gives the same bytes."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ttiom.ref import traces as trace_codec
from ttiom.ref import usage_profile
from ttiom.ref.calibration import reader
from ttiom.ref.profile import models, plan
from ttiom.ref.profile.golden import CHECKOUT

PROFILE, CALIBRATION, MANIFEST = "usage-profile.shipped", "calibration.json", "manifest.json"
WEIGHT_TOL = models.WEIGHT_TOL
TOP = 32


def default_out(model: models.Model = models.DEEPSEEK) -> Path:
    """The committed profile directory (CHECKOUT read at the call, so tests can patch it)."""
    return CHECKOUT / model.profile_out


class BuildError(ValueError):
    """A trace that fails a structural check, or inputs that do not belong together."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def layer_stats(counts: np.ndarray) -> dict:
    """The coefficient of variation (population std / mean over the experts) and the top-32 share of one layer."""
    c = counts.astype(np.float64)
    total = c.sum()
    cv = float(c.std() / c.mean()) if total else None
    top = float(np.sort(c)[::-1][:TOP].sum() / total) if total else None
    return {"cv": cv, "top32_share": top}


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _check_rows(model: models.Model, where: str, pos: int, experts: np.ndarray, weights: np.ndarray) -> None:
    bad = np.flatnonzero(((experts < 0) | (experts >= model.experts)).any(axis=1))
    if bad.size:
        r = bad[0]
        raise BuildError(f"{where} pos {pos + r}: experts {experts[r].tolist()} outside 0..{model.experts - 1}")
    s = np.sort(experts, axis=1)
    bad = np.flatnonzero((s[:, 1:] == s[:, :-1]).any(axis=1))
    if bad.size:
        r = bad[0]
        raise BuildError(
            f"{where} pos {pos + r}: experts {experts[r].tolist()}: {len(set(s[r]))} distinct, not {model.k}"
        )
    sums = weights.astype(np.float64).sum(axis=1)
    bad = np.flatnonzero(np.abs(sums - model.weight_sum) > WEIGHT_TOL)
    if bad.size:
        r = bad[0]
        raise BuildError(
            f"{where} pos {pos + r}: gate weights sum to {sums[r]:.4f}, not {model.weight_sum} +- {WEIGHT_TOL}"
        )


def check_and_count(traces: Path, model: models.Model) -> tuple[np.ndarray, dict]:
    """The [L, experts] pick counts of the traces after every check against the Model, and index.json."""
    traces = Path(traces)
    index = plan.read_index(traces)
    if index is None:
        raise BuildError(f"{traces}: no {plan.INDEX}")
    L = index["options"]["layers"]
    counts = np.zeros((L, model.experts), np.uint64)
    for name, entries in sorted(index["files"].items()):
        path = traces / name
        if not path.is_file():
            raise BuildError(f"{path}: missing")
        header = trace_codec.read_header(path)
        if header["layers"] != L:
            raise BuildError(f"{path}: header layers {header['layers']}, but the plan's {L}")
        if (header["model"], header["experts"]) != (model.name, model.experts):
            raise BuildError(
                f"{path}: header model {header['model']!r} with {header['experts']} experts, but the set's Model is"
                f" {model.name!r} with {model.experts}"
            )
        mine = {}
        for e in entries:
            mine[e["session"]] = np.zeros((L, e["tokens"]), np.uint16)
        for kind, h, experts, weights, *_ in trace_codec.read_trace(path):
            if kind != "step":
                continue
            session, layer, pos, tokens = h["session"], h["layer"], h["pos"], h["tokens"]
            where = f"{name}: session {session} layer {layer}"
            if session not in mine:
                raise BuildError(f"{where} pos {pos}: session not planned in {name}")
            if h["k"] != model.k or layer >= L or pos + tokens > mine[session].shape[1]:
                raise BuildError(f"{where} pos {pos}: k {h['k']}, {tokens} tokens: outside the plan")
            _check_rows(model, where, pos, experts, weights)
            mine[session][layer, pos : pos + tokens] += 1
            counts[layer] += np.bincount(experts.ravel(), minlength=model.experts).astype(np.uint64)
        for session, c in mine.items():
            bad = np.argwhere(c != 1)
            if bad.size:
                layer, pos = bad[0]
                what = "missing" if c[layer, pos] == 0 else f"covered {c[layer, pos]} times"
                raise BuildError(f"{name}: session {session} layer {layer} pos {pos}: {what}")
    return counts, index


def build(traces: Path, out: Path | None = None, calibration_dir: Path | None = None) -> dict:
    """Check the traces, write OUT/usage-profile.shipped and OUT/calibration.json (the set's calibration.json with
    `profile`); returns `profile`. The default OUT (the Model's committed profile) takes only a finished full run of
    all the Model's layers from its first source."""
    traces = Path(traces)
    cal_dir = Path(calibration_dir) if calibration_dir is not None else reader.default_dir()
    cal = json.loads((cal_dir / CALIBRATION).read_text())
    model = models.of(cal)
    out = Path(out) if out is not None else default_out(model)
    index = plan.read_index(traces)
    if index is None:
        raise BuildError(f"{traces}: no {plan.INDEX}")
    options = index["options"]
    if options["ids_sha256"] != cal["ids_sha256"]:
        raise BuildError(f"{traces} traced ids_sha256 {options['ids_sha256']}, but {cal_dir} has {cal['ids_sha256']}")
    if out.resolve() == default_out(model).resolve():
        source = "golden"
        full = options["source"] == source and options["limit_tokens"] is None
        if options["layers"] != model.layers or not full or not (traces / MANIFEST).is_file():
            raise BuildError(
                f"--out {out} is the committed profile: it takes only {model.layers} layers of a finished full {source}"
                f" run ({traces} has {options['layers']} layers, source {options['source']}, limit_tokens"
                f" {options['limit_tokens']}); give another --out"
            )
    counts, index = check_and_count(traces, model)
    tokens = sum(e["tokens"] for es in index["files"].values() for e in es)
    profile = usage_profile.UsageProfile(counts, model.k, tokens, cal["name"], model.name)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{PROFILE}.tmp"
    usage_profile.write(tmp, profile)
    os.replace(tmp, out / PROFILE)
    manifest = traces / MANIFEST
    summary = {
        "sha256": _sha256(out / PROFILE),
        "layers": len(counts),
        "k": model.k,
        "tokens": tokens,
        "source": cal["name"],
        "traces": str(traces.resolve()),
        "manifest_sha256": _sha256(manifest) if manifest.is_file() else None,
        "per_layer": [{"layer": i} | layer_stats(c) for i, c in enumerate(counts)],
    }
    doc = {k: v for k, v in cal.items() if k not in ("profile", "compare")} | {"profile": summary}
    _atomic_write(out / CALIBRATION, (json.dumps(doc, indent=2) + "\n").encode())
    return summary
