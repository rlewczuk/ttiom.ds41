# SPDX-License-Identifier: Apache-2.0
"""The ceiling report (docs/REFDATA.md § Qwen golden data › Ceiling report): after a set's fp32 capture, the same
calls rerun at the ceiling precision in `per-layer` and `free` mode, measured against the set's files.

- `Held`: observers during the fp32 capture keep `in`, `router.picks` and `indexer.topk` of every position on the
  host; `per-layer` forces them back.
- `Comparer`: `sites.attach` observers registered before any forcing (so they see the run's own values), a per-call
  tracker, the golden rows read from the set's files one file at a time; per call it keeps only the sums its
  metrics need.
- `run_mode` runs one mode and returns its part of the report; `report` / `write_report` assemble and write
  `reports/ceiling/<set>.json` and `manifest.json`; `verify_reports` is `golden verify`'s extra check.
"""

import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

from ttiom_qwen4_teacher.golden import sites
from ttiom_qwen4_teacher.golden.capture import argmax, run_calls
from ttiom_qwen4_teacher.golden.plans import Resolved
from ttiom_qwen4_teacher.precision import Precision
from ttiom_qwen4_teacher.teacher import HEAD_ROWS

from ttiom import refdata  # isort: skip  (python/src: the package puts it on sys.path)
from ttiom.ref.golden import TIE_TOL, _finite_diff, _membership, _set_rows, kl, phase_key  # isort: skip

MODES = ("per-layer", "free")
FORCED = ("in", "router.picks", "indexer.topk")
HELD_LIMIT = 4 * 2**30  # the held values' host bytes (../spec.md § Commands' host budget)
CONFIDENT_MARGIN = 1.0  # nats: a position whose Teacher top-1/top-2 margin is over it is confident
REPORTS = "reports/ceiling"
FINDINGS = {"issue": "007-QWEN4-35B/CEILING", "file": "findings.md", "precision": "bf16+fp32:hc,qsa,indexer,router"}
TIE_TOLS = {"router.picks": 0.0, "indexer.topk": TIE_TOL}
# not compared: fed (ids, engram.ids), covered by the logits' top-1 (argmax), or the logits' own section
UNCOMPARED = frozenset({"ids", "engram.ids", "argmax", "logits"})


class Held:
    """The values `per-layer` forces, at every layer and position, kept on the host while `capture_set` runs
    (`attach` / `remove`); `rows(layer, name, start, end)` hands them out afterwards."""

    def __init__(self, resolved: Resolved):
        self.resolved = resolved
        self.handles: list = []
        self._parts: dict[tuple[int, str], list[torch.Tensor]] = {}
        self.tensors: dict[tuple[int, str], torch.Tensor] = {}

    def attach(self, teacher) -> None:
        for layer in range(len(self.resolved.kinds)):
            for name in self.resolved.held_points(layer):
                self.handles.append(sites.attach(teacher, layer, name, self._keep(layer, name)))

    def _keep(self, layer: int, name: str):
        def fn(value):
            self._parts.setdefault((layer, name), []).append(
                value.detach().reshape(-1, value.size(-1)).to("cpu", copy=True)
            )

        return fn

    def remove(self) -> None:
        """Removes the hooks; the values kept so far become one tensor per (layer, point)."""
        for h in self.handles:
            h.remove()
        self.handles = []
        for key, parts in self._parts.items():
            self.tensors[key] = torch.cat(parts)
        self._parts = {}

    def rows(self, layer: int, name: str, start: int, end: int) -> torch.Tensor:
        t = self.tensors[(layer, name)]
        if t.size(0) < end:
            raise AssertionError(f"held {name} at {layer}: {t.size(0)} positions, need {end}")
        return t[start:end]

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors.values())


class _Calls:
    """The call the text model runs: (phase, step, start, end), from a pre-hook on its input ids."""

    def __init__(self, teacher, resolved: Resolved):
        self.n = resolved.n
        self.call: tuple[str, int | None, int, int] | None = None
        self.handle = teacher.model.model.register_forward_pre_hook(self._start, with_kwargs=True)

    def _start(self, module, args, kwargs):
        start = self.call[3] if self.call else 0
        end = start + kwargs["input_ids"].size(1)
        self.call = ("prefill", None, start, end) if end <= self.n else ("decode", start - self.n, start, end)

    def remove(self):
        self.handle.remove()


class _Float:
    """A float point's sums over a phase's calls: rows, Σ‖d_c‖², Σ‖g_c‖², max |d|, and whether a call with a zero
    golden norm differed (then rel_l2 is inf)."""

    def __init__(self):
        self.rows, self.d2, self.g2, self.max_abs, self.inf = 0, 0.0, 0.0, 0.0, False

    def add(self, own: torch.Tensor, gold: torch.Tensor):
        d, g, _ = _finite_diff(own.double(), gold.double())
        dn, gn = d.norm().item(), g.norm().item()
        self.rows += own.size(0)
        self.d2 += dn * dn
        self.g2 += gn * gn
        self.max_abs = max(self.max_abs, d.abs().max().item() if d.numel() else 0.0)
        self.inf |= gn == 0 and dn != 0

    def plain(self) -> dict:
        if self.inf:
            rel = math.inf
        else:
            rel = 0.0 if self.g2 == 0 else math.sqrt(self.d2) / math.sqrt(self.g2)
        return {"rows": self.rows, "rel_l2": rel, "max_abs": self.max_abs}


class _Set:
    """A set point's counts over a phase's calls."""

    def __init__(self):
        self.rows, self.unequal, self.untied, self.gap = 0, 0, 0, 0.0

    def add(self, unequal: torch.Tensor, untied: torch.Tensor, gaps: torch.Tensor):
        self.rows += unequal.size(0)
        self.unequal += int(unequal.sum())
        self.untied += int(untied.sum())
        if untied.any():
            self.gap = max(self.gap, gaps[untied].max().item())

    def plain(self) -> dict:
        return {"rows": self.rows, "unequal": self.unequal, "untied": self.untied, "gap": self.gap}


class Comparer:
    """The run's own values against the set's golden rows, per (phase, layer, point), and its logits per position.
    Its hooks must be registered before any forcing."""

    def __init__(self, teacher, resolved: Resolved, set_dir: Path, calls: _Calls, mode: str):
        self.resolved, self.config, self.set_dir, self.calls = resolved, resolved.config, Path(set_dir), calls
        self.files = {(f.phase, f.step, f.layer): f for f in resolved.files()}
        self.acc: dict[tuple[str, str, str], _Float | _Set] = {}
        self.logits: dict[str, dict[str, list]] = {}
        self.scores: dict[int, torch.Tensor] = {}  # layer -> the current call's own indexer.scores [T, W]
        self._open: tuple[Path, object] | None = None
        self.handles: list = []
        try:
            for key in resolved.keys():
                held = resolved.select("prefill", key).keys() | resolved.select("decode", key).keys()
                layer = None if key == "top" else key
                for name in sorted(held - UNCOMPARED, key=list(sites.POINTS).index):
                    if (name == "in" and mode == "per-layer") or sites.POINTS[name].site[0] == "cache":
                        continue
                    if name == "router.picks":  # judged in `gate`, on the router's own picks and probs
                        continue
                    if name == "indexer.topk":
                        if "indexer.scores" not in held:
                            self.handles.append(sites.attach(teacher, layer, "indexer.scores", self._keep(key)))
                        self.handles.append(sites.attach(teacher, layer, name, self._topk(key)))
                        continue
                    self.handles.append(sites.attach(teacher, layer, name, self._hook(key, name)))
        except BaseException:
            self.remove()
            raise

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        self._open = None

    # the golden rows

    def _golden(self, key, name: str, start: int, end: int) -> tuple[int, torch.Tensor] | None:
        """(lo, the golden rows lo .. end) of `name` at `key` for the current call [start, end), or None when the
        set holds none of them."""
        phase, step, _, _ = self.calls.call
        f = self.files.get((phase, step, key))
        if f is None or name not in f.select:
            return None
        first = f.select[name]
        lo = max(start, first)
        if lo >= end:
            return None
        path = self.set_dir / f.relpath
        if self._open is None or self._open[0] != path:
            self._open = (path, safe_open(path, "pt"))
        return lo, self._open[1].get_slice(name)[lo - first : end - first]

    def _own(self, key, name: str, value: torch.Tensor) -> torch.Tensor:
        """value as [end - start, *row shape] on the host (scores: [end - start, width at this call])."""
        phase, _, start, end = self.calls.call
        point = sites.POINTS[name]
        v = value.detach()
        if point.by_end:
            return v.reshape(end - start, -1).to("cpu")
        return v.reshape(end - start, *point.dims(self.config, self.resolved.n)).to("cpu")

    def _entry(self, key, name: str, cls):
        phase, step, _, _ = self.calls.call
        k = (phase_key(phase, step), "top" if key == "top" else str(key), name)
        if k not in self.acc:
            self.acc[k] = cls()
        return self.acc[k]

    def _masked(self, scores: torch.Tensor, lo: int, fill: float) -> torch.Tensor:
        """scores [R, W] of rows lo .. with the blocks not complete at the row's position set to `fill`."""
        ratio = self.config["indexer_compress_ratio"]
        pos = torch.arange(lo, lo + scores.size(0)).unsqueeze(1)
        blocks = torch.arange(scores.size(1)).unsqueeze(0)
        return scores.masked_fill(blocks >= (pos + 1) // ratio, fill)

    # hooks

    def _hook(self, key, name: str):
        def fn(value):
            own = self._own(key, name, value)
            _, _, start, end = self.calls.call
            if name == "indexer.scores":
                self.scores[key] = own
            got = self._golden(key, name, start, end)
            if got is None:
                return
            lo, gold = got
            own = own[lo - start :]
            if name == "indexer.scores":  # complete blocks only (HF masks the others before the selection)
                gold = gold[:, : own.size(1)]
                own, gold = self._masked(own, lo, 0.0), self._masked(gold, lo, 0.0)
            self._entry(key, name, _Float).add(own, gold)

        return fn

    def _keep(self, key):
        def fn(value):
            self.scores[key] = self._own(key, "indexer.scores", value)

        return fn

    def _topk(self, key):
        def fn(value):
            _, _, start, end = self.calls.call
            got = self._golden(key, "indexer.topk", start, end)
            if got is None:
                return
            lo, gold = got
            own = self._own(key, "indexer.topk", value)[lo - start :]
            scores = self._masked(self.scores[key][lo - start :], lo, -math.inf)
            budget, ratio = self.config["indexer_budget"], self.config["indexer_compress_ratio"]
            n = scores.size(1)

            def blocks(t):
                b = t[:, :budget]
                return _membership(torch.where(b >= 0, b // ratio, -1), n)

            unequal, untied, gaps = _set_rows(blocks(gold), blocks(own), scores, TIE_TOL)
            tail = (gold[:, budget:] != own[:, budget:]).any(-1)
            self._entry(key, "indexer.topk", _Set).add(unequal | tail, untied | tail, gaps)

        return fn

    def gate(self, layer: int, picks: torch.Tensor, probs: torch.Tensor):
        """The router's own picks [T, k] and fp32 probs [T, E] of the current call, from the gate's wrapper."""
        _, _, start, end = self.calls.call
        got = self._golden(layer, "router.picks", start, end)
        if got is None:
            return
        lo, gold = got
        own, probs = picks.detach().to("cpu")[lo - start :], probs.detach().to("cpu")[lo - start :]
        n = probs.size(-1)
        unequal, untied, gaps = _set_rows(_membership(gold, n), _membership(own, n), probs, 0.0)
        self._entry(layer, "router.picks", _Set).add(unequal, untied, gaps)

    # after each call

    def after_call(self, teacher, hidden: torch.Tensor, cache) -> None:
        """The points no hook gives: qsa.k / qsa.v from the cache, and the logits on HEAD_ROWS slices from the call's
        start (as the capture)."""
        phase, step, start, end = self.calls.call
        for layer in range(len(self.resolved.kinds)):
            for name, attr in (("qsa.k", "keys"), ("qsa.v", "values")):
                got = self._golden(layer, name, start, end)
                if got is not None:
                    lo, gold = got
                    own = getattr(cache.layers[layer], attr)[0, :, lo:end].permute(1, 0, 2).to("cpu")
                    self._entry(layer, name, _Float).add(own, gold)
        f = self.files.get((phase, step, "top"))
        first = f.select["logits"] if f and "logits" in f.select else end
        keys = [phase_key(phase, step)] + (["decode"] if phase == "decode" else [])
        for lo in range(start, end, HEAD_ROWS):
            hi = min(end, lo + HEAD_ROWS)
            if hi <= first:
                continue
            own = teacher.logits(hidden[lo - start : hi - start]).float().to("cpu")
            at, gold = self._golden("top", "logits", max(lo, first), hi)
            own = own[at - lo :]
            two = gold.double().topk(2, dim=-1).values
            values = {
                "positions": list(range(at, hi)),
                "kl": kl(gold, own).tolist(),
                "top1": (argmax(own) == argmax(gold)).int().tolist(),
                "margin": (two[:, 0] - two[:, 1]).tolist(),
            }
            for k in keys:
                entry = self.logits.setdefault(k, {"positions": [], "kl": [], "top1": [], "margin": []})
                for name, v in values.items():
                    entry[name] += v

    def points(self) -> dict:
        out: dict = {}
        for (phase, layer, name), acc in self.acc.items():
            out.setdefault(phase, {}).setdefault(layer, {})[name] = acc.plain()
        return out

    def logits_summary(self) -> dict:
        out = {}
        for k, e in self.logits.items():
            confident = [t for t, m in zip(e["top1"], e["margin"], strict=True) if m > CONFIDENT_MARGIN]
            out[k] = e | {
                "mean_kl": sum(e["kl"]) / len(e["kl"]),
                "max_kl": max(e["kl"]),
                "top1_agreement": sum(e["top1"]) / len(e["top1"]),
                "confident": len(confident),
                "confident_top1_agreement": sum(confident) / len(confident) if confident else math.nan,
            }
        return out


def _wrap_gates(teacher, resolved: Resolved, calls: _Calls, comparer: Comparer, held: Held | None) -> list:
    """Wraps every layer's `mlp.gate.forward` (an instance attribute, inside the Teacher's cast hooks): the wrapper
    hands HF's own picks and fp32 probs to the comparer, then, with `held`, returns the held picks, their weights
    the own probs gathered at them, renormalized and cast in HF's order (`Qwen4MoeTextTopKRouter.forward`).
    Returns the gates (unwrapped by `del gate.forward`)."""
    gates = []
    try:
        for layer in range(len(resolved.kinds)):
            gate = sites._module(teacher, layer, "mlp.gate")
            original = gate.forward

            def wrapper(hidden_states, layer=layer, gate=gate, original=original):
                logits, weights, picks = original(hidden_states)
                probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
                comparer.gate(layer, picks, probs)
                if held is None:
                    return logits, weights, picks
                _, _, start, end = calls.call
                forced = held.rows(layer, "router.picks", start, end).to(picks.device).reshape(picks.shape)
                w = probs.gather(-1, forced)
                if gate.norm_topk_prob:
                    w /= w.sum(dim=-1, keepdim=True)
                return logits, w.to(logits.dtype), forced

            gate.forward = wrapper
            gates.append(gate)
    except BaseException:
        _unwrap(gates)
        raise
    return gates


def _unwrap(gates: list) -> None:
    for gate in gates:
        del gate.forward


def _force(teacher, resolved: Resolved, held: Held, calls: _Calls, precision: Precision) -> list:
    """`per-layer`'s replacers of `in` and `indexer.topk` (attached after the comparer's observers)."""

    def rows(layer, name, dtype=None):
        def fn(value):
            _, _, start, end = calls.call
            return held.rows(layer, name, start, end).reshape(value.shape).to(value.device, dtype or value.dtype)

        return fn

    handles = []
    try:
        for layer in range(len(resolved.kinds)):
            handles.append(sites.attach(teacher, layer, "in", rows(layer, "in", precision.stream)))
            if "indexer.topk" in resolved.held_points(layer):
                handles.append(sites.attach(teacher, layer, "indexer.topk", rows(layer, "indexer.topk")))
    except BaseException:
        for h in handles:
            h.remove()
        raise
    return handles


def run_mode(teacher, resolved: Resolved, set_dir: Path, held: Held, mode: str, precision: Precision) -> dict:
    """One rerun of the set's calls (decode fed `ids.json`'s ids) at `precision` in `mode`, compared with the set in
    `set_dir` (staged or final): that mode's part of the report. The Teacher is configured to `precision` if it is
    not; the caller configures it back."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: {' or '.join(MODES)}")
    decode = json.loads((Path(set_dir) / "ids.json").read_text())["decode"]
    if teacher.precision != precision or teacher.qsa != "sparse" or teacher.quant or teacher.transform:
        teacher.configure(precision=precision)
    calls = _Calls(teacher, resolved)
    comparer, gates, handles = None, [], []
    try:
        comparer = Comparer(teacher, resolved, set_dir, calls, mode)
        gates = _wrap_gates(teacher, resolved, calls, comparer, held if mode == "per-layer" else None)
        if mode == "per-layer":
            handles = _force(teacher, resolved, held, calls, precision)
        t0 = time.monotonic()
        for phase, step, start, end, hidden, cache in run_calls(teacher, resolved, decode=decode):
            if calls.call != (phase, step, start, end):
                raise AssertionError(f"call {(phase, step, start, end)}, the tracker saw {calls.call}")
            comparer.after_call(teacher, hidden, cache)
            del hidden
        wall = time.monotonic() - t0
    finally:
        for h in handles:
            h.remove()
        _unwrap(gates)
        if comparer is not None:
            comparer.remove()
        calls.remove()
    return {
        "forced": list(FORCED) if mode == "per-layer" else [],
        "wall_seconds": round(wall, 1),
        "points": comparer.points(),
        "logits": comparer.logits_summary(),
    }


def run_modes(teacher, resolved: Resolved, set_dir: Path, held: Held, precision: Precision) -> dict:
    """Both modes at `precision`, `per-layer` first; the Teacher configured back to fp32 afterwards."""
    try:
        teacher.configure(precision=precision)
        return {mode: run_mode(teacher, resolved, set_dir, held, mode, precision) for mode in MODES}
    finally:
        teacher.configure()


def report(resolved: Resolved, set_manifest: dict, ceiling: str, modes: dict) -> dict:
    """`reports/ceiling/<set>.json` (docs/REFDATA.md § Qwen golden data › Ceiling report)."""
    return {
        "format": 1,
        "set": resolved.plan.name,
        "ceiling": ceiling,
        "golden": "fp32",
        "qsa": "sparse",
        "n_tokens": resolved.n,
        "n_decode": resolved.plan.n_decode,
        "calls": [list(c) for c in resolved.calls],
        "logits_rows": set_manifest["logits_rows"],
        "tie_tol": TIE_TOLS,
        "confident_margin": CONFIDENT_MARGIN,
        "modes": modes,
    }


def _plain(x):
    """Non-finite floats as the strings "inf", "-inf", "nan" (strict JSON)."""
    if isinstance(x, float) and not math.isfinite(x):
        return "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def dumps(obj) -> bytes:
    return (json.dumps(_plain(obj), indent=1, allow_nan=False) + "\n").encode()


def write_report(root: Path, rep: dict, *, wall_seconds: float, held_bytes: int, run: dict) -> None:
    """Writes `<set>.json`, then the manifest with the set added (read through its SHA256SUMS line), both read-only
    and listed in SHA256SUMS. `run`: the manifest's provenance fields (peaks, argv, the Teacher's). The directory is
    writable only while it writes (refdata.verify fails on a write bit under a manifest.json)."""
    root = Path(root)
    d = root / REPORTS
    rel = f"{REPORTS}/manifest.json"
    if d.exists():
        d.chmod(0o755)
    try:
        manifest = json.loads(refdata.read_file(rel, root=root)) if (root / rel).exists() else None
        if manifest is not None and manifest["ceiling"] != rep["ceiling"]:
            raise ValueError(f"{rel}: ceiling {manifest['ceiling']}, the report's is {rep['ceiling']}")
        if manifest is None:
            manifest = {"format": 1, "ceiling": rep["ceiling"], "sets": {}}
        manifest |= {"findings": FINDINGS, "matches_findings": rep["ceiling"] == FINDINGS["precision"]}
        manifest["sets"][rep["set"]] = {
            "file": f"{rep['set']}.json",
            "wall_seconds": round(wall_seconds, 1),
            "held_bytes": held_bytes,
        }
        manifest["sets"] = dict(sorted(manifest["sets"].items()))
        manifest |= run
        refdata.write_file(f"{REPORTS}/{rep['set']}.json", dumps(rep), root=root, force=True)
        refdata.write_file(rel, dumps(manifest), root=root, force=True)
    finally:
        if d.exists():
            d.chmod(0o555)


def ceiling_of(root: Path) -> str | None:
    """The `ceiling` of root's report manifest (None without one)."""
    rel = f"{REPORTS}/manifest.json"
    if not (Path(root) / rel).exists():
        return None
    return json.loads(refdata.read_file(rel, root=Path(root)))["ceiling"]


def verify_reports(root: Path) -> None:
    """IntegrityError naming every `model/<set>/` without its `reports/ceiling/<set>.json` or its manifest entry."""
    root = Path(root)
    model = root / "model"
    names = (
        sorted(p.name for p in model.iterdir() if p.is_dir() and not p.name.endswith(".tmp")) if model.is_dir() else []
    )
    manifest = root / REPORTS / "manifest.json"
    listed = json.loads(manifest.read_text())["sets"] if manifest.is_file() else {}
    problems = []
    for name in names:
        if not (root / REPORTS / f"{name}.json").is_file():
            problems.append(f"model/{name}: no {REPORTS}/{name}.json")
        if name not in listed:
            problems.append(f"model/{name}: not in {REPORTS}/manifest.json")
    if problems:
        raise refdata.IntegrityError(f"{root}:\n  " + "\n  ".join(problems))
