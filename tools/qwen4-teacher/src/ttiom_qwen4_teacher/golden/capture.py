# SPDX-License-Identifier: Apache-2.0
"""A set's capture: its calls (`run_calls`), the recorder that keeps each call's selected rows, and `capture_set`,
which hands every complete file to a ttiom.refdata.SetWriter and returns the manifest (docs/REFDATA.md § Qwen golden
data).

The recorder learns each call from a pre-hook on the text model (its input ids, so `ids` holds what the model was
fed); the hooks of `sites.attach` fill its buffers; after the call, `capture_set` adds the points no hook gives: `kv`
from the cache, `logits` and `argmax` from the head, run on ≤ HEAD_ROWS slices from each call's start (as
`Teacher.segment_rows`), so a row's logits do not depend on which rows the plan keeps.
"""

import sys
from collections.abc import Iterator, Sequence

import torch

from ttiom_qwen4_teacher.golden import sites
from ttiom_qwen4_teacher.golden.plans import File, Resolved
from ttiom_qwen4_teacher.teacher import HEAD_ROWS, TOOL, usage, versions

from ttiom.ref import dump  # isort: skip  (python/src: the package puts it on sys.path)


def argmax(logits: torch.Tensor) -> torch.Tensor:
    """The lowest id among each row's maxima (I64), whatever torch.argmax's tie order."""
    ids = torch.arange(logits.size(-1), device=logits.device)
    hit = logits == logits.max(dim=-1, keepdim=True).values
    return torch.where(hit, ids, logits.size(-1)).min(dim=-1).values


def _last_id(teacher, start: int, hidden: torch.Tensor) -> int:
    """The greedy id after a call: the argmax of its last row, from the head slice that holds it."""
    lo = (hidden.size(0) - 1) // HEAD_ROWS * HEAD_ROWS
    return int(argmax(teacher.logits(hidden[lo:]).float())[-1])


def run_calls(
    teacher, resolved: Resolved, decode: Sequence[int] | None = None
) -> Iterator[tuple[str, int | None, int, int, torch.Tensor, object]]:
    """The set's calls, (phase, step, start, end, hidden, cache) each: the prefill calls, then n_decode 1-position
    calls, each fed the greedy id (decode None) or decode[k]."""
    hidden = start = cache = None
    for start, end, hidden, cache in teacher.calls(resolved.ids, resolved.plan.ends):
        yield "prefill", None, start, end, hidden, cache
    for k in range(resolved.plan.n_decode):
        fed = _last_id(teacher, start, hidden) if decode is None else int(decode[k])
        ((start, end, hidden, cache),) = teacher.calls([fed], [1], cache=cache)
        yield "decode", k, start, end, hidden, cache


class Recorder:
    """Hooks every (layer, point) some file of `resolved` holds and keeps, per call, the rows the file holds
    (B dropped, one row per position, on the host as copies). `take()` hands out the buffered tensors of a file."""

    def __init__(self, teacher, resolved: Resolved):
        self.resolved, self.config = resolved, resolved.config
        self.call: tuple[str, int | None, int, int] | None = None
        self.fed: torch.Tensor | None = None
        self.buffers: dict[int | str, dict[str, list[torch.Tensor]]] = {}
        self.handles = [
            teacher.model.model.register_forward_pre_hook(self._start, with_kwargs=True),
        ]
        try:
            wanted = {(f.layer, p) for f in resolved.files() for p in f.select}
            for key, name in sorted(wanted, key=str):
                if sites.POINTS[name].site[0] in ("out", "in"):
                    layer = None if key == "top" else key
                    self.handles.append(sites.attach(teacher, layer, name, self._hook(key, name)))
        except BaseException:
            self.remove()
            raise

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _start(self, module, args, kwargs):
        ids = kwargs["input_ids"]
        start = self.call[3] if self.call else 0
        end = start + ids.size(1)
        n = self.resolved.n
        self.call = ("prefill", None, start, end) if end <= n else ("decode", start - n, start, end)
        self.fed = ids[0].to("cpu", copy=True)

    def selected(self, key: int | str) -> dict[str, int]:
        phase, step, _, _ = self.call
        sel = self.resolved.select(phase, key)
        return sel if phase == "prefill" else {p: f + step for p, f in sel.items()}

    def put(self, key: int | str, name: str, value: torch.Tensor):
        """value [≥ end - start rows' worth] reshaped to [end - start, *shape]; the rows from first_pos kept."""
        first = self.selected(key).get(name)
        _, _, start, end = self.call
        if first is None or first >= end:
            return
        point = sites.POINTS[name]
        v = value.detach().reshape(end - start, *point.shape(self.config))[max(0, first - start) :]
        v = v.to("cpu", copy=True)
        if v.dtype != point.dtype:
            raise AssertionError(f"{name} at {key}: {v.dtype}, the point is {point.dtype}")
        self.buffers.setdefault(key, {}).setdefault(name, []).append(v)

    def _hook(self, key, name):
        def fn(value):
            self.put(key, name, value)

        return fn

    def take(self, f: File) -> dict[str, torch.Tensor]:
        """The file's tensors, each checked to hold rows first_pos .. end; its buffers are freed."""
        held = self.buffers.pop(f.layer, {})
        out = {}
        for name, first in f.select.items():
            parts = held.pop(name, None)
            if not parts:
                raise AssertionError(f"{f.relpath}: no {name}")
            out[name] = torch.cat(parts)
            if out[name].size(0) != f.end - first:
                raise AssertionError(f"{f.relpath}: {name} has {out[name].size(0)} rows, need {f.end - first}")
        if held:
            raise AssertionError(f"{f.relpath}: unselected {sorted(held)}")
        return out


def _after_call(teacher, rec: Recorder, hidden: torch.Tensor, cache) -> dict[int, int]:
    """The points no hook gives, for the call just run: kv from the cache, ids, logits and argmax. Returns
    {position: argmax} of the rows the head ran on."""
    _, _, start, end = rec.call
    for layer in range(len(rec.resolved.kinds)):
        sel = rec.selected(layer)
        for name, attr in (("qsa.k", "keys"), ("qsa.v", "values")):
            if name in sel:
                rows = getattr(cache.layers[layer], attr)[0, :, start:end]  # [kv_heads, T, d]
                rec.put(layer, name, rows.permute(1, 0, 2))
    top = rec.selected("top")
    if "ids" in top:
        rec.put("top", "ids", rec.fed)
    first = top.get("logits", end)
    found = {}
    for lo in range(start, end, HEAD_ROWS):
        hi = min(end, lo + HEAD_ROWS)
        if hi <= first:
            continue
        logits = teacher.logits(hidden[lo - start : hi - start]).float()
        picks = argmax(logits)
        keep = max(0, first - lo)
        found |= {lo + i: int(picks[i]) for i in range(keep, hi - lo)}
        _put_rows(rec, "logits", logits[keep:])
        _put_rows(rec, "argmax", picks[keep:])
        del logits
    return found


def _put_rows(rec: Recorder, name: str, value: torch.Tensor):
    """A head slice's kept rows, appended to the top buffer."""
    if name not in rec.selected("top"):
        return
    v = value.detach().to("cpu", copy=True)
    point = sites.POINTS[name]
    if v.dtype != point.dtype:
        raise AssertionError(f"{name}: {v.dtype}, the point is {point.dtype}")
    rec.buffers.setdefault("top", {}).setdefault(name, []).append(v)


def _metadata(resolved: Resolved, f: File, commit: str) -> dict[str, str]:
    first = min(f.select.values())
    meta = {
        "fixture": f"model/{resolved.plan.name}",
        "prompt": resolved.plan.name,
        "phase": f.phase,
        "step": "" if f.step is None else str(f.step),
        "start_pos": str(f.start_pos),
        "first_pos": str(first),
        "layer": str(f.layer),
        "precision": "fp32",
        "commit": commit,
    }
    return meta | {f"first_pos.{p}": str(x) for p, x in f.select.items() if x > first}


def _stem(key) -> str:
    return "top" if key == "top" else f"L{key:02d}"


def capture_set(teacher, resolved: Resolved, writer, *, ceiling: str) -> dict:
    """Captures `resolved` with the fp32 Teacher into `writer` (a ttiom.refdata.SetWriter): each file when its
    phase or step is complete, then ids.json. Returns the manifest (the caller finishes the writer with it)."""
    teacher.configure()
    files = resolved.files()
    n = resolved.n
    commit = dump.commit()
    cuda = teacher.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(teacher.device)
        torch.cuda.reset_peak_memory_stats(teacher.device)
    rec = Recorder(teacher, resolved)
    argmaxes: dict[int, int] = {}
    written = 0
    try:
        with usage() as used:
            for phase, step, start, end, hidden, cache in run_calls(teacher, resolved):
                if rec.call != (phase, step, start, end):
                    raise AssertionError(f"call {(phase, step, start, end)}, the recorder saw {rec.call}")
                if phase == "decode" and int(rec.fed[0]) != argmaxes[start - 1]:
                    raise AssertionError(f"decode step {step} was fed {int(rec.fed[0])}, argmax {argmaxes[start - 1]}")
                argmaxes |= _after_call(teacher, rec, hidden, cache)
                if end < n:
                    continue
                for f in files:
                    if (f.phase, f.step) == (phase, step):
                        tensors = rec.take(f)
                        writer.add(f.relpath, tensors, _metadata(resolved, f, commit))
                        written += sum(t.numel() * t.element_size() for t in tensors.values())
                del hidden
            if cuda:
                torch.cuda.synchronize(teacher.device)
    finally:
        rec.remove()
    decode = [argmaxes[p] for p in range(n - 1, n + resolved.plan.n_decode)]
    writer.add_json("ids.json", {"prompt": resolved.ids, "decode": decode})
    plan = resolved.plan
    select: dict[str, dict] = {}
    for f in files:
        if f.step in (None, 0):
            select.setdefault(f.phase, {})[_stem(f.layer)] = f.select
    return {
        "set": f"model/{plan.name}",
        "prompt": {"name": plan.name, "n_tokens": n, "n_decode": plan.n_decode, "sources": resolved.sources},
        "calls": [list(c) for c in resolved.calls],
        "plan": [r.plain() for r in plan.rules],
        "select": select,
        "points": sorted({p for f in files for p in f.select}, key=list(sites.POINTS).index),
        "logits_rows": list(resolved.logits_rows),
        "budget": plan.budget,
        "estimate_bytes": resolved.estimate_bytes(),
        "bytes": written,
        "ceiling": ceiling,
        "tool": TOOL,
        "checkpoint": teacher.checkpoint_info(),
        "precision": str(teacher.precision),
        "qsa": teacher.qsa,
        "versions": versions(),
        "load": teacher.load_info,
        "argv": sys.argv,
        "wall_seconds": round(used.wall_s, 1),
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(teacher.device) if cuda else 0,
        "peak_host_bytes": used.peak_host_bytes,
    }
