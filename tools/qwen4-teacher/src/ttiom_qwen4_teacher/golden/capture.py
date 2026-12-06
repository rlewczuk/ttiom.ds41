# SPDX-License-Identifier: Apache-2.0
"""A set's capture: its calls (`run_calls`), the recorder that keeps each call's selected rows, and `capture_set`,
which hands every complete file to a ttiom.refdata.SetWriter and returns the manifest (docs/REFDATA.md § Qwen golden
data).

The recorder learns each call from a pre-hook on the text model (its input ids, so `ids` holds what the model was
fed); the hooks of `sites.attach` fill its buffers; after the call, `capture_set` adds the points no hook gives: `kv`
from the cache, `logits` and `argmax` from the head, run on ≤ HEAD_ROWS slices from each call's start (as
`Teacher.segment_rows`), so a row's logits do not depend on which rows the plan keeps. After each call that ends at a
position of `state_at`, it writes the state files (`state_tensors`), read from the cache the call leaves.
"""

import sys
from collections.abc import Iterator, Sequence

import torch

from ttiom_qwen4_teacher.golden import sites
from ttiom_qwen4_teacher.golden.plans import File, Resolved, StateFile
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
    teacher, resolved: Resolved, decode: Sequence[int] | None = None, cache=None
) -> Iterator[tuple[str, int | None, int, int, torch.Tensor, object]]:
    """The set's calls, (phase, step, start, end, hidden, cache) each: the prefill calls, then n_decode 1-position
    calls, each fed the greedy id (decode None) or decode[k]. A given `cache` (one restored at a state R, a call
    end or a decode position) is continued: the calls ending at or before R are skipped."""
    n = resolved.n
    at = 0 if cache is None else int(cache.get_seq_length())
    if at and at not in resolved.state_at[:-1] and not n <= at < n + resolved.plan.n_decode:
        raise ValueError(f"a cache at {at}: need a call end of {resolved.plan.ends} or a decode position")
    hidden = start = None
    ends = [e - at for e in resolved.plan.ends if e > at]
    if ends:
        for start, end, hidden, used in teacher.calls(resolved.ids[at:], ends, cache=cache):
            cache = used
            yield "prefill", None, start, end, hidden, cache
    for k in range(max(0, at - n), resolved.plan.n_decode):
        if decode is None and hidden is None:
            raise ValueError("decode ids are needed to continue a cache past the prefill")
        fed = _last_id(teacher, start, hidden) if decode is None else int(decode[k])
        ((start, end, hidden, cache),) = teacher.calls([fed], [1], cache=cache)
        yield "decode", k, start, end, hidden, cache


class Recorder:
    """Hooks every (layer, point) some file of `resolved` holds and keeps, per call, the rows the file holds
    (B dropped, one row per position, on the host as copies). `take()` hands out the buffered tensors of a file."""

    def __init__(self, teacher, resolved: Resolved, start: int = 0):
        self.resolved, self.config = resolved, resolved.config
        self.first = start  # the first call's start (a restored cache's R)
        self.call: tuple[str, int | None, int, int] | None = None
        self.fed: torch.Tensor | None = None
        self.buffers: dict[int | str, dict[str, list[torch.Tensor]]] = {}
        self.handles = [
            teacher.model.model.register_forward_pre_hook(self._start, with_kwargs=True),
        ]
        try:
            wanted = {(f.layer, p) for f in resolved.files() for p in f.select}
            for key, name in sorted(wanted, key=str):
                if sites.POINTS[name].site[0] in ("out", "in", "fn"):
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
        start = self.call[3] if self.call else self.first
        end = start + ids.size(1)
        n = self.resolved.n
        self.call = ("prefill", None, start, end) if end <= n else ("decode", start - n, start, end)
        self.fed = ids[0].to("cpu", copy=True)

    def selected(self, key: int | str) -> dict[str, int]:
        phase, step, _, _ = self.call
        sel = self.resolved.select(phase, key)
        return sel if phase == "prefill" else {p: f + step for p, f in sel.items()}

    def put(self, key: int | str, name: str, value: torch.Tensor):
        """value [≥ end - start rows' worth] reshaped to [end - start, *shape]; the rows from first_pos kept. A
        point whose row width grows with the position (`indexer.scores`) is right-padded with 0 to its file's."""
        first = self.selected(key).get(name)
        phase, _, start, end = self.call
        if first is None or first >= end:
            return
        point = sites.POINTS[name]
        shape = point.dims(self.config, self.resolved.n if phase == "prefill" else end)
        v = value.detach()
        if point.by_end:
            v = v.reshape(end - start, -1)
            v = torch.nn.functional.pad(v, (0, shape[-1] - v.size(-1)))
        v = v.reshape(end - start, *shape)[max(0, first - start) :]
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


def state_tensors(cache, resolved: Resolved, R: int) -> list[tuple[StateFile, dict[str, torch.Tensor]]]:
    """The state files at R, read from `cache` (the cache after the call ending at R): B dropped, host copies."""
    ratio = resolved.config["indexer_compress_ratio"]
    out = []
    for f in resolved.state_files():
        if f.R != R:
            continue
        tensors = {}
        for name in f.points:
            sp = sites.STATE[name]
            shape = sp.shape(resolved.config, R)
            v = sp.read(cache, f.layer, R, ratio)[0]
            if tuple(v.shape) != shape or v.dtype != sp.dtype:
                raise AssertionError(f"{f.relpath}: {name} {tuple(v.shape)} {v.dtype}, need {shape} {sp.dtype}")
            tensors[name] = v.to("cpu", copy=True).contiguous()
        out.append((f, tensors))
    return out


class _SymbolicR:
    """R in a `cache_layout` shape: `R // k` reads "R // k"."""

    def __floordiv__(self, k: int) -> str:
        return f"R // {k}"


DTYPES = {torch.float32: "F32", torch.int32: "I32", torch.int64: "I64"}


def cache_layout(resolved: Resolved) -> dict:
    """The manifest's `cache_layout`: per state point its layers, HF's getter and setter calls, shape and dtype;
    `kv`, the K/V rows restored from the set's `qsa.k` / `qsa.v`; and `from_R`, the counters `restore` sets from R."""
    cfg = resolved.config
    out: dict = {}
    for name, sp in sites.STATE.items():
        layers = [i for i in range(len(resolved.kinds)) if name in resolved.state_points(i)]
        shape = list(sp.shape(cfg, _SymbolicR()))
        out[name] = {"layers": layers, "get": sp.get, "set": sp.set, "shape": shape, "dtype": DTYPES[sp.dtype]}
    qsa_layers = [i for i, k in enumerate(resolved.kinds) if k == "qsa"]
    out["kv"] = {
        "layers": qsa_layers,
        "from": "the rows [0, R) of the points qsa.k and qsa.v (prefill and decode files, by first_pos)",
        "get": "layers[l].keys, layers[l].values",
        "set": "update(k, v, l), k and v [1, kv_heads, R, head_dim]",
        "shape": [cfg["num_key_value_heads"], "R", cfg["head_dim"]],
        "dtype": "F32",
    }
    out["from_R"] = {
        "cumulative_length_linear": "every GDN layer's counter = R (update_conv_state adds w; get_seq_length() "
        "reads layer 0's, and HF's positions and masks come from it); set after the setters",
    }
    return out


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


def _state_metadata(resolved: Resolved, f: StateFile, commit: str) -> dict[str, str]:
    return {
        "fixture": f"model/{resolved.plan.name}",
        "prompt": resolved.plan.name,
        "phase": "state",
        "step": "",
        "layer": str(f.layer),
        "position": str(f.R),
        "precision": "fp32",
        "commit": commit,
    }


def _stem(key) -> str:
    return "top" if key == "top" else f"L{key:02d}"


def capture_set(teacher, resolved: Resolved, writer, *, ceiling: str, held=None) -> dict:
    """Captures `resolved` with the fp32 Teacher into `writer` (a ttiom.refdata.SetWriter): each file when its
    phase or step is complete, then ids.json. Returns the manifest (the caller finishes the writer with it). `held`
    (a `ceiling.Held`) is attached for the capture and keeps its values after it."""
    teacher.configure()
    files = resolved.files()
    n = resolved.n
    commit = dump.commit()
    cuda = teacher.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(teacher.device)
        torch.cuda.reset_peak_memory_stats(teacher.device)
    rec = Recorder(teacher, resolved)
    state_at = set(resolved.state_at)
    argmaxes: dict[int, int] = {}
    written = 0
    try:
        if held is not None:
            held.attach(teacher)
        with usage() as used:
            for phase, step, start, end, hidden, cache in run_calls(teacher, resolved):
                if rec.call != (phase, step, start, end):
                    raise AssertionError(f"call {(phase, step, start, end)}, the recorder saw {rec.call}")
                if phase == "decode" and int(rec.fed[0]) != argmaxes[start - 1]:
                    raise AssertionError(f"decode step {step} was fed {int(rec.fed[0])}, argmax {argmaxes[start - 1]}")
                argmaxes |= _after_call(teacher, rec, hidden, cache)
                if end in state_at:
                    for f, tensors in state_tensors(cache, resolved, end):
                        writer.add(f.relpath, tensors, _state_metadata(resolved, f, commit))
                        written += sum(t.numel() * t.element_size() for t in tensors.values())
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
        if held is not None:
            held.remove()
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
        "state_at": resolved.state_at,
        "absent": sites.ABSENT,
        "derived": sites.DERIVED,
        "cache_layout": cache_layout(resolved),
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
