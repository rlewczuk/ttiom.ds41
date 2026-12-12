# SPDX-License-Identifier: Apache-2.0
"""The tables of a segment_profile run directory (docs/PERF.md § Segment profiles).

    uv run --project python python -m ttiom.perf.segment_report <dir> [--baseline <dir>] [--top 30]

Joins tt-metal's per-program report (profiler/.logs/cpp_device_perf_report.csv) with the runner's segments.json:
each measured read (phase) names its rows of the report and its (trace, replay session) pairs, and each segment its
trace id; a prefill chunk's phase names each segment's range of program ids. So every program maps to one
(segment, idx) or the run is rejected. Writes ops.csv and segments.csv into
the run directory and prints them, sorted by share.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPORT = Path("profiler") / ".logs" / "cpp_device_perf_report.csv"
TRACY_OPS = "tracy_ops_data.csv"
HOST_ZONES = "host_zones.csv"
STAGE_PREFIX = "ttiom.stage."
HOOK_PREFIX = "ttiom.hook."  # the runner's zones around the MoE hook calls of a measured prefill chunk
PROFILER_ZONES = "/tt_metal/impl/profiler/"  # in the source file of the device profiler's own zones
# The op attributes describe_op() keeps (substrings of their names): fidelity, memory configs, dtypes.
ATTR_KEYS = ("fidelity", "compute_kernel_config", "mem_config", "memory_config", "dtype")


class ReportError(Exception):
    """A run directory the tables cannot be made from (exit 1)."""


@dataclass
class Segment:
    name: str
    cls: str
    layer: int
    layer_kind: str
    trace_id: int
    selected: bool
    base: str = ""  # a B_L variant capture's B_L (docs/architecture.md § 6.1); its own name otherwise
    variant: int = 0

    def __post_init__(self) -> None:
        self.base = self.base or self.name


@dataclass
class Instance:
    """One profiled program of a measured phase."""

    mode: str  # "step", "replay" or "prefill"
    segment: str
    rep: int  # the step, the replay within its segment's phase, or the prefill chunk
    idx: int  # position in the segment
    call: int  # GLOBAL CALL COUNT: the program's runtime id from its capture
    op: str
    cores: int
    device_ns: float
    gap_ns: float | None  # None: not available (the read's first program, a replay's first op)


@dataclass
class Run:
    path: Path
    config: dict
    segments: dict[str, Segment]  # by name, in step order
    phases: list[dict]
    instances: list[Instance] = field(default_factory=list)


def _num(text: str) -> float | None:
    text = text.strip()
    return float(text) if text else None


def load_run(path: Path) -> Run:
    config = json.loads((path / "config.json").read_text())
    data = json.loads((path / "segments.json").read_text())
    segments: dict[str, Segment] = {}
    variants = data.get("variants", [])
    for s in data["segments"]:
        seg = Segment(s["name"], s["class"], s["layer"], s["layer_kind"], s["trace_id"], s["selected"])
        segments[seg.name] = seg
        for v in (v for v in variants if v["segment"] == seg.name):  # right after its base, in step order
            segments[v["name"]] = Segment(
                v["name"], seg.cls, seg.layer, seg.layer_kind, v["trace_id"], seg.selected, seg.name, v["variant"]
            )
    run = Run(path, config, segments, data["phases"])
    if config.get("profiler", True):
        run.instances = attribute(run, read_report(path / REPORT))
    return run


def phase_segment(phase: dict) -> str:
    """The segment a replay phase replays: B_L's variant capture when its `variant` is set (B_3v1), else its own."""
    return f"{phase['segment']}v{phase['variant']}" if phase.get("variant") else phase["segment"]


def read_report(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise ReportError(f"no {path}: was the run profiled?")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def attribute(run: Run, rows: list[dict[str, str]]) -> list[Instance]:
    """Every row of a measured phase to (segment, rep, idx); ReportError naming the unmatched ones."""
    by_trace = {s.trace_id: s for s in run.segments.values()}
    instances: list[Instance] = []
    unmatched: list[str] = []
    for phase in run.phases:
        if phase["mode"] == "prefill":
            instances += _attribute_prefill(phase, rows, unmatched)
            continue
        if phase["mode"] not in ("step", "replay"):
            continue
        first, end = phase["rows"]
        sessions = {tuple(p) for p in phase["sessions"]}
        groups: dict[tuple[int, int], list[tuple[int, dict[str, str]]]] = defaultdict(list)
        for i in range(first, end):
            row = rows[i]
            trace, session = row["METAL TRACE ID"].strip(), row["METAL TRACE REPLAY SESSION ID"].strip()
            key = (int(trace), int(session)) if trace and session else None
            if key is None or key not in sessions or key[0] not in by_trace:
                unmatched.append(
                    f"row {i} ({phase['name']}): {row['OP NAME'] or '?'} call {row['GLOBAL CALL COUNT']}"
                    f" trace {trace or '-'} session {session or '-'}"
                )
                continue
            if phase["mode"] == "replay" and by_trace[key[0]].name != phase_segment(phase):
                unmatched.append(f"row {i} ({phase['name']}): trace {trace} is {by_trace[key[0]].name}")
                continue
            groups[key].append((i, row))
        first_of_read = _first_of_read(rows, first, end)
        replay_of = {key: n for n, key in enumerate(sorted(groups))}  # replays of one segment, by session
        for key, members in groups.items():
            seg = by_trace[key[0]]
            members.sort(key=lambda m: int(m[1]["GLOBAL CALL COUNT"]))
            for idx, (i, row) in enumerate(members):
                gap = _num(row["OP TO OP LATENCY [ns]"])
                if i == first_of_read or (phase["mode"] == "replay" and idx == 0):
                    gap = None
                elif gap is None:
                    gap = 0.0  # tt-metal leaves it empty when the program started before the previous one ended
                instances.append(
                    Instance(
                        mode=phase["mode"],
                        segment=seg.name,
                        rep=phase["step"] if phase["mode"] == "step" else replay_of[key],
                        idx=idx,
                        call=int(row["GLOBAL CALL COUNT"]),
                        op=row["OP NAME"],
                        cores=int(row["CORE COUNT"] or 0),
                        device_ns=_num(row["DEVICE KERNEL DURATION [ns]"]) or 0.0,
                        gap_ns=gap,
                    )
                )
    if unmatched:
        shown = "\n  ".join(unmatched[:20])
        more = f"\n  ... and {len(unmatched) - 20} more" if len(unmatched) > 20 else ""
        raise ReportError(f"{len(unmatched)} unmatched programs:\n  {shown}{more}")
    return instances


def _first_of_read(rows: list[dict[str, str]], first: int, end: int) -> int | None:
    """The read's first program by start cycle: it has no previous one, and tt-metal writes 0 as its gap."""
    starts = [(_num(rows[i]["DEVICE KERNEL START CYCLE"]) or 0, i) for i in range(first, end)]
    return min(starts)[1] if starts else None


def _attribute_prefill(phase: dict, rows: list[dict[str, str]], unmatched: list[str]) -> list[Instance]:
    """A prefill chunk's eager programs by their ids: the segment whose [first, end) range of ids (the runner's ops)
    holds the program's GLOBAL CALL COUNT; idx its order by id within the range."""
    first, end = phase["rows"]
    ranges = phase["ops"]
    groups: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
    for i in range(first, end):
        row = rows[i]
        call = int(row["GLOBAL CALL COUNT"])
        seg = next((name for name, (a, b) in ranges.items() if a <= call < b), None)
        if seg is None or row["METAL TRACE ID"].strip():
            unmatched.append(
                f"row {i} ({phase['name']}): {row['OP NAME'] or '?'} call {call} outside every segment's ids"
                if seg is None
                else f"row {i} ({phase['name']}): traced program call {call} in an eager chunk"
            )
            continue
        groups[seg].append((i, row))
    first_of_read = _first_of_read(rows, first, end)
    out = []
    for seg, members in groups.items():
        members.sort(key=lambda m: int(m[1]["GLOBAL CALL COUNT"]))
        for idx, (i, row) in enumerate(members):
            gap = _num(row["OP TO OP LATENCY [ns]"])
            out.append(
                Instance(
                    mode="prefill",
                    segment=seg,
                    rep=phase["chunk"],
                    idx=idx,
                    call=int(row["GLOBAL CALL COUNT"]),
                    op=row["OP NAME"],
                    cores=int(row["CORE COUNT"] or 0),
                    device_ns=_num(row["DEVICE KERNEL DURATION [ns]"]) or 0.0,
                    gap_ns=None if i == first_of_read else (gap if gap is not None else 0.0),
                )
            )
    return out


# --- Tracy: op attributes (TT_DNN_DEVICE_OP messages) and stages (ttiom.stage.* zones around their op zones) ---


def export_tracy(path: Path, config: dict, wait_s: float = 120.0) -> None:
    """tracy-csvexport of run.tracy into host_zones.csv and tracy_ops_data.csv, once tracy-capture has ended."""
    if (path / HOST_ZONES).is_file() and (path / TRACY_OPS).is_file():
        return
    pid = config.get("tracy_capture_pid")
    deadline = time.monotonic() + wait_s
    while pid and Path(f"/proc/{pid}").exists() and time.monotonic() < deadline:
        try:
            if b"tracy-capture" not in Path(f"/proc/{pid}/cmdline").read_bytes():
                break
        except OSError:
            break
        time.sleep(0.5)
    trace = path / "run.tracy"
    if not trace.is_file():
        raise ReportError(f"no {trace}: tracy-capture did not write it (see {path / 'tracy-capture.log'})")
    exe = Path(os.environ.get("TRACY_BIN_DIR", "")) / "tracy-csvexport"
    if not exe.is_file():
        raise ReportError(f"no {exe}: set TRACY_BIN_DIR (machine.env)")
    # Every zone but the profiler's own (its reads of the device markers: ~99 % of the zones, 21 GB for the default
    # selection), which run only inside the runner's reads, never in a gap.
    with (path / HOST_ZONES).open("w") as out:
        export = subprocess.Popen([str(exe), "-u", str(trace)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        subprocess.run(["grep", "-v", "-F", PROFILER_ZONES], stdin=export.stdout, stdout=out, check=False)
        export.stdout.close()
        if export.wait() != 0:
            raise ReportError(f"{exe} -u {trace} failed")
    with (path / TRACY_OPS).open("w") as out:
        subprocess.run([str(exe), "-m", "-s", ";", str(trace)], stdout=out, stderr=subprocess.DEVNULL, check=True)


def _tensor(t: dict) -> str:
    shape = t.get("shape", {})
    dims = "x".join(str(shape.get(k, "?")).split("[")[0] for k in ("W", "Z", "Y", "X"))
    storage = t.get("storage_type")
    mem = storage.get("memory_config", {}) if isinstance(storage, dict) else {}
    where = "/".join(v for v in (mem.get("buffer_type"), mem.get("memory_layout")) if v)
    return " ".join(v for v in (dims, t.get("dtype"), t.get("layout"), where) if v)


def describe_op(data: dict) -> str:
    """Shapes, dtypes, layouts and memory of the inputs and outputs, and the attributes ATTR_KEYS names."""
    parts = []
    if data.get("input_tensors"):
        parts.append("in " + ", ".join(_tensor(t) for t in data["input_tensors"]))
    if data.get("output_tensors"):
        parts.append("out " + ", ".join(_tensor(t) for t in data["output_tensors"]))
    attrs = data.get("attributes") or {}
    keep = {k: v for k, v in attrs.items() if any(w in k.lower() for w in ATTR_KEYS)}
    parts += [f"{k}={v}" for k, v in sorted(keep.items())]
    return "; ".join(parts)


def read_op_attrs(path: Path) -> dict[int, str]:
    """GLOBAL CALL COUNT → describe_op() of its own TT_DNN_DEVICE_OP message. A cached op's message names only its
    op_hash, and the hash leaves the shapes out: such a call gets "cached: shapes of call <n>", n the first call with
    that hash's full message, and no entry when there is none."""
    attrs: dict[int, str] = {}
    first_call: dict[tuple[int, int], int] = {}  # (device_id, op_hash) → the call of its first full message
    with path.open(newline="") as f:
        for rec in csv.DictReader(f, delimiter=";", quotechar="`"):
            msg = rec.get("MessageName") or ""
            if "TT_DNN_DEVICE_OP" not in msg:
                continue
            head, sep, body = msg.partition(" ->\n")
            if sep:
                try:
                    data = json.loads(body)
                except json.JSONDecodeError:
                    continue
                call = int(data["global_call_count"])
                first_call.setdefault((int(data["device_id"]), int(data["op_hash"])), call)
                attrs[call] = describe_op(data)
            else:
                fields = head.split(":", 1)[-1].split(",")
                if len(fields) < 5:
                    continue
                n = first_call.get((int(fields[2]), int(fields[1])))
                if n is not None:
                    attrs[int(fields[4])] = f"cached: shapes of call {n}"
    return attrs


def read_stages(path: Path) -> dict[int, str]:
    """Op id → the ttiom.stage.<name> zone that encloses its TT_DNN_DEVICE_OP zone (text "id:<op id>") on the same
    thread; the innermost one when they nest."""
    stages: dict[str, list[tuple[int, int, str]]] = defaultdict(list)  # thread → (start, end, stage)
    ops: list[tuple[str, int, int]] = []  # (thread, start, op id)
    with path.open(newline="") as f:
        for rec in csv.DictReader(f):
            name, text = rec.get("name") or "", (rec.get("zone_text") or "").strip('"')
            start, length = int(rec["ns_since_start"]), int(rec["exec_time_ns"])
            if name.startswith(STAGE_PREFIX):
                stages[rec["thread"]].append((start, start + length, name[len(STAGE_PREFIX) :]))
            elif name == "TT_DNN_DEVICE_OP" and text.startswith("id:"):
                ops.append((rec["thread"], start, int(text[3:])))
    out: dict[int, str] = {}
    for thread, start, op_id in ops:
        around = [s for s in stages.get(thread, ()) if s[0] <= start <= s[1]]
        if around:
            out[op_id] = min(around, key=lambda s: s[1] - s[0])[2]
    return out


@dataclass
class HostZones:
    """The host zones a prefill chunk's host times come from (ns since start: (start, end))."""

    ops: dict[int, tuple[int, int]]  # op id → its TT_DNN_DEVICE_OP zone
    hooks: dict[tuple[int, str, int], tuple[int, int]]  # (chunk, hook, layer) → its ttiom.hook.<hook> zone


def read_host_zones(path: Path) -> HostZones:
    zones = HostZones({}, {})
    with path.open(newline="") as f:
        for rec in csv.DictReader(f):
            name, text = rec.get("name") or "", (rec.get("zone_text") or "").strip('"')
            start = int(rec["ns_since_start"])
            span = (start, start + int(rec["exec_time_ns"]))
            if name == "TT_DNN_DEVICE_OP" and text.startswith("id:"):
                zones.ops[int(text[3:])] = span
            elif name.startswith(HOOK_PREFIX) and text.startswith("chunk:"):
                fields = dict(f.split(":", 1) for f in text.split())
                zones.hooks[(int(fields["chunk"]), name[len(HOOK_PREFIX) :], int(fields["layer"]))] = span
    return zones


def opening_hook(seg: Segment) -> tuple[str, int]:
    """The runner's zone a prefill segment's programs follow: run (its LayerStack::run call) before A_0, route(L) before
    B_L, cold(L - 1) before A_L and H."""
    if seg.cls == "B":
        return ("route", seg.layer)
    if seg.cls == "A" and seg.layer == 0:
        return ("run", -1)
    return ("cold", seg.layer - 1)


# --- Tables ---


def median(values: list[float]) -> float:
    return statistics.median(values)


@dataclass
class OpRow:
    mode: str
    segment: Segment
    idx: int
    op: str
    stage: str
    cores: int
    attrs: str
    device_us: float
    gap_us: float | None
    share: float = 0.0
    chunk: int | None = None  # prefill: the chunk
    call: int | None = None  # prefill: the program's id
    host_us: float | None = None  # prefill: host time since the previous op's zone (or the opening hook's) ended


@dataclass
class SegRow:
    mode: str
    segment: Segment
    ops: int
    device_us: float
    gap_us: float  # Σ of the inner gaps (idx > 0)
    gap_before_us: float | None  # step mode: the host gap before the first op
    wall_us: float | None = None  # replay: median wall
    wall_best_us: float | None = None
    base_wall_us: float | None = None
    base_wall_best_us: float | None = None
    share: float = 0.0
    chunk: int | None = None
    prefill_host_us: float | None = None  # prefill: Σ of its ops' host_us

    @property
    def total_us(self) -> float:
        return self.device_us + self.gap_us + (self.gap_before_us or 0.0)

    @property
    def host_us(self) -> float | None:
        """Replay mode: the median wall less Σ device and Σ gap, i.e. the host's launch of the trace and the Finish
        round trip around it. Prefill: Σ of its ops' host dispatch times."""
        if self.mode == "prefill":
            return self.prefill_host_us
        if self.mode != "replay" or not self.ops or self.wall_us is None:
            return None
        return self.wall_us - self.device_us - self.gap_us


# The replay check (002-ENGINE/PERF/TOOLS plan decision 13): Σ device + Σ gap within the larger of these of the wall.
WALL_TOLERANCE, WALL_TOLERANCE_US = 0.10, 50.0


def wall_check(segs: list[SegRow]) -> tuple[list[float], list[SegRow]]:
    """The host overheads of the replayed segments, and those whose Σ device + Σ gap is off their wall by more than
    max(10 %, 50 µs)."""
    rows = [r for r in segs if r.mode == "replay" and r.host_us is not None]
    off = [r for r in rows if abs(r.host_us) > max(WALL_TOLERANCE * r.wall_us, WALL_TOLERANCE_US)]
    return [r.host_us for r in rows], off


def _share_key(r: OpRow) -> tuple:
    return (r.mode, "step" if r.mode == "step" else r.chunk if r.mode == "prefill" else r.segment.name)


def op_rows(run: Run, attrs: dict[int, str], stages: dict[int, str], zones: HostZones | None = None) -> list[OpRow]:
    """The median over reps of each (mode, segment, idx), each prefill chunk's own; share of the step (step mode),
    the segment (replay mode) or the chunk (prefill). With zones, a prefill op's host_us."""
    groups: dict[tuple[str, int | None, str, int], list[Instance]] = defaultdict(list)
    for inst in run.instances:
        groups[(inst.mode, inst.rep if inst.mode == "prefill" else None, inst.segment, inst.idx)].append(inst)
    rows = []
    for (mode, chunk, seg, idx), insts in groups.items():
        gaps = [i.gap_ns for i in insts if i.gap_ns is not None]
        first = insts[0]
        rows.append(
            OpRow(
                mode=mode,
                segment=run.segments[seg],
                idx=idx,
                op=first.op,
                stage=stages.get(first.call, ""),
                cores=first.cores,
                attrs=attrs.get(first.call, ""),
                device_us=median([i.device_ns for i in insts]) / 1000,
                gap_us=median(gaps) / 1000 if gaps else None,
                chunk=chunk,
                call=first.call if mode == "prefill" else None,
            )
        )
    totals: dict[tuple, float] = defaultdict(float)
    for r in rows:
        totals[_share_key(r)] += r.device_us + (r.gap_us or 0.0)
    for r in rows:
        total = totals[_share_key(r)]
        r.share = (r.device_us + (r.gap_us or 0.0)) / total if total else 0.0
    order = list(run.segments)
    rows.sort(key=lambda r: (r.mode, r.chunk or 0, order.index(r.segment.name), r.idx))
    if zones is not None:
        _prefill_host(rows, zones)
    return rows


def _prefill_host(rows: list[OpRow], zones: HostZones) -> None:
    """host_us of each prefill op: its TT_DNN_DEVICE_OP zone's start less the end of the previous op's zone in the
    segment, or for the first op the end of the segment's opening hook zone. The op zone opens after the enqueue
    returns and holds only the profiler's own message, so the time between holds the op's whole host path."""
    prev_end: int | None = None
    for r in rows:  # sorted by chunk, segment, idx
        if r.mode != "prefill":
            continue
        if r.idx == 0:
            hook, layer = opening_hook(r.segment)
            span = zones.hooks.get((r.chunk, hook, layer))
            prev_end = span[1] if span else None
        op = zones.ops.get(r.call)
        r.host_us = (op[0] - prev_end) / 1000 if op and prev_end is not None else None
        prev_end = op[1] if op else None


def replay_walls(run: Run) -> dict[str, list[float]]:
    return {phase_segment(p): p["wall_ms"] for p in run.phases if p["mode"] == "replay"}


def step_walls(run: Run) -> list[float]:
    return [p["wall_ms"] for p in run.phases if p["mode"] == "step"]


def segment_rows(run: Run, ops: list[OpRow], baseline: Run | None) -> list[SegRow]:
    by_seg: dict[tuple[str, int | None, str], list[OpRow]] = defaultdict(list)
    for r in ops:
        by_seg[(r.mode, r.chunk, r.segment.name)].append(r)
    walls, base = replay_walls(run), replay_walls(baseline) if baseline else {}
    if not run.instances:  # profiler off: the walls alone
        for name in walls:
            by_seg[("replay", None, name)] = []
    rows = []
    for (mode, chunk, name), members in by_seg.items():
        members.sort(key=lambda r: r.idx)
        hosts = [r.host_us for r in members]
        row = SegRow(
            mode=mode,
            segment=run.segments[name],
            ops=len(members),
            device_us=sum(r.device_us for r in members),
            gap_us=sum(r.gap_us or 0.0 for r in members if r.idx > 0),
            gap_before_us=members[0].gap_us if mode in ("step", "prefill") and members else None,
            chunk=chunk,
            prefill_host_us=sum(hosts) if mode == "prefill" and None not in hosts else None,
        )
        if mode == "replay":
            w = [x * 1000 for x in walls.get(name, [])]
            b = [x * 1000 for x in base.get(name, [])]
            row.wall_us, row.wall_best_us = (median(w), min(w)) if w else (None, None)
            row.base_wall_us, row.base_wall_best_us = (median(b), min(b)) if b else (None, None)
        rows.append(row)
    step_total = sum(r.total_us for r in rows if r.mode == "step")
    for r in rows:
        if r.mode == "step":
            r.share = r.total_us / step_total if step_total else 0.0
    replay_sum = sum(r.total_us for r in rows if r.mode == "replay")
    for r in rows:
        if r.mode == "replay":
            r.share = r.total_us / replay_sum if replay_sum else 0.0
    chunk_sum: dict[int | None, float] = defaultdict(float)
    for r in rows:
        if r.mode == "prefill":
            chunk_sum[r.chunk] += r.total_us
    for r in rows:
        if r.mode == "prefill":
            r.share = r.total_us / chunk_sum[r.chunk] if chunk_sum[r.chunk] else 0.0
    order = list(run.segments)
    rows.sort(key=lambda r: (r.mode, r.chunk or 0, order.index(r.segment.name)))
    return rows


# --- Prefill chunks: sums, host phases and the Breakdown check ---


def prefill_sums(ops: list[OpRow], chunk: int, key) -> dict[str, tuple[float, float, float]]:
    """Per key(op) of a chunk's ops: (Σ device, Σ gap (the gaps before segments included), Σ host_us), µs."""
    sums: dict[str, list[float]] = {}
    for r in ops:
        if r.mode == "prefill" and r.chunk == chunk:
            s = sums.setdefault(key(r) or "(none)", [0.0, 0.0, 0.0])
            s[0] += r.device_us
            s[1] += r.gap_us or 0.0
            s[2] += r.host_us or 0.0
    return {k: (v[0], v[1], v[2]) for k, v in sums.items()}


@dataclass
class HostPhase:
    """A layer's host phases between its segments in a prefill chunk, µs."""

    layer: int
    kind: str
    readback_pick_us: float  # A_L's last op zone end → route(L)'s zone start: the staging readback and pick_rows
    pick_rows_us: float | None  # layer_events' picks: pick_rows, after the readback returned
    readback_us: float | None  # the rest: the readback's wait for A_L and its transfer
    route_us: float  # the route hook (Hot/Cold split, pass tables and their writes)
    cold_us: float  # the cold hook


def host_phases(run: Run, phase: dict, ops: list[OpRow], zones: HostZones) -> list[HostPhase]:
    chunk = phase["chunk"]
    last: dict[str, OpRow] = {}
    for r in ops:
        if (
            r.mode == "prefill"
            and r.chunk == chunk
            and (r.segment.name not in last or r.idx > last[r.segment.name].idx)
        ):
            last[r.segment.name] = r
    picks = (phase.get("layer_events") or {}).get("picks") or []
    out = []
    for name, seg in run.segments.items():
        if seg.cls != "A" or name not in last or f"B_{seg.layer}" not in phase["ops"]:
            continue
        op = zones.ops.get(last[name].call)
        route = zones.hooks.get((chunk, "route", seg.layer))
        cold = zones.hooks.get((chunk, "cold", seg.layer))
        if op is None or route is None or cold is None:
            continue
        both = (route[0] - op[1]) / 1000
        pick = picks[seg.layer] * 1000 if seg.layer < len(picks) and picks[seg.layer] is not None else None
        out.append(
            HostPhase(
                layer=seg.layer,
                kind=seg.layer_kind,
                readback_pick_us=both,
                pick_rows_us=pick,
                readback_us=both - pick if pick is not None else None,
                route_us=(route[1] - route[0]) / 1000,
                cold_us=(cold[1] - cold[0]) / 1000,
            )
        )
    return out


BREAKDOWN_TOLERANCE = 0.10


@dataclass
class Check:
    name: str
    engine_us: float  # from the Runtime's perf::Breakdown
    profile_us: float  # from the profile
    within: bool


def breakdown_check(phase: dict, ops: list[OpRow], zones: HostZones | None) -> list[Check]:
    """The chunk's Breakdown against the profile, each within 10 %: dispatch_ms against Σ host_us + Σ profiler_us
    (the op zones: the profiler's own serialization, inside the Runtime's dispatch scope), and the wall less sync_ms
    against the device's span, Σ device + Σ gap."""
    bd = phase.get("breakdown") or {}
    mine = [r for r in ops if r.mode == "prefill" and r.chunk == phase["chunk"]]
    checks = []
    if zones is not None and mine and "dispatch_ms" in bd:
        profiler = sum((zones.ops[r.call][1] - zones.ops[r.call][0]) for r in mine if r.call in zones.ops) / 1000
        host = sum(r.host_us or 0.0 for r in mine)
        checks.append(("dispatch_ms vs Σ host_us + Σ profiler_us", bd["dispatch_ms"] * 1000, host + profiler))
    if mine and "sync_ms" in bd:
        span = sum(r.device_us + (r.gap_us or 0.0) for r in mine)
        checks.append(("wall - sync_ms vs Σ device + Σ gap", (phase["wall_ms"] - bd["sync_ms"]) * 1000, span))
    return [Check(n, e, p, abs(e - p) <= BREAKDOWN_TOLERANCE * p) for n, e, p in checks]


@dataclass
class Totals:
    per_class: dict[tuple[str, str], tuple[int, float, float]]  # (mode, class) → (segments, Σ device, Σ gaps)
    step_us: float | None  # replay: Σ over the 81 segments, measured or scaled
    step_scaled: bool
    step_mode_us: float | None  # step mode: the step's Σ device + Σ gap (with the gaps before segments)
    step_wall_ms: tuple[float, float] | None  # (median, best) of the step walls


def totals(run: Run, segs: list[SegRow]) -> Totals:
    per_class: dict[tuple[str, str], tuple[int, float, float]] = {}
    for r in segs:
        key = (r.mode, r.segment.cls)
        n, d, g = per_class.get(key, (0, 0.0, 0.0))
        per_class[key] = (n + 1, d + r.device_us, g + r.gap_us + (r.gap_before_us or 0.0))
    replay = {r.segment.name: r.device_us + r.gap_us for r in segs if r.mode == "replay" and r.ops}
    step_us, scaled = None, False
    if replay:
        by_kind: dict[tuple[str, str], list[float]] = defaultdict(list)
        by_class: dict[str, list[float]] = defaultdict(list)
        for name, t in replay.items():
            s = run.segments[name]
            by_kind[(s.cls, s.layer_kind)].append(t)
            by_class[s.cls].append(t)
        step_us = 0.0
        measured = {run.segments[name].base: t for name, t in replay.items()}  # a step replays one capture of B_L
        for s in run.segments.values():
            if s.variant:
                continue
            if s.base in measured:
                step_us += measured[s.base]
            elif by_kind.get((s.cls, s.layer_kind)):
                step_us, scaled = step_us + statistics.mean(by_kind[(s.cls, s.layer_kind)]), True
            elif by_class.get(s.cls):
                step_us, scaled = step_us + statistics.mean(by_class[s.cls]), True
            else:
                step_us, scaled = None, True
                break
    all_steps = [r for r in segs if r.mode == "step"]
    walls = step_walls(run)
    return Totals(
        per_class=per_class,
        step_us=step_us,
        step_scaled=scaled,
        step_mode_us=sum(r.total_us for r in all_steps) if all_steps else None,
        step_wall_ms=(median(walls), min(walls)) if walls else None,
    )


def _f(v: float | None, digits: int = 2) -> str:
    return "" if v is None else f"{v:.{digits}f}"


OPS_COLUMNS = [
    "mode",
    "segment",
    "layer",
    "layer_kind",
    "idx",
    "op",
    "stage",
    "cores",
    "attrs",
    "device_us",
    "gap_us",
    "share",
    "chunk",
    "host_us",
]
SEG_COLUMNS = [
    "mode",
    "segment",
    "class",
    "layer",
    "layer_kind",
    "ops",
    "device_us",
    "gap_us",
    "gap_before_us",
    "wall_us",
    "wall_best_us",
    "host_us",
    "base_wall_us",
    "base_wall_best_us",
    "share",
    "chunk",
]


def op_record(r: OpRow) -> list[str]:
    s = r.segment
    return [
        r.mode,
        s.name,
        str(s.layer),
        s.layer_kind,
        str(r.idx),
        r.op,
        r.stage,
        str(r.cores),
        r.attrs,
        _f(r.device_us, 3),
        _f(r.gap_us, 3),
        _f(r.share, 4),
        "" if r.chunk is None else str(r.chunk),
        _f(r.host_us, 3),
    ]


def seg_record(r: SegRow) -> list[str]:
    s = r.segment
    return [
        r.mode,
        s.name,
        s.cls,
        str(s.layer),
        s.layer_kind,
        str(r.ops),
        _f(r.device_us, 1),
        _f(r.gap_us, 1),
        _f(r.gap_before_us, 1),
        _f(r.wall_us, 1),
        _f(r.wall_best_us, 1),
        _f(r.host_us, 1),
        _f(r.base_wall_us, 1),
        _f(r.base_wall_best_us, 1),
        _f(r.share, 4),
        "" if r.chunk is None else str(r.chunk),
    ]


def write_csv(path: Path, columns: list[str], records: list[list[str]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(records)


def print_table(title: str, columns: list[str], records: list[list[str]], out) -> None:
    print(f"\n{title}", file=out)
    if not records:
        print("  (none)", file=out)
        return
    clipped = [[v if len(v) <= 60 else v[:57] + "..." for v in rec] for rec in records]
    widths = [max(len(c), *(len(rec[k]) for rec in clipped)) for k, c in enumerate(columns)]
    print("  " + "  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)), file=out)
    for rec in clipped:
        print("  " + "  ".join(v.ljust(w) for v, w in zip(rec, widths, strict=True)), file=out)


def report(path: Path, baseline_path: Path | None, top: int, out=None) -> int:
    out = out or sys.stdout
    run = load_run(path)
    baseline = load_run(baseline_path) if baseline_path else None
    attrs: dict[int, str] = {}
    stages: dict[int, str] = {}
    zones: HostZones | None = None
    if run.config.get("tracy") and run.instances:
        export_tracy(path, run.config)
        attrs = read_op_attrs(path / TRACY_OPS)
        stages = read_stages(path / HOST_ZONES)
        zones = read_host_zones(path / HOST_ZONES)
    ops = op_rows(run, attrs, stages, zones)
    segs = segment_rows(run, ops, baseline)
    t = totals(run, segs)
    write_csv(path / "ops.csv", OPS_COLUMNS, [op_record(r) for r in ops])
    write_csv(path / "segments.csv", SEG_COLUMNS, [seg_record(r) for r in segs])

    cfg = run.config
    print(
        f"segment_report {path}: ttiom {cfg.get('ttiom_commit')}, tt-metal {cfg.get('tt_metal_version')}, "
        f"{cfg.get('build_type')}, profiler {'on' if cfg.get('profiler') else 'off'}, segments {cfg.get('segments')}",
        file=out,
    )
    print(f"  load: start {cfg.get('load_start')}; end {cfg.get('load_end')}", file=out)
    if baseline:
        bc = baseline.config
        print(f"  baseline {baseline_path}: profiler {'on' if bc.get('profiler') else 'off'}", file=out)
    for mode in ("replay", "step", "prefill"):
        rows = sorted((r for r in ops if r.mode == mode), key=lambda r: -r.share)[:top]
        if mode == "prefill" and not rows:
            continue
        share_of = {"replay": "its segment", "step": "the step", "prefill": "its chunk"}[mode]
        print_table(
            f"ops, {mode} mode (share of {share_of}; top {top})", OPS_COLUMNS, [op_record(r) for r in rows], out
        )
    for mode in ("replay", "step", "prefill"):
        rows = sorted((r for r in segs if r.mode == mode), key=lambda r: -r.share)[:top]
        if mode == "prefill" and not rows:
            continue
        print_table(f"segments, {mode} mode (top {top})", SEG_COLUMNS, [seg_record(r) for r in rows], out)
    overheads, off = wall_check(segs)
    if overheads:
        print(
            f"\nreplay host overhead (median wall - Σ device - Σ gap: the trace launch and the Finish): median "
            f"{median(overheads):.1f} µs, {min(overheads):.1f} to {max(overheads):.1f} over {len(overheads)} segments",
            file=out,
        )
        if off:
            names = ", ".join(f"{r.segment.name} ({r.host_us:.1f} of {r.wall_us:.1f} µs)" for r in off)
            print(f"Σ device + Σ gap NOT within max(10 %, 50 µs) of the wall: {names}", file=out)
        else:
            print(f"Σ device + Σ gap within max(10 %, 50 µs) of the wall: all {len(overheads)} segments", file=out)
    print("\ntotals per class: mode class segments device_us gap_us (gaps before segments included)", file=out)
    for (mode, cls), (n, d, g) in sorted(t.per_class.items()):
        print(f"  {mode} {cls} {n} {d:.1f} {g:.1f}", file=out)
    if t.step_us is not None:
        mark = " (scaled per layer kind from the selection)" if t.step_scaled else " (all 81 segments measured)"
        print(f"whole step from replays: {t.step_us / 1000:.3f} ms{mark}", file=out)
    if t.step_mode_us is not None:
        print(f"whole step in step mode: device + gaps {t.step_mode_us / 1000:.3f} ms", file=out)
    if t.step_wall_ms:
        print(f"step wall: median {t.step_wall_ms[0]:.3f} ms, best {t.step_wall_ms[1]:.3f} ms", file=out)
    if baseline:
        bw = step_walls(baseline)
        if bw:
            print(f"baseline step wall: median {median(bw):.3f} ms, best {min(bw):.3f} ms", file=out)
    print_prefill(run, baseline, ops, zones, out)
    return 0


def print_prefill(run: Run, baseline: Run | None, ops: list[OpRow], zones: HostZones | None, out) -> None:
    """Per measured prefill chunk: its wall, Σ device, Σ gap and Σ host_us per layer kind and per stage, the host
    phases per layer kind and the Breakdown check."""
    base = [p for p in baseline.phases if p["mode"] == "prefill"] if baseline else []
    for phase in (p for p in run.phases if p["mode"] == "prefill"):
        c = phase["chunk"]
        line = f"\nprefill chunk {c} at {phase['position']}: wall {phase['wall_ms']:.3f} ms"
        off = next((p for p in base if p["chunk"] == c), None)
        if off:
            line += f" (baseline {off['wall_ms']:.3f} ms)"
        print(line + f", {phase.get('programs', '?')} programs", file=out)
        for title, key in (
            ("per layer kind", lambda r: f"{r.segment.cls} {r.segment.layer_kind}"),
            ("per stage", lambda r: r.stage),
        ):
            sums = prefill_sums(ops, c, key)
            if not sums:
                continue
            records = [
                [k, f"{d:.1f}", f"{g:.1f}", f"{h:.1f}"]
                for k, (d, g, h) in sorted(sums.items(), key=lambda kv: -kv[1][0] - kv[1][1])
            ]
            print_table(f"  {title}", ["key", "device_us", "gap_us", "host_us"], records, out)
        if zones is not None:
            by_kind: dict[str, list[HostPhase]] = defaultdict(list)
            for h in host_phases(run, phase, ops, zones):
                by_kind[h.kind].append(h)
            records = []
            for kind, hs in sorted(by_kind.items()):
                mean = lambda xs: statistics.mean(xs) if xs and None not in xs else None  # noqa: E731
                records.append(
                    [
                        kind,
                        str(len(hs)),
                        _f(mean([h.readback_us for h in hs]), 1),
                        _f(mean([h.pick_rows_us for h in hs]), 1),
                        _f(mean([h.route_us for h in hs]), 1),
                        _f(mean([h.cold_us for h in hs]), 1),
                    ]
                )
            print_table(
                "  host phases per layer (mean µs)",
                ["layer_kind", "layers", "readback_us", "pick_rows_us", "route_us", "cold_us"],
                records,
                out,
            )
        bd = phase.get("breakdown") or {}
        if bd:
            print("  breakdown: " + ", ".join(f"{k} {v:.1f}" for k, v in bd.items() if k.endswith("_ms")), file=out)
        for chk in breakdown_check(phase, ops, zones):
            verdict = "within" if chk.within else "NOT within"
            print(
                f"  {chk.name}: {chk.engine_us:.1f} vs {chk.profile_us:.1f} µs, {verdict} "
                f"{BREAKDOWN_TOLERANCE * 100:.0f} %",
                file=out,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttiom.perf.segment_report", description=__doc__.split("\n")[0])
    parser.add_argument("dir", type=Path, help="a segment_profile run directory")
    parser.add_argument("--baseline", type=Path, help="the same selection's run with --profiler off")
    parser.add_argument("--top", type=int, default=30, help="rows per printed table (default 30)")
    args = parser.parse_args(argv)
    try:
        return report(args.dir, args.baseline, args.top)
    except ReportError as e:
        print(f"segment_report: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
