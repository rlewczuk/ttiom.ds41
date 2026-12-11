# SPDX-License-Identifier: Apache-2.0
"""trace: the fp32 Teacher's routing of a batch of documents as a REF routing trace (docs/formats.md § Routing
trace) with a JSON sidecar, the contract of `scripts/golden trace` (docs/REFDATA.md § Routing traces).

Each document runs on a fresh cache in calls of `chunk` positions; HF's forward is unchanged. A forward hook on every
recorded layer's router (`mlp.gate`, Qwen4MoeTextTopKRouter) takes its fp32 router logits and records the Usage
Profile's rule (arch § 11.1, § 11.4): softmax, the k picks by descending probability with ties to the lower expert id
(a stable sort; torch.topk's tie order is not relied on), the weights those probabilities over their sum. Rows whose
picks differ from HF's router_indices are counted: in order (ties_order_rows) and as sets (ties_set_rows, the ones
that change a profile)."""

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher.teacher import Teacher, usage, versions

from ttiom.ref import traces as _traces  # isort: skip  (python/src: the package puts it on sys.path)
from ttiom.ref.calibration.reader import sha256_file  # isort: skip

WRITER = "ttiom.ref teacher"
MODEL = "Qwen4-35B-A3B"
CHUNK = 2048


def routers(model: torch.nn.Module) -> list[M.Qwen4MoeTextTopKRouter]:
    """Every decoder layer's router, in layer order."""
    found = {}
    for name, m in model.named_modules():
        if isinstance(m, M.Qwen4MoeTextTopKRouter):
            found[int(name.split(".layers.")[1].split(".")[0])] = m
    return [found[i] for i in sorted(found)]


def pick(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(picks [T, k] int64, weights [T, k] fp32) of router logits [T, E]: fp32 softmax, the k largest probabilities,
    ties to the lower id, renormalized to sum 1."""
    probs = torch.softmax(logits, dim=-1, dtype=torch.float)
    order = torch.sort(probs, dim=-1, descending=True, stable=True).indices[:, :k]
    top = probs.gather(-1, order)
    return order, top / top.sum(dim=-1, keepdim=True)


class Recorder:
    """Forward hooks on the routers of layers 0..layers-1: per call, every layer's picks and weights on the host."""

    def __init__(self, model: torch.nn.Module, layers: int):
        gates = routers(model)
        if not 1 <= layers <= len(gates):
            raise ValueError(f"--layers {layers} is not in 1..{len(gates)}")
        off = [i for i, g in enumerate(gates) if not g.norm_topk_prob]
        if off:
            raise ValueError(f"norm_topk_prob is false at layers {off}: the profile's weights are renormalized")
        self.k = gates[0].top_k
        self.experts = gates[0].num_experts
        self.picks: list[list[np.ndarray]] = [[] for _ in range(layers)]
        self.weights: list[list[np.ndarray]] = [[] for _ in range(layers)]
        self.ties_order_rows = self.ties_set_rows = 0
        self._handles = [g.register_forward_hook(self._hook(i)) for i, g in enumerate(gates[:layers])]

    def _hook(self, layer: int):
        def hook(module, args, output):
            logits, _, hf = output
            picks, weights = pick(logits, self.k)
            self.ties_order_rows += int((picks != hf).any(dim=-1).sum())
            same = (picks.sort(dim=-1).values == hf.sort(dim=-1).values).all(dim=-1)
            self.ties_set_rows += int((~same).sum())
            self.picks[layer].append(picks.to("cpu", torch.int16).numpy())
            self.weights[layer].append(weights.to("cpu", torch.float32).numpy())

        return hook

    def take(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """The rows recorded since the last take, per layer [T, k], and clear them."""
        picks = [np.concatenate(p) for p in self.picks]
        weights = [np.concatenate(w) for w in self.weights]
        for x in (*self.picks, *self.weights):
            x.clear()
        return picks, weights

    def remove(self) -> None:
        for h in self._handles:
            h.remove()


def since_start() -> float:
    """Seconds since this process started (/proc/self/stat's starttime), so the imports count."""
    ticks = int(Path("/proc/self/stat").read_text().rpartition(")")[2].split()[19])  # field 22
    return time.clock_gettime(time.CLOCK_BOOTTIME) - ticks / os.sysconf("SC_CLK_TCK")


def sidecar_path(out: Path) -> Path:
    """OUT.trace's sidecar OUT.json; ValueError when out does not end in .trace."""
    out = Path(out)
    if out.suffix != ".trace":
        raise ValueError(f"--out {out} must end in .trace")
    return out.with_suffix(".json")


def run(
    teacher: Teacher,
    out: Path,
    docs: Sequence[_traces.Document],
    *,
    layers: int,
    batch: int | None = None,
    chunk: int = CHUNK,
    argv: Sequence[str] | None = None,
) -> dict:
    """One batch: every document's routing at layers 0..layers-1 written to OUT (through OUT.tmp) and its sidecar
    OUT.json (through OUT.json.tmp); the sidecar is renamed first, then the trace. Returns the sidecar."""
    out = Path(out)
    side = sidecar_path(out)
    trace_tmp, side_tmp = out.with_name(out.name + ".tmp"), side.with_name(side.name + ".tmp")
    teacher.configure()  # fp32, sparse QSA, no transform: the Teacher
    cuda = teacher.device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(teacher.device)
        torch.cuda.reset_peak_memory_stats(teacher.device)
    recorder = Recorder(teacher.model, layers)
    start = time.monotonic()
    try:
        with (
            usage() as used,
            _traces.TraceWriter(trace_tmp, layers, writer=WRITER, experts=recorder.experts, model=MODEL) as writer,
        ):
            for d in docs:
                n = len(d.ids)
                for _ in teacher.calls(d.ids, [*range(chunk, n, chunk), n]):
                    pass
                picks, weights = recorder.take()
                writer.document(d.session, picks, weights, d.decode)
    finally:
        recorder.remove()
    forward_s = time.monotonic() - start
    wall_s = since_start()
    tokens = sum(len(d.ids) for d in docs)
    sidecar = {
        "batch": batch,
        "layers": layers,
        "documents": [{"session": d.session, "tokens": len(d.ids)} for d in docs],
        "tokens": tokens,
        "wall_s": round(wall_s, 3),
        "load_s": teacher.load_info.get("seconds"),
        "forward_s": round(forward_s, 3),
        "tokens_per_s": round(tokens / wall_s, 3),
        "forward_tokens_per_s": round(tokens / forward_s, 3) if forward_s > 0 else None,
        "chunk": chunk,
        "peak_gpu_bytes": torch.cuda.max_memory_reserved(teacher.device) if cuda else 0,
        "peak_host_bytes": max(used.peak_host_bytes, teacher.load_info.get("peak_host_bytes", 0)),
        "ties_order_rows": recorder.ties_order_rows,
        "ties_set_rows": recorder.ties_set_rows,
        "trace_sha256": sha256_file(trace_tmp),
        "provenance": {
            "checkpoint": teacher.checkpoint_info(),
            "precision": str(teacher.precision),
            "qsa": teacher.qsa,
            "versions": versions(),
            "argv": list(argv) if argv is not None else None,
        },
    }
    side_tmp.write_text(json.dumps(sidecar, indent=2) + "\n")
    os.replace(side_tmp, side)
    os.replace(trace_tmp, out)
    return sidecar
