# SPDX-License-Identifier: Apache-2.0
"""The Hot Experts' prefill passes of a profiled segment_profile run (docs/PERF.md § Segment profiles).

    uv run --project python python -m ttiom.perf.moe_passes <run dir> [--chunk N] [--k K] [--rows R]

Reads the run's ops.csv (written by segment_report) and config.json. Per measured prefill chunk, over the `moe_hot`
stage: the grouped `mxfp4_matmul` calls per [n, Mg] (from the first input's shape [1, n, Mg, K]; three calls a pass:
gate, up, down), the passes per layer, the padded rows (Σ n·Mg over the passes) against the valid rows (k × chunk rows
× layers: every pick Hot, as the Qwen profile target requires), and the other ops by family with their calls and
Σ device ms. BinaryNg is split into the FFN multiplies and the k-plane adds ([1, 1, rows, ·]); a Unary over the
[1, 1, k·rows, ·] combine buffer is its zero fill. Then the distinct [n, Mg] over every chunk.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

K_BY_MODEL = {"qwen4": 8, "deepseek": 6}  # MoeShape::k: picks per row
CHUNK_ROWS = 2048  # chunk_tokens of the profiled prefill chunks
MXFP4 = "Mxfp4MatmulDeviceOperation"
SHAPE = re.compile(r"in (\d+)x(\d+)x(\d+)x(\d+) ")


class MoePassesError(Exception):
    """A run the tables cannot be made from (exit 1)."""


@dataclass
class Glue:
    calls: int = 0
    ms: float = 0.0


@dataclass
class Chunk:
    chunk: int
    layers: int = 0
    passes: int = 0
    padded_rows: int = 0
    valid_rows: int = 0
    mxfp4_ms: float = 0.0
    calls_per_shape: dict[tuple[int, int], int] = field(default_factory=dict)
    ms_per_shape: dict[tuple[int, int], float] = field(default_factory=dict)
    glue: dict[str, Glue] = field(default_factory=dict)
    unresolved: int = 0  # calls whose attrs name no shape (a cached op message)

    @property
    def passes_per_layer(self) -> float:
        return self.passes / self.layers if self.layers else 0.0


@dataclass
class Tables:
    k: int
    rows: int
    chunks: dict[int, Chunk]
    shapes: set[tuple[int, int]]


def first_shape(attrs: str) -> tuple[int, int, int, int] | None:
    m = SHAPE.search(attrs + " ")
    return tuple(int(v) for v in m.groups()) if m else None  # type: ignore[return-value]


def family(op: str, shape: tuple[int, int, int, int] | None, k: int, rows: int) -> str:
    name = op.replace("DeviceOperation", "").replace("Operation", "")
    if name == "BinaryNg":
        add = shape is not None and shape[1] == 1 and shape[2] == rows
        return "BinaryNg add (k planes)" if add else "BinaryNg multiply (FFN)"
    if name == "Unary" and shape is not None and shape[1] == 1 and shape[2] == k * rows:
        return "Unary (yall zero fill)"
    return name


def tables(run_dir: Path, *, rows: int = CHUNK_ROWS, k: int | None = None) -> Tables:
    config = json.loads((run_dir / "config.json").read_text())
    if k is None:
        model = config.get("model")
        if model not in K_BY_MODEL:
            raise MoePassesError(f"no k for model {model!r}: pass --k")
        k = K_BY_MODEL[model]
    chunks: dict[int, Chunk] = {}
    layers: dict[int, set[int]] = defaultdict(set)
    with open(run_dir / "ops.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["mode"] != "prefill" or r["stage"] != "moe_hot":
                continue
            c = chunks.setdefault(int(r["chunk"]), Chunk(int(r["chunk"])))
            shape = first_shape(r["attrs"])
            ms = float(r["device_us"]) / 1e3
            if r["op"] == MXFP4:
                layers[c.chunk].add(int(r["layer"]))
                c.mxfp4_ms += ms
                if shape is None:
                    c.unresolved += 1
                    continue
                key = (shape[1], shape[2])
                c.calls_per_shape[key] = c.calls_per_shape.get(key, 0) + 1
                c.ms_per_shape[key] = c.ms_per_shape.get(key, 0.0) + ms
                continue
            g = c.glue.setdefault(family(r["op"], shape, k, rows), Glue())
            g.calls += 1
            g.ms += ms
    for c in chunks.values():
        calls = sum(c.calls_per_shape.values())
        if calls % 3:
            raise MoePassesError(f"chunk {c.chunk}: {calls} grouped mxfp4_matmul calls, not 3 a pass")
        c.passes = calls // 3
        c.padded_rows = sum(n * mg * v for (n, mg), v in c.calls_per_shape.items()) // 3
        c.layers = len(layers[c.chunk])
        c.valid_rows = k * rows * c.layers
    shapes = {s for c in chunks.values() for s in c.calls_per_shape}
    return Tables(k, rows, dict(sorted(chunks.items())), shapes)


def render(t: Tables, chunk: int | None) -> str:
    out = []
    for c in t.chunks.values():
        if chunk is not None and c.chunk != chunk:
            continue
        ratio = c.padded_rows / c.valid_rows if c.valid_rows else float("nan")
        out.append(
            f"chunk {c.chunk}: {c.layers} layers, {c.passes} passes ({c.passes_per_layer:.2f} a layer), "
            f"padded rows {c.padded_rows:,}, valid rows {c.valid_rows:,} (k {t.k} x {t.rows} x {c.layers}), "
            f"padded/valid {ratio:.3f}, mxfp4_matmul {c.mxfp4_ms:.1f} ms"
            + (f", {c.unresolved} calls without shapes" if c.unresolved else "")
        )
        out.append("  [n, Mg]      calls   passes   Σ device ms")
        for (n, mg), v in sorted(c.calls_per_shape.items(), key=lambda kv: (-kv[0][1], -kv[0][0])):
            out.append(f"  {f'[{n}, {mg}]':12} {v:6} {v // 3:8} {c.ms_per_shape[(n, mg)]:13.1f}")
        out.append("  glue family                 calls   Σ device ms")
        for name, g in sorted(c.glue.items(), key=lambda kv: -kv[1].ms):
            out.append(f"  {name:26} {g.calls:6} {g.ms:13.1f}")
        out.append(
            f"  glue total                  {sum(g.calls for g in c.glue.values()):5} "
            f"{sum(g.ms for g in c.glue.values()):13.1f}"
        )
    shapes = ", ".join(f"[{n}, {mg}]" for n, mg in sorted(t.shapes, key=lambda s: (-s[1], -s[0])))
    out.append(f"distinct [n, Mg] over {len(t.chunks)} chunks: {len(t.shapes)}: {shapes}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttiom.perf.moe_passes", description=__doc__.split("\n")[0])
    parser.add_argument("dir", type=Path, help="a profiled segment_profile run directory, after segment_report")
    parser.add_argument("--chunk", type=int, help="print only this measured chunk (the shape count is over all)")
    parser.add_argument("--k", type=int, help="picks per row (default: by config.json's model)")
    parser.add_argument("--rows", type=int, default=CHUNK_ROWS, help=f"rows a chunk (default {CHUNK_ROWS})")
    args = parser.parse_args(argv)
    try:
        print(render(tables(args.dir, rows=args.rows, k=args.k), args.chunk))
    except MoePassesError as e:
        print(f"moe_passes: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
