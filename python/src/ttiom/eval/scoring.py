# SPDX-License-Identifier: Apache-2.0
"""Score requests to Strata rows (Epic spec § Strata rows): EVAL maps events to TEACHER's Row, rows.py writes them."""

import time
from collections.abc import Mapping, Sequence

from ttiom.client import Engine
from ttiom.eval.runs import RunError
from ttiom.quality.rows import Row


def row(event: dict) -> Row:
    return Row(
        event["pos"],
        event["target"],
        event["logp"],
        event["argmax"],
        event["logp_argmax"],
        event["logp_eos"],
        tuple((int(i), float(lp)) for i, lp in event["top"]),
    )


def score_segments(
    engine: Engine,
    segments: Mapping[str, Sequence[int]],
    timeout: float | None = None,
    finals: list | None = None,
    keep_from: Mapping[str, int] | None = None,
    prefix_prefill: bool = False,
) -> dict[str, list[Row]]:
    """One score request per segment, in order, all within timeout seconds. Each request's final is appended to finals
    when given. keep_from {segment: P}: the rows of positions below P are dropped as they arrive (Engine.score), and the
    kept positions must be exactly P … len - 2 (0 … len - 2 without it), else RunError. Without prefix_prefill every
    position is still scored from 0, and `dropped` must be P. With it, a segment with P > 0 first runs a generate of
    ids[:P] (max_tokens 1, temperature 0, history_end P: a Restore Point at P, its final not in finals), then the score
    from start P, which must report cached_tokens P and drop nothing."""
    deadline = None if timeout is None else time.monotonic() + timeout

    def left() -> float | None:
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    out = {}
    for name, ids in segments.items():
        P = 0 if keep_from is None else keep_from.get(name, 0)
        start = P if prefix_prefill else 0
        if start > 0:
            engine.complete(tokens=ids[:P], max_tokens=1, temperature=0, cache={"history_end": P}, timeout=left())
        score = engine.score(ids, timeout=left(), start=start, keep_from=P if keep_from is not None else None)
        events = score.events  # sorted by pos
        if finals is not None:
            finals.append(score.final)
        if start > 0 and score.final.get("cached_tokens") != P:
            raise RunError(
                f"segment {name}: the score from start {P} restored {score.final.get('cached_tokens')} tokens, "
                f"not {P} (the Restore Point of its prefix generate is gone?)"
            )
        if score.dropped != P - start:
            raise RunError(f"segment {name}: {score.dropped} score rows dropped below {P}, expected {P - start}")
        got = [e["pos"] for e in events]
        if got != list(range(P, len(ids) - 1)):
            raise RunError(
                f"segment {name}: {len(got)} score rows for {len(ids)} ids, need positions {P}-{len(ids) - 2}"
            )
        out[name] = [row(e) for e in events]
    return out
