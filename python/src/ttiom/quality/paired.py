# SPDX-License-Identifier: Apache-2.0
"""Paired 95 % block-bootstrap intervals of run - base for top-1, confident top-1 and KL against the Teacher: a port
of QUANT-FORMATS' qf.py (per_position, blocks, bootstrap, pair) and QUANT-METHODS' qa.py (pair_conf)."""

import numpy as np

from ttiom.quality.metrics import per_position
from ttiom.quality.rows import Row

BLOCK = 64  # consecutive positions per block, within a segment
RESAMPLES = 4000


def blocks(values: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(sum, count) of each block of BLOCK consecutive values of each segment's array; a segment's last block may be
    shorter."""
    sums, ns = [], []
    for x in values:
        for i in range(0, len(x), BLOCK):
            sums.append(x[i : i + BLOCK].sum())
            ns.append(len(x[i : i + BLOCK]))
    return np.array(sums, dtype=float), np.array(ns, dtype=float)


def _bootstrap(sums: np.ndarray, ns: np.ndarray, seed: int) -> dict:
    """Σ sums / Σ ns, with the 2.5th and 97.5th percentiles over RESAMPLES resamples of the blocks with replacement.
    A resample whose counts sum to 0 (only blocks without a confident position) is dropped; none left gives NaN."""
    if not ns.sum():
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(RESAMPLES, len(sums)))
    n = ns[idx].sum(1)
    keep = n > 0
    boot = sums[idx].sum(1)[keep] / n[keep]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": float(sums.sum() / ns.sum()), "lo": float(lo), "hi": float(hi)}


def pair(
    teacher: dict[str, dict[int, Row]],
    run: dict[str, dict[int, Row]],
    base: dict[str, dict[int, Row]] | None,
    *,
    seed: int = 0,
) -> dict:
    """read_rows' Teacher, run and base -> {"top1", "top1_confident", "kl"}, each {"delta", "lo", "hi"} of run - base
    over the positions the Teacher and the run share (segments in the Teacher's order, positions in order). base None
    is the Teacher itself (agreement 1, KL 0). The base must hold every one of those positions, else ValueError; a
    target mismatch raises TargetMismatch."""
    agree, conf, conf_n, kl = [], [], [], []
    for name, trows in teacher.items():
        r = per_position(name, trows, run.get(name, {}))
        if not len(r["pos"]):
            continue
        if base is None:
            b_agree, b_kl = np.ones_like(r["agree"]), np.zeros_like(r["kl"])
        else:
            brows = base.get(name, {})
            missing = [int(p) for p in r["pos"] if p not in brows]
            if missing:
                raise ValueError(f"{name}: base lacks pos {missing[0]}")
            b = per_position(name, trows, {int(p): brows[p] for p in r["pos"]})
            b_agree, b_kl = b["agree"], b["kl"]
        d = r["agree"] - b_agree
        m = r["confident"].astype(float)
        agree.append(d)
        conf.append(d * m)
        conf_n.append(m)
        kl.append(r["kl"] - b_kl)
    s_agree, n = blocks(agree)
    s_conf, _ = blocks(conf)
    n_conf, _ = blocks(conf_n)
    return {
        "top1": _bootstrap(s_agree, n, seed),
        "top1_confident": _bootstrap(s_conf, n_conf, seed),
        "kl": _bootstrap(blocks(kl)[0], n, seed),
    }
