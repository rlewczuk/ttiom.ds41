# SPDX-License-Identifier: Apache-2.0
"""Strata's compare (tools/quant_quality.py L279-320) in float64 numpy: top-1 agreement, KL(Teacher || run) over the
Teacher's top 64 and the perplexity of each, per segment and for `all`; plus top-1 agreement on the confident
positions (the Teacher's top-1/top-2 margin over CONFIDENT_NATS)."""

import math

import numpy as np

from ttiom.quality.rows import Row

CONFIDENT_NATS = 1.0  # a position is confident when the Teacher's top64[0].logp - top64[1].logp is over this


class TargetMismatch(ValueError):
    pass


def _segment(name: str, teacher: dict[int, Row], run: dict[int, Row]) -> tuple[int, int, float, float, np.ndarray]:
    """(n, agree, nll of the Teacher, nll of the run, the KL of each position) over the shared positions."""
    pos = sorted(set(teacher) & set(run))
    if not pos:
        return 0, 0, 0.0, 0.0, np.zeros(0)
    t = [teacher[q] for q in pos]
    r = [run[q] for q in pos]
    for q, a, b in zip(pos, t, r, strict=True):
        if a.target != b.target:
            raise TargetMismatch(f"{name} pos {q}: target {a.target} != {b.target} (not the same text)")
    t_ids = np.array([[i for i, _ in x.top64] for x in t])
    t_lp = np.array([[lp for _, lp in x.top64] for x in t])
    r_ids = np.array([[i for i, _ in x.top64] for x in r])
    r_lp = np.array([[lp for _, lp in x.top64] for x in r])
    # the run's logp of each Teacher token: its last listing (as dict() keeps it), else the run's lowest logp
    match = t_ids[:, :, None] == r_ids[:, None, :]
    last = match.shape[2] - 1 - np.argmax(match[:, :, ::-1], axis=2)
    mapped = np.where(match.any(axis=2), np.take_along_axis(r_lp, last, axis=1), r_lp.min(axis=1, keepdims=True))
    pr, pa = np.exp(t_lp), np.exp(mapped)
    pr, pa = pr / pr.sum(axis=1, keepdims=True), pa / pa.sum(axis=1, keepdims=True)
    terms = np.where(pr > 0, pr * np.log(np.where(pr > 0, pr, 1.0) / pa), 0.0)
    kls = terms.sum(axis=1)
    agree = sum(a.argmax == b.argmax for a, b in zip(t, r, strict=True))
    nll_t = -float(np.sum([x.logp_target for x in t]))
    nll_r = -float(np.sum([x.logp_target for x in r]))
    return len(pos), int(agree), nll_t, nll_r, kls


def per_position(name: str, teacher: dict[int, Row], run: dict[int, Row]) -> dict[str, np.ndarray]:
    """Over the shared positions, in position order: `pos`, `agree` (1.0 where the argmaxes agree), `kl` (as
    _segment) and `confident` (the Teacher's margin over CONFIDENT_NATS). A target mismatch raises TargetMismatch."""
    pos = sorted(set(teacher) & set(run))
    kls = _segment(name, teacher, run)[4]
    return {
        "pos": np.array(pos, dtype=np.int64),
        "agree": np.array([teacher[q].argmax == run[q].argmax for q in pos], dtype=float),
        "kl": kls,
        "confident": np.array([_margin(teacher[q]) > CONFIDENT_NATS for q in pos], dtype=bool),
    }


def _margin(row: Row) -> float:
    return row.top64[0][1] - row.top64[1][1]


def _confident(teacher: dict[int, Row], run: dict[int, Row]) -> tuple[int, int]:
    """(confident positions, agreements among them) over the shared positions."""
    n = agree = 0
    for q in set(teacher) & set(run):
        if _margin(teacher[q]) > CONFIDENT_NATS:
            n += 1
            agree += teacher[q].argmax == run[q].argmax
    return n, agree


def _ratio(a: int, n: int) -> float:
    return a / n if n else float("nan")


def compare(teacher: dict[str, dict[int, Row]], run: dict[str, dict[int, Row]]) -> dict:
    """read_rows' Teacher and run -> Strata's compare result: per segment of the Teacher (in its order) that shares
    positions with the run `positions`, `top1`, `kl`, `ppl_ref` (the Teacher's), `ppl`; then `all`, with `kl_p99`.
    Each ends with `confident` (the count of confident positions) and `top1_confident` (the agreement over them, NaN
    at 0). A position whose targets differ raises TargetMismatch."""
    res: dict = {}
    every, n_all, agree_all, nll_t_all, nll_r_all, kl_all = [], 0, 0, 0.0, 0.0, 0.0
    conf_all, conf_agree_all = 0, 0
    for name, rows in teacher.items():
        n, agree, nll_t, nll_r, kls = _segment(name, rows, run.get(name, {}))
        conf, conf_agree = _confident(rows, run.get(name, {}))
        if n:
            kl = float(kls.sum())
            res[name] = {
                "positions": n,
                "top1": agree / n,
                "kl": kl / n,
                "ppl_ref": math.exp(nll_t / n),
                "ppl": math.exp(nll_r / n),
                "confident": conf,
                "top1_confident": _ratio(conf_agree, conf),
            }
            kl_all += kl
        every.append(kls)
        n_all += n
        agree_all += agree
        nll_t_all += nll_t
        nll_r_all += nll_r
        conf_all += conf
        conf_agree_all += conf_agree
    kls = np.sort(np.concatenate(every)) if every else np.zeros(0)
    d = max(n_all, 1)
    res["all"] = {
        "positions": n_all,
        "top1": agree_all / d,
        "kl": kl_all / d,
        "kl_p99": float(kls[int(0.99 * (len(kls) - 1))]) if len(kls) else float("nan"),
        "ppl_ref": math.exp(nll_t_all / d),
        "ppl": math.exp(nll_r_all / d),
        "confident": conf_all,
        "top1_confident": _ratio(conf_agree_all, conf_all),
    }
    return res
