# SPDX-License-Identifier: Apache-2.0
"""ttiom.quality.paired.pair: the paired 64-position block bootstrap of run - base (QUANT-FORMATS' qf.pair and
QUANT-METHODS' qa.pair_conf)."""

import math

import numpy as np
import pytest

from ttiom.quality import compare
from ttiom.quality.metrics import TargetMismatch
from ttiom.quality.paired import BLOCK, blocks, pair
from ttiom.quality.rows import Row

from .conftest import synthetic

KEYS = ("top1", "top1_confident", "kl")


def _row(pos: int, argmax: int = 1, margin: float = 2.0, target: int = 1) -> Row:
    """Top-1 `argmax`, then the other of tokens 1/2 `margin` nats below, then 62 low tokens."""
    other = 2 if argmax == 1 else 1
    top = ((argmax, -0.1), (other, -0.1 - margin), *((100 + i, -20.0 - i) for i in range(62)))
    return Row(pos, target, -0.1, argmax, -0.1, None, top)


def _seg(n: int, **kw) -> dict[int, Row]:
    return {p: _row(p, **kw) for p in range(n)}


def _rows_dict(seed: int = 7):
    t, r = synthetic(seed)
    return {s: {x.pos: x for x in v} for s, v in t.items()}, {s: {x.pos: x for x in v} for s, v in r.items()}


def test_run_equal_to_base_gives_zero():
    teacher, run = _rows_dict()
    got = pair(teacher, run, run)
    assert list(got) == list(KEYS)
    for k in KEYS:
        assert got[k] == {"delta": 0.0, "lo": 0.0, "hi": 0.0}, k


def test_against_the_teacher_is_compare_s_level():
    """base None is the Teacher itself: delta = compare's value - 1 for top-1, and compare's KL."""
    teacher, run = _rows_dict()
    c = compare(teacher, run)["all"]
    got = pair(teacher, run, None)
    assert got["top1"]["delta"] == pytest.approx(c["top1"] - 1, abs=1e-15)
    assert got["top1_confident"]["delta"] == pytest.approx(c["top1_confident"] - 1, abs=1e-15)
    assert got["kl"]["delta"] == pytest.approx(c["kl"], rel=1e-12)
    for k in KEYS:
        assert got[k]["lo"] <= got[k]["delta"] <= got[k]["hi"], k


def test_known_difference():
    """130 confident positions, the base agrees everywhere, the run misses 3 and wins none: delta -3/130."""
    teacher = {"a": _seg(130)}
    base = {"a": _seg(130)}
    run = {"a": {p: _row(p, argmax=2 if p in (3, 70, 129) else 1) for p in range(130)}}
    got = pair(teacher, run, base)
    assert got["top1"]["delta"] == -3 / 130
    assert got["top1_confident"]["delta"] == -3 / 130
    assert got["kl"]["delta"] > 0 and got["kl"]["lo"] >= 0


def test_same_seed_same_interval():
    teacher, run = _rows_dict()
    _, base = _rows_dict(seed=8)
    for s in base:  # same text: the Teacher's targets
        for p, r in base[s].items():
            base[s][p] = Row(p, teacher[s][p].target, r.logp_target, r.argmax, r.logp_argmax, r.logp_eos, r.top64)
    a, b = pair(teacher, run, base, seed=3), pair(teacher, run, base, seed=3)
    assert a == b
    assert pair(teacher, run, base, seed=4)["kl"] != a["kl"]


def test_block_layout():
    """Blocks of 64 consecutive positions within each segment, the last one of a segment shorter."""
    sums, ns = blocks([np.ones(130), np.arange(3.0)])
    assert BLOCK == 64
    assert ns.tolist() == [64, 64, 2, 3]
    assert sums.tolist() == [64, 64, 2, 3]


def test_confident_ratio_with_blocks_without_confident_positions():
    """Confident top-1 is Σ diff / Σ confident count over the resampled blocks: blocks with no confident position
    only add to neither, and a resample of only such blocks is dropped rather than giving NaN."""
    teacher = {"a": {p: _row(p, margin=0.5 if p < 64 else 2.0) for p in range(128)}}  # block 0 has 0 confident
    run = {"a": {p: _row(p, argmax=2 if p in (0, 1, 64, 65, 66, 67) else 1) for p in range(128)}}
    got = pair(teacher, run, None)
    assert got["top1_confident"]["delta"] == -4 / 64
    assert got["top1"]["delta"] == -6 / 128
    c = got["top1_confident"]
    assert math.isfinite(c["lo"]) and math.isfinite(c["hi"])
    assert c["lo"] == c["hi"] == -4 / 64  # every kept resample holds only block 1's ratio


def test_no_confident_position_gives_nan():
    teacher = {"a": _seg(10, margin=0.5)}
    got = pair(teacher, {"a": _seg(10)}, None)
    assert all(math.isnan(v) for v in got["top1_confident"].values())
    assert got["top1"]["delta"] == 0.0


def test_base_missing_a_position_raises():
    teacher, run = {"a": _seg(10), "b": _seg(10)}, {"a": _seg(10), "b": _seg(10)}
    base = {"a": _seg(10), "b": {p: _row(p) for p in range(10) if p not in (4, 7)}}
    with pytest.raises(ValueError, match=r"^b: base lacks pos 4$"):
        pair(teacher, run, base)
    with pytest.raises(ValueError, match=r"^b: base lacks pos 0$"):
        pair(teacher, run, {"a": _seg(10)})


def test_a_larger_base_pairs():
    """The run's positions decide; a base with more (e.g. long ceiling rows for a --last run) is fine."""
    teacher, base = {"a": _seg(200), "b": _seg(50)}, {"a": _seg(200), "b": _seg(50)}
    run = {"a": {p: _row(p, argmax=2 if p == 150 else 1) for p in range(100, 200)}}
    got = pair(teacher, run, base)
    assert got["top1"]["delta"] == -1 / 100


def test_a_target_mismatch_raises():
    teacher, run = {"a": _seg(10)}, {"a": _seg(10)}
    base = {"a": {**_seg(10), 5: _row(5, target=9)}}
    with pytest.raises(TargetMismatch, match=r"^a pos 5: target"):
        pair(teacher, run, base)
    with pytest.raises(TargetMismatch):
        pair(teacher, base, None)
