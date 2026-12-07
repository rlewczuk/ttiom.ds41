# SPDX-License-Identifier: Apache-2.0
"""ttiom.quality.compare against Strata's compare (the vendored oracle), both reading the same files."""

import math

import pytest

from ttiom.quality import compare
from ttiom.quality.metrics import TargetMismatch
from ttiom.quality.rows import Row, read_rows, write_rows

from .conftest import SEGS, N, assert_matches_oracle, synthetic


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    teacher, run = synthetic()
    write_rows(d / "teacher.tsv", teacher)
    write_rows(d / "run.tsv", run)
    return d / "teacher.tsv", d / "run.tsv"


def test_synthetic_matches_the_oracle(files, oracle):
    teacher, run = files
    theirs = oracle.compare(oracle.read_run(str(teacher)), oracle.read_run(str(run)))
    assert theirs["all"]["positions"] == 3 * N - 3 and 0 < theirs["all"]["kl"]
    assert_matches_oracle(compare(read_rows(teacher), read_rows(run)), theirs)


def test_self_compare(files, oracle):
    rows = read_rows(files[0])
    ours = compare(rows, rows)
    assert_matches_oracle(ours, oracle.compare(oracle.read_run(str(files[0])), oracle.read_run(str(files[0]))))
    for seg, v in ours.items():
        assert v["kl"] == 0 and v["top1"] == 1.0 and v["ppl"] == v["ppl_ref"], seg
    assert ours["all"]["kl_p99"] == 0


def test_kl_p99_only_in_all(files):
    ours = compare(read_rows(files[0]), read_rows(files[1]))
    assert [k for k in ours if "kl_p99" in ours[k]] == ["all"]


def test_segments_in_the_teacher_s_order(files):
    teacher, run = read_rows(files[0]), read_rows(files[1])
    ours = compare(teacher, dict(reversed(run.items())))
    assert list(ours) == [*SEGS, "all"]


def test_a_target_mismatch_names_segment_and_position(files):
    teacher, run = read_rows(files[0]), read_rows(files[1])
    r = run["docs"][17]
    run["docs"][17] = Row(r.pos, r.target + 1, r.logp_target, r.argmax, r.logp_argmax, r.logp_eos, r.top64)
    with pytest.raises(TargetMismatch, match=r"^docs pos 17: target"):
        compare(teacher, run)


def test_no_shared_positions():
    ours = compare({"code": {}}, {"code": {}})
    assert list(ours) == ["all"] and ours["all"]["positions"] == 0 and math.isnan(ours["all"]["kl_p99"])


def _margin_row(pos: int, margin: float, argmax: int = 1) -> Row:
    """A row whose top-1/top-2 logp margin is `margin` nats, with `argmax` first."""
    top = ((argmax, -0.1), (argmax + 1, -0.1 - margin), *((100 + i, -20.0 - i) for i in range(62)))
    return Row(pos, argmax, -0.1, argmax, -0.1, None, top)


def test_confident_margin_rule():
    """A position is confident when the Teacher's margin is over 1 nat; exactly 1.0 is not. The run's own margin
    plays no part. top1_confident is the agreement over the confident positions, per segment and in `all`."""
    eps = 1e-9
    teacher = {
        "a": {0: _margin_row(0, 1.0), 1: _margin_row(1, 1.0 + eps), 2: _margin_row(2, 3.0), 3: _margin_row(3, 0.2)},
        "b": {0: _margin_row(0, 2.0), 1: _margin_row(1, 0.5)},
    }
    run = {
        # a: agrees at 0 (not confident), 1 (confident); disagrees at 2 (confident), 3 (not)
        "a": {
            0: _margin_row(0, 0.0),
            1: _margin_row(1, 5.0),
            2: _margin_row(2, 5.0, argmax=7),
            3: _margin_row(3, 9.0, 7),
        },
        "b": {0: _margin_row(0, 0.1), 1: _margin_row(1, 0.1)},
    }
    for s in run.values():  # the run's target must match the Teacher's
        for p, r in s.items():
            s[p] = Row(p, 1, r.logp_target, r.argmax, r.logp_argmax, r.logp_eos, r.top64)
    ours = compare(teacher, run)
    assert (ours["a"]["confident"], ours["a"]["top1_confident"]) == (2, 0.5)
    assert (ours["b"]["confident"], ours["b"]["top1_confident"]) == (1, 1.0)
    assert (ours["all"]["confident"], ours["all"]["top1_confident"]) == (3, 2 / 3)
    assert type(ours["all"]["confident"]) is int


def test_confident_nan_at_zero_confident_positions():
    teacher = {"a": {0: _margin_row(0, 0.5)}, "b": {0: _margin_row(0, 2.0)}}
    run = {"a": {0: _margin_row(0, 0.5)}}
    ours = compare(teacher, run)
    assert list(ours) == ["a", "all"]  # b shares no positions: still absent
    assert ours["a"]["confident"] == 0 and math.isnan(ours["a"]["top1_confident"])
    assert ours["all"]["confident"] == 0 and math.isnan(ours["all"]["top1_confident"])
    empty = compare({"code": {}}, {"code": {}})
    assert empty["all"]["confident"] == 0 and math.isnan(empty["all"]["top1_confident"])
