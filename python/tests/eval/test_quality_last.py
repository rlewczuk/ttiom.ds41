# SPDX-License-Identifier: Apache-2.0
"""ttiom-eval quality --last N / --first M / --prefix-prefill (LONG-CHECK spec § Long-sample KL) on --fake over one
3,000-id segment, against synthetic Teacher rows for every position."""

import json
from pathlib import Path

import pytest

from ttiom.client import Engine
from ttiom.eval import cli, quality
from ttiom.eval.runs import fake_ids
from ttiom.quality.rows import Row, read_rows, write_rows

N_IDS = 3000
IDS = [(k * 37 + k // 11) % 256 for k in range(N_IDS)]


def _teacher(path: Path) -> Path:
    """A Teacher row for every position of IDS (targets after --fake's mapping), values made up."""
    f = fake_ids(IDS)
    rows = [
        Row(p, f[p + 1], -1.0, f[p + 1], -1.0, -9.0, tuple((3 + (p + j) % 256, -1.0 - 0.1 * j) for j in range(64)))
        for p in range(N_IDS - 1)
    ]
    write_rows(path, {"long": rows})
    return path


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("quality-last")
    ids = tmp / "long.ids.json"
    ids.write_text(json.dumps({"version": "v1", "seg_tokens": N_IDS, "segments": [{"name": "long", "ids": IDS}]}))
    return ids, _teacher(tmp / "teacher.tsv")


def _run(files, tmp: Path, *extra: str) -> tuple[Path, list, list, dict]:
    """One quality run (default config); (out dir, the Scores Engine.score returned, the request lines sent, the
    positions of segment "long" in each row file quality read, by path)."""
    ids, teacher = files
    out = tmp / "out"
    scores, sent, reads = [], [], {}
    score, write, read = Engine.score, Engine._write, quality.read_rows

    def spy_score(self, *args, **kwargs):
        scores.append(score(self, *args, **kwargs))
        return scores[-1]

    def spy_write(self, message):
        sent.append(message)
        write(self, message)

    def spy_read(path, keep=None):
        rows = read(path, keep)
        reads[Path(path)] = list(rows["long"])
        return rows

    argv = ["quality", "--fake", "--ids", str(ids), "--teacher", str(teacher), "--out", str(out), "--configs"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TTIOM_DATA_DIR", str(tmp / "data"))
        mp.setattr(Engine, "score", spy_score)
        mp.setattr(Engine, "_write", spy_write)
        mp.setattr(quality, "read_rows", spy_read)
        assert cli.main([*argv, "default", *extra]) == 0
    return out, scores, sent, reads


def _positions(out: Path) -> list[int]:
    return list(read_rows(out / "default" / "run.tsv")["long"])


def test_last_keeps_the_last_n_positions_and_holds_no_dropped_event(files, tmp_path):
    out, scores, sent, reads = _run(files, tmp_path, "--last", "64")
    assert _positions(out) == list(range(2935, 2999))
    (s,) = scores
    assert s.dropped == 2935 and len(s.events) == 64
    assert [m["type"] for m in sent] == ["score"] and "start" not in sent[0]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["options"] == {"last": 64, "first": None, "prefix_prefill": False}
    assert summary["configs"][0]["results"]["positions"] == 64
    assert reads[files[1]] == list(range(2935, 2999))
    assert "long" in (out / "default" / "compare.txt").read_text()


@pytest.fixture(scope="module")
def first(files, tmp_path_factory):
    return _run(files, tmp_path_factory.mktemp("first"), "--last", "64", "--first", "2000")


def test_first_cuts_the_segment_and_the_teacher_rows(files, first):
    out, scores, sent, reads = first
    assert _positions(out) == list(range(1935, 1999))
    assert reads[files[1]] == list(range(1935, 1999))  # read cut to the kept positions, not the 2,999 written
    assert len(sent[0]["tokens"]) == 2000 and scores[0].dropped == 1935
    assert json.loads((out / "summary.json").read_text())["configs"][0]["results"]["positions"] == 64


def test_prefix_prefill_is_one_generate_then_a_score_from_its_restore_point(files, first, tmp_path):
    out, scores, sent, _ = _run(files, tmp_path, "--last", "64", "--first", "2000", "--prefix-prefill")
    gen, score = sent
    assert gen["type"] == "generate" and len(gen["tokens"]) == 1935 and gen["cache"] == {"history_end": 1935}
    assert gen["max_tokens"] == 1 and gen["temperature"] == 0
    assert score["type"] == "score" and score["start"] == 1935 and len(score["tokens"]) == 2000
    assert scores[0].final["cached_tokens"] == 1935 and scores[0].dropped == 0
    assert _positions(out) == list(range(1935, 1999))
    # the fake rows depend on (position, id, previous id) only: the same bytes as scoring from 0
    assert (out / "default" / "run.tsv").read_bytes() == (first[0] / "default" / "run.tsv").read_bytes()


def test_prefix_prefill_needs_last(files, tmp_path, capsys):
    ids, teacher = files
    argv = ["quality", "--fake", "--ids", str(ids), "--teacher", str(teacher), "--out", str(tmp_path / "o")]
    assert cli.main([*argv, "--prefix-prefill"]) == 1
    assert "--prefix-prefill needs --last" in capsys.readouterr().err


def test_prefix_prefill_with_the_prompt_cache_off_fails_before_any_request(files, tmp_path, monkeypatch, capsys):
    ids, teacher = files
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    argv = ["quality", "--fake", "--ids", str(ids), "--teacher", str(teacher), "--out", str(tmp_path / "o")]
    argv += ["--configs", "default", "--last", "8", "--prefix-prefill", "--set", "prompt_cache.host.mib=0"]
    assert cli.main(argv) == 1
    assert "Prompt Cache is off" in capsys.readouterr().err


def test_baseline_rows_are_filtered_to_the_kept_positions(files, first, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    for suffix in ("", ".seg.json"):
        (base / f"teacher.tsv{suffix}").symlink_to(first[0] / "default" / f"run.tsv{suffix}")
    out, _, _, _ = _run(files, tmp_path, "--last", "64", "--first", "2000", "--baseline", str(base))
    paired = json.loads((out / "summary.json").read_text())["configs"][0]["results"]["paired"]
    assert paired["kl"]["delta"] == 0 and paired["top1"]["delta"] == 0  # no confident position in these rows


def test_a_baseline_with_every_position_is_read_cut_to_the_kept_ones(files, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    for suffix in ("", ".seg.json"):
        (base / f"teacher.tsv{suffix}").symlink_to(files[1].with_name(f"teacher.tsv{suffix}"))
    _, _, _, reads = _run(files, tmp_path, "--last", "64", "--first", "2000", "--baseline", str(base))
    assert reads[base / "teacher.tsv"] == list(range(1935, 1999))  # of the 2,999 rows in the file
