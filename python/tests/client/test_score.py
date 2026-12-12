# SPDX-License-Identifier: Apache-2.0
"""Engine.score's start and keep_from against build/ttiom --fake-backend (protocol 6, docs/ENGINE-JSONL.md § Requests):
what goes on the wire, which events are held, and the restore a start makes."""

import json

import pytest

from ttiom.client import Engine, RequestError

from .conftest import T

IDS = [3 + (k * 7) % 250 for k in range(300)]


@pytest.fixture(scope="module")
def engine(engine_bin):
    with Engine(engine=engine_bin, fake=True, sets=["prompt_cache.min_tokens=16"]) as engine:
        engine.wait_ready(timeout=T)
        yield engine


@pytest.fixture
def sent(engine, monkeypatch) -> list:
    lines = []
    write = Engine._write

    def record(self, message):
        lines.append(json.loads(json.dumps(message)))
        write(self, message)

    monkeypatch.setattr(Engine, "_write", record)
    return lines


def test_plain_score_sends_no_start_and_keeps_every_row(engine, sent):
    s = engine.score(IDS, timeout=T)
    assert "start" not in sent[-1]
    assert [e["pos"] for e in s.events] == list(range(299))
    assert s.dropped == 0 and s.final["positions"] == 299


def test_keep_from_counts_the_rows_below_it_and_holds_none(engine, sent):
    s = engine.score(IDS, timeout=T, keep_from=250)
    assert "start" not in sent[-1]
    assert [e["pos"] for e in s.events] == list(range(250, 299))
    assert s.dropped == 250 and s.final["positions"] == 299


def test_start_restores_the_prefix_and_writes_from_it(engine, sent):
    engine.complete(tokens=IDS[:200], max_tokens=1, temperature=0, cache={"history_end": 200}, timeout=T)
    full = engine.score(IDS, timeout=T)
    s = engine.score(IDS, timeout=T, start=200, keep_from=200)
    assert sent[-1]["start"] == 200
    assert s.final["cached_tokens"] == 200 and s.final["positions"] == 99 and s.dropped == 0
    strip = [{k: v for k, v in e.items() if k != "id"} for e in s.events]
    assert strip == [{k: v for k, v in e.items() if k != "id"} for e in full.events[200:]]


def test_a_bad_start_is_the_request_s_error(engine):
    with pytest.raises(RequestError, match="start"):
        engine.score(IDS[:3], timeout=T, start=2)
