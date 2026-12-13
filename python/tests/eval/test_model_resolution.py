# SPDX-License-Identifier: Apache-2.0
"""The Model from ready.model, and what each kind sends on --fake: DeepSeek's token lists pinned by sha256
(recorded on the tree before ttiom-eval took its Model from ready.model); one Model per invocation; no Model
literal in ttiom-eval."""

import hashlib
import json
import re

import pytest

from ttiom.client import Engine
from ttiom.eval import cli, quality, server_speed
from ttiom.models import MODELS, by_id
from ttiom.quality.rows import Row, write_rows

from .conftest import ROOT, SPEED, STUB_HEAD, write_stub


class _Stop(Exception):
    """Ends a recorded run once its requests are known."""


def _sha(requests: list) -> str:
    return hashlib.sha256(json.dumps(requests).encode()).hexdigest()


@pytest.fixture
def sent(monkeypatch) -> list:
    """Every generate, score and count request's [type, tokens] in the order the engines got them."""
    out = []
    write = Engine._write

    def record(self, message):
        if message.get("type") in ("generate", "score", "count") and "tokens" in message:
            out.append([message["type"], message["tokens"]])
        write(self, message)

    monkeypatch.setattr(Engine, "_write", record)
    return out


def _main(tmp_path, monkeypatch, engine_bin, *argv) -> int:
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    # The default SSD Tier's O_DIRECT I/O on $TTIOM_TMP_DIR's disk queues behind other writers (10.9 s at load 16.9).
    cache = ("--cache-dir", str(tmp_path / "cache")) if argv[0] == "cache-restore" else ()
    return cli.main([*argv, "--fake", "--engine", str(engine_bin), "--out", str(tmp_path / "out"), *cache])


# The DeepSeek token lists, from the tree before the change (19a5977f).
DEEPSEEK = {
    "speed": "5832ab795dd7031f2af0be859c28519a94a43061c089470248bb4c453fe9bfd0",
    "speed-32k": "93886c4afd196cbcc2b92838dd87981cb8a3e8f90bf0bfbda0203ee8966d73ca",
    "repro": "b1ddc512dd5d9acfd704fe2d010c6308b876fcbab798e7a7713118ec4f00dee2",
    "batch-speed": "16dc5e441ab0c1e6568f73fa8f5c16f4031e10ccea3f640a940cd5893e77cc96",
    "cache-restore": "f98b31f38ad5bc71de54d961444af5a4a4b0233d197f57576a17a3fc04ddf93b",
    "quality": "2f054f16703873a44dc79968df822d78619e41a2984e5de52438ff1906a26e6f",
}
KINDS = {
    "speed": ("speed",),
    "speed-32k": ("speed", "--prompt-tokens", "32768"),
    "repro": ("repro",),
    "batch-speed": ("batch-speed", "--sessions", "1,8", "--tokens", "16", "--set", "fake.step_ms=1"),
    "cache-restore": ("cache-restore", "--prompt-tokens", "40000", "--repeats", "1"),
}


@pytest.mark.parametrize("kind", list(KINDS))
def test_deepseek_sends_what_it_sent_before(kind, sent, engine_bin, tmp_path, monkeypatch):
    assert _main(tmp_path, monkeypatch, engine_bin, *KINDS[kind]) == 0
    assert _sha(sent) == DEEPSEEK[kind]


def test_deepseek_quality_scores_what_it_scored_before(engine_bin, tmp_path, monkeypatch):
    """The default Teacher set's segments (the Teacher rows only have to exist)."""
    (tmp_path / "data" / "teacher").mkdir(parents=True)
    write_rows(tmp_path / "data" / "teacher" / "teacher.tsv", {"x": [Row(0, 1, -1.0, 1, -1.0, -2.0, ((1, -1.0),))]})
    got = []

    def score(engine, segments, timeout=None, finals=None, **_):
        got.extend(["score", list(s)] for s in segments.values())
        raise _Stop

    monkeypatch.setattr(quality, "score_segments", score)
    with pytest.raises(_Stop):
        _main(tmp_path, monkeypatch, engine_bin, "quality", "--configs", "default")
    assert _sha(got) == DEEPSEEK["quality"]


@pytest.fixture
def posted(monkeypatch) -> list:
    """The `model` of every chat Request posted to a server."""
    out = []
    post = server_speed.post_stream

    def record(port, key, request, timeout):
        out.append(request.get("model"))
        return post(port, key, request, timeout)

    monkeypatch.setattr(server_speed, "post_stream", record)
    return out


@pytest.mark.parametrize("kind", ["server-speed", "constrained-speed"])
def test_chat_requests_name_the_served_model(kind, posted, tmp_path, monkeypatch):
    if not (ROOT / "build" / "ttiom-server").is_file():
        pytest.skip("build/ttiom-server is missing: cmake --build build --target ttiom ttiom-server")
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    argv = [kind, "--fake", "--runs", "1", "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 0
    assert posted and set(posted) == {by_id("deepseek").served_name}


# --- Model validation and rejected subcommands


def test_drift_subcommand_is_rejected(capsys):
    assert cli.main(["drift", "--help"]) == 2
    assert "drift" in capsys.readouterr().err


def test_an_unknown_served_model_is_a_run_error(tmp_path, monkeypatch, capsys):
    head = STUB_HEAD.replace(
        '{"type": "ready", "startup_ms": 0.0}', '{"type": "ready", "startup_ms": 0.0, "model": "llama"}'
    )
    assert head != STUB_HEAD
    stub = write_stub(tmp_path / "stub", SPEED, head)
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    argv = ["speed", "--fake", "--engine", str(stub), "--out", str(tmp_path / "out"), "--timeout", "30"]
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert "'llama'" in err and all(by_id(m).served_name in err for m in MODELS), err


def test_a_teacher_set_the_model_lacks_names_its_sets(engine_bin, tmp_path, monkeypatch, capsys):
    assert _main(tmp_path, monkeypatch, engine_bin, "quality", "--teacher-set", "long") == 1
    err = capsys.readouterr().err
    assert "--teacher-set long: deepseek-v4.1-flash has the Teacher sets set" in err, err


# --- no Model literal in ttiom-eval (docs/MODELS.md § 6.14)

EVAL = ROOT / "python" / "src" / "ttiom" / "eval"


def test_no_model_literal_in_eval_code_or_request_files():
    literals = [by_id(m).served_name for m in MODELS] + [m for m in MODELS for m in by_id(m).call_markers]
    files = [f for f in sorted(EVAL.rglob("*")) if f.suffix in (".py", ".json")]  # not the prompt texts (.txt)
    assert len(files) > 20
    found = [(f.relative_to(EVAL), x) for f in files for x in literals if x in f.read_text(encoding="utf-8")]
    assert found == []


def test_no_model_option(capsys):
    assert cli.main(["--help"]) == 0
    texts = [capsys.readouterr().out]
    for kind in cli.COMMANDS:
        assert cli.main([kind, "--help"]) == 0
        texts.append(capsys.readouterr().out)
    assert len(texts) == len(cli.COMMANDS) + 1 and all(re.search(r"--model(?![-\w])", t) is None for t in texts)
