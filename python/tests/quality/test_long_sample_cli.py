# SPDX-License-Identifier: Apache-2.0
"""ttiom-quality long-sample on a synthetic parquet with the download and the encoder stubbed: it writes long.ids.json
and long.txt, and fails unless the result equals the manifest's; --record writes it."""

import hashlib
import json

import pytest

import ttiom.qwen4
from ttiom.quality import cli, ids, sessions
from ttiom.qwen4 import testing
from ttiom.qwen4.tokenizer import PINS

from .test_sessions import TARGET, corpus, seed_with, write_parquet


@pytest.fixture
def setup(tmp_path, monkeypatch):
    testing.chat_tokenizer(tmp_path / "ckpt", monkeypatch)
    enc = ttiom.qwen4.encoder(tmp_path / "ckpt")
    monkeypatch.setattr(sessions, "qwen4_encoder", lambda: enc)
    parquet = write_parquet(tmp_path / "a.parquet", corpus())
    fetched = []

    def fetch_file(entry, cache):
        fetched.append((entry, cache))
        return parquet, 0

    monkeypatch.setattr(cli.sources, "fetch_file", fetch_file)
    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    manifest = tmp_path / "qwen4-long.json"
    recipe = json.loads(sessions.MANIFEST.read_text())["recipe"]
    recipe.update(seed=seed_with("o/prose", "o/tools"), target=TARGET)
    manifest.write_text(json.dumps({"recipe": recipe, "result": None}))
    monkeypatch.setattr(sessions, "MANIFEST", manifest)
    return manifest, fetched, tmp_path


def test_record_then_match_then_mismatch(setup, capsys):
    manifest, fetched, tmp_path = setup
    out = tmp_path / "long"
    assert cli.main(["long-sample", "--out", str(out)]) == 1  # result null: differs
    assert cli.main(["long-sample", "--out", str(out), "--record"]) == 0
    recipe = json.loads(manifest.read_text())["recipe"]
    entry, cache = fetched[-1]
    assert (entry.path, entry.size, entry.sha256, entry.url) == (
        recipe["path"],
        recipe["size"],
        recipe["sha256"],
        recipe["url"],
    )
    assert cache == tmp_path / "data" / "teacher-qwen4" / "sources"
    result = json.loads(manifest.read_text())["result"]
    assert result["repository"] == "o/tools"
    data = json.loads((out / "long.ids.json").read_text())
    assert data["tokenizer"] == PINS["tiktoken.model"]
    assert [s["name"] for s in data["segments"]] == ["long"] and data["seg_tokens"] == result["tokens"]
    long_ids = ids.read_ids(out / "long.ids.json")["long"]
    assert hashlib.sha256(sessions.ids_bytes(long_ids)).hexdigest() == result["sha256"]["ids_u32le"]
    assert hashlib.sha256((out / "long.txt").read_bytes()).hexdigest() == result["sha256"]["long.txt"]

    fresh = tmp_path / "fresh"
    assert cli.main(["long-sample", "--out", str(fresh)]) == 0
    assert (fresh / "long.ids.json").read_bytes() == (out / "long.ids.json").read_bytes()

    m = json.loads(manifest.read_text())
    m["result"]["shares"]["whole"]["categories"]["user"] += 0.5
    manifest.write_text(json.dumps(m))
    capsys.readouterr()
    assert cli.main(["long-sample", "--out", str(fresh)]) == 1
    assert "shares.whole.categories.user" in capsys.readouterr().err
