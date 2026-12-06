# SPDX-License-Identifier: Apache-2.0
"""Qwen's real Model Directory in $TTIOM_QWEN4_MODEL_DIR against its checkpoint (QWEN-PACKS acceptance: the real
build). Build it (49 s at 8 jobs on 2026-12-06, peak RSS 3.1 GB, writes 4.7 GB; under the ram lock, never beside a
full-model job), then run the tests:

  set -a; . .cswd/machine.env; set +a
  flock -w 600 $TTIOM_LOCK_DIR/ram.lock timeout 1800 uv run --project python ttiom-convert build --jobs 8 \\
      --checkpoint-dir $TTIOM_QWEN4_CHECKPOINT_DIR --model-dir $TTIOM_QWEN4_MODEL_DIR
  uv run --project python pytest -m model -s python/tests/qwen4/convert/test_model.py

Each test skips while the directory has no manifest.json; the full check reads the whole Pack (≈ 4.7 GB)."""

import json
from pathlib import Path

import gguf
import pytest

from ttiom import paths
from ttiom.convert import qwen4_tokenizer, verify
from ttiom.convert.plan import PACK_FILE

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR", "TTIOM_QWEN4_MODEL_DIR")]

PACK_BYTES = 4_694_114_304  # docs/formats.md § Device Pack § Qwen4-35B-A3B, QUANT-FORMATS' mix


@pytest.fixture(scope="module")
def model_dir() -> Path:
    d = paths.require("TTIOM_QWEN4_MODEL_DIR")
    if not (d / "manifest.json").exists():
        pytest.skip(f"no {d / 'manifest.json'}; build it with this module's command")
    return d


def test_the_full_check_passes(model_dir):
    verify.full_check(model_dir)


def test_the_pack_is_version_3_of_the_size_formats_md_states(model_dir):
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert manifest["model"] == "Qwen4-35B-A3B"
    assert [(f["name"], f["version"]) for f in manifest["files"]] == [(PACK_FILE, [3, 0])]
    assert (model_dir / PACK_FILE).stat().st_size == PACK_BYTES


def test_the_tokenizer_keys_are_the_checkpoints(model_dir):
    r = gguf.GGUFReader(model_dir / PACK_FILE)
    want = qwen4_tokenizer.metadata(paths.require("TTIOM_QWEN4_CHECKPOINT_DIR"))
    got_keys = sorted(k for k in r.fields if k.startswith("tokenizer.ggml."))
    assert got_keys == sorted(k for k, *_ in want)
    for key, _, value, *_ in want:
        f = r.fields[key]
        items = value if isinstance(value, list) else [value]
        got = [bytes(f.parts[i]).decode() if isinstance(items[0], str) else f.parts[i][0].item() for i in f.data]
        assert got == items, key
