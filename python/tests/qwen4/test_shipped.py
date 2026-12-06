# SPDX-License-Identifier: Apache-2.0
"""The shipped Qwen4Tokenizer (transformers, in the Qwen Teacher's venv) gives the ids of ttiom's: the Teacher set's
first 1,000 ids per text (data/teacher/qwen4.ids.json) and the long sample's ids from its messages.

    set -a; . .cswd/machine.env; set +a; uv run --project python pytest -m model python/tests/qwen4/test_shipped.py

Opt-in (`model`): the full checkpoint's tokenizer in transformers and the long sample's build, ~10 s, no lock;
writes only transformers' copy of the remote code (tmp_path, a few KiB). The default tests cover the same ids
against tiktoken (test_qwen4_ids.py, test_tokenizer.py)."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from ttiom import paths
from ttiom.quality import ids, sessions
from ttiom.quality.ids import SEGMENTS, TEXTS_DIR
from ttiom.ref.calibration.sources import FileEntry, fetch_file

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR", "TTIOM_DATA_DIR")]

REPO = Path(__file__).resolve().parents[3]
HELPER = Path(__file__).with_name("shipped_ids.py")


def test_the_shipped_tokenizer_gives_our_ids(tmp_path):
    python = (REPO / ".cswd").resolve() / "venv" / "qwen4-teacher" / "bin" / "python"
    if not python.exists():
        pytest.skip(f"{python} missing: scripts/qwen4-teacher env creates it")
    recipe = json.loads(sessions.MANIFEST.read_text())["recipe"]
    entry = FileEntry(recipe["dataset"], recipe["path"], recipe["size"], recipe["sha256"], recipe["url"])
    parquet, _ = fetch_file(entry, paths.data_dir() / "teacher-qwen4" / "sources")
    sample = sessions.long_sample(parquet, recipe["seed"], recipe["target"], recipe["effort"], recipe["filters"])
    messages, tools = sessions.encoder_inputs(sample.messages)
    request = {
        "checkpoint": os.environ["TTIOM_QWEN4_CHECKPOINT_DIR"],
        "texts": {name: (TEXTS_DIR / f"{name}.txt").read_text(encoding="utf-8") for name in SEGMENTS},
        "seg_tokens": ids.SEG_TOKENS,
        "chat": {"messages": messages, "tools": tools, "reasoning_effort": recipe["effort"]},
    }
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "HF_MODULES_CACHE": str(tmp_path)}
    done = subprocess.run(
        [str(python), "-B", str(HELPER)],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    got = json.loads(done.stdout)
    assert got["texts"] == ids.read_ids(TEXTS_DIR / "qwen4.ids.json")
    assert got["chat"] == sample.ids
