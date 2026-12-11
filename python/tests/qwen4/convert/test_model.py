# SPDX-License-Identifier: Apache-2.0
"""Qwen's real Model Directory in $TTIOM_QWEN4_MODEL_DIR against its checkpoint (QWEN-PACKS, QWEN-ENGRAM-FILE and
QWEN-EXPERT-PACKS acceptance: the real build). Each job inside the memory slice, under the ram lock (and the gpu lock
for the Teacher), one at a time, never beside a full-model job or the Quickcheck; the times are REAL-BUILD's
(2026-12-07, load 8-30 from other workers):

  set -a; . .cswd/machine.env; set +a
  S="systemd-run --user --scope --quiet --slice=ttiom-jobs.slice"; L="flock -w 600 $TTIOM_LOCK_DIR/ram.lock"
  G="flock -w 600 $TTIOM_LOCK_DIR/gpu.lock"
  # 1. the expert statistics (182.5 GB): 52.7 min (budget 60 min, the user's decision Q1 of 2026-12-07), 143.4 GB peak:
  #    tools/qwen4-teacher/tests/test_model_expert_stats.py
  # 2. the build: Pack, Engram File and coded-pack.gguf (M2 from the statistics): 34:49 at 16 jobs, tool RSS 6.3 GB,
  #    reads 337 GB, writes 43.6 GB; --restart when the plan (or the converter's commit) changed, rewriting every file
  $S -p MemoryMax=160G -- $L timeout 12000 uv run --project python ttiom-convert build --restart --jobs 16 \\
      --checkpoint-dir $TTIOM_QWEN4_CHECKPOINT_DIR --model-dir $TTIOM_QWEN4_MODEL_DIR \\
      --expert-stats-dir $TTIOM_DATA_DIR/expert-stats-qwen4
  # 3. coded-pack-bfp8.gguf: 6:17 at 8 jobs (checkpoint warm), RSS 2.9 GB, writes 34.2 GB
  $S -p MemoryMax=64G -- $L timeout 4200 uv run --project python ttiom-convert coded-pack-bfp8 --jobs 8 \\
      --checkpoint-dir $TTIOM_QWEN4_CHECKPOINT_DIR --model-dir $TTIOM_QWEN4_MODEL_DIR
  #    (step 2 copies data/usage-profile-qwen4/usage-profile.shipped; a directory built before it took the profile:)
  $S -p MemoryMax=16G -- $L uv run --project python ttiom-convert usage-profile --model-dir $TTIOM_QWEN4_MODEL_DIR \\
      --profile data/usage-profile-qwen4/usage-profile.shipped
  # 4. the full check: 1:07, 77.9 GB read, 1.4 GB RSS (also this module's test_the_full_check_passes)
  $S -p MemoryMax=16G -- $L timeout 1200 uv run --project python ttiom-convert verify --model-dir $TTIOM_QWEN4_MODEL_DIR
  # 5. these tests and test_expert_packs_model.py's fixture check (31 s),
  #    then ctest -R '^model_loader_qwen4dir$' (0.7 s)
  $S -p MemoryMax=16G -- uv run --project python pytest -m model -s python/tests/qwen4/convert/test_model.py \\
      python/tests/qwen4/convert/test_expert_packs_model.py -k "not teacher"
  # 6. then rm $TTIOM_DATA_DIR/expert-stats-qwen4/layer-*.safetensors (manifest.json stays)
  # 7./8. per pack (coded-pack.gguf → mx, coded-pack-bfp8.gguf → b8; plans in $TTIOM_DATA_DIR/expert-packs-qwen4/rows/):
  #    decode 5:21 / 5:03 (0.6 GB RSS, 69.5 GB written on /v/data2), set batch 3:41 / 3:10,
  #    long 9:09 / 8:52 (≤ 147 GB RSS)
  O=$TTIOM_TMP_DIR/real-build-decoded/mx R=$TTIOM_DATA_DIR/expert-packs-qwen4/rows
  $S -p MemoryMax=32G -- $L timeout 1800 uv run --project python python \\
      python/tests/qwen4/convert/decoded_checkpoint.py $TTIOM_QWEN4_MODEL_DIR/coded-pack.gguf \\
      $TTIOM_QWEN4_CHECKPOINT_DIR $O --jobs 8
  $S -p MemoryMax=150G -- $L $G timeout 3600 scripts/qwen4-teacher batch $R/mx-set.plan.json --checkpoint $O
  $S -p MemoryMax=150G -- $L $G timeout 3600 scripts/qwen4-teacher batch $R/mx-long.plan.json --checkpoint $O
  cp $O/decoded.json $R/mx-set-fp32/; cp $O/decoded.json $R/mx-set-ceil/; cp $O/decoded.json $R/mx-long-ceil/; rm -rf $O
  $S -p MemoryMax=16G -- uv run --project python pytest -m model -s \\
      python/tests/qwen4/convert/test_expert_packs_model.py -k teacher

Each test skips while the directory has no manifest.json; the full check reads the five files (77.9 GB)."""

import json
from pathlib import Path

import pytest

from ttiom import paths
from ttiom.convert import qwen4_tokenizer, verify
from ttiom.convert.plan import ENGRAM_FILE, PACK_FILE, PROFILE_FILE
from ttiom.ref.profile import build as profile_build
from ttiom.ref.profile import models

from ...convert import checks

pytestmark = [pytest.mark.model, pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR", "TTIOM_QWEN4_MODEL_DIR")]

PACK_BYTES = 4_694_114_304  # docs/formats.md § Device Pack § Qwen4-35B-A3B, QUANT-FORMATS' mix
ENGRAM_BYTES = 21_845_901_312  # QWEN-ENGRAM-FILE spec § Version 2, q8_0: D + ⌈160,003,584 / 30⌉ · 4096 + 3 · 4096
CODED_FILE, CODED_BFP8_FILE = "coded-pack.gguf", "coded-pack-bfp8.gguf"
CODED_BYTES = 17_129_537_536  # D + 30,720 matrices · 512 pages · 1088 B (mxfp4: 2 tiles a page)
CODED_BFP8_BYTES = 34_242_297_856  # D + 30,720 matrices · 1024 pages · 1088 B (bfp8_b: 1 tile a page)


@pytest.fixture(scope="module")
def model_dir() -> Path:
    d = paths.require("TTIOM_QWEN4_MODEL_DIR")
    if not (d / "manifest.json").exists():
        pytest.skip(f"no {d / 'manifest.json'}; build it with this module's command")
    return d


def test_the_full_check_passes(model_dir):
    verify.full_check(model_dir)


def test_the_manifest_lists_the_five_files_at_their_versions_and_the_sizes_formats_md_states(model_dir):
    manifest = json.loads((model_dir / "manifest.json").read_text())
    assert manifest["model"] == "Qwen4-35B-A3B"
    assert manifest["version"] == [1, 3]
    assert [(f["name"], f["version"]) for f in manifest["files"]] == [
        (PACK_FILE, [3, 0]),
        (ENGRAM_FILE, [2, 0]),
        (CODED_FILE, [2, 0]),
        (CODED_BFP8_FILE, [2, 0]),
        (PROFILE_FILE, [1, 0]),
    ]
    assert (model_dir / PACK_FILE).stat().st_size == PACK_BYTES
    assert (model_dir / ENGRAM_FILE).stat().st_size == ENGRAM_BYTES
    assert (model_dir / CODED_FILE).stat().st_size == CODED_BYTES
    assert (model_dir / CODED_BFP8_FILE).stat().st_size == CODED_BFP8_BYTES
    assert (model_dir / PROFILE_FILE).read_bytes() == (
        profile_build.default_out(models.QWEN4) / PROFILE_FILE
    ).read_bytes()  # the committed one


def test_the_tokenizer_keys_are_the_checkpoints(model_dir):
    with checks.gguf_reader(model_dir / PACK_FILE) as r:
        want = qwen4_tokenizer.metadata(paths.require("TTIOM_QWEN4_CHECKPOINT_DIR"))
        got_keys = sorted(k for k in r.fields if k.startswith("tokenizer.ggml."))
        assert got_keys == sorted(k for k, *_ in want)
        for key, _, value, *_ in want:
            f = r.fields[key]
            items = value if isinstance(value, list) else [value]
            got = [bytes(f.parts[i]).decode() if isinstance(items[0], str) else f.parts[i][0].item() for i in f.data]
            assert got == items, key
        del f
