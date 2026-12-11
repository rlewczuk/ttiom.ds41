# SPDX-License-Identifier: Apache-2.0
"""The speed prompts' ids files (ttiom-quality speed-ids; ttiom-eval reads them from the Model's speed_prompts dir):
a text's ids by the Model's tokenizer, cut to 8,192 or 32,768 with the Model's lead id, and the check that they share
no 32-id window with the Model's Teacher sets or its Calibration Set."""

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ttiom.models import ModelData
from ttiom.quality import ids
from ttiom.ref.calibration.overlap import Grams

GRAM = 32  # the Epic's rule: no shared 32-id window
TOKENS = 8192
NAMES = {TOKENS: "speed-prompt", 32768: "speed-prompt-32k"}  # prompt tokens -> the pair's file stem
# Each Model's Calibration Set dir under $TTIOM_DATA_DIR (PROFILE's, CALIB's).
CALIBRATION = {"deepseek": "calibration", "qwen4": "calibration-qwen4"}


def pairs(directory: Path) -> dict[int, tuple[Path, Path]]:
    """prompt tokens -> (text, ids file) in a speed_prompts dir."""
    return {n: (directory / f"{stem}.txt", directory / f"{stem}.ids.json") for n, stem in NAMES.items()}


def overlaps(text_ids: Sequence[int], sets: Mapping[str, np.ndarray]) -> list[tuple[str, int, int]]:
    """(set name, position in the set, position in text_ids) of the first shared GRAM-id window per set."""
    text = np.asarray(text_ids, np.uint32)
    grams = Grams([text], gram=GRAM)
    at = {}  # window -> its first position in text
    for i in range(len(text) - GRAM + 1):
        at.setdefault(text[i : i + GRAM].tobytes(), i)
    found = []
    for name, s in sets.items():
        s = np.asarray(s, np.uint32)
        if hits := grams.positions(s):
            found.append((name, hits[0], at[s[hits[0] : hits[0] + GRAM].tobytes()]))
    return found


def calibration(cal_dir: Path) -> tuple[np.ndarray, str]:
    """A Calibration Set's ids (<cal_dir>/ids.u32) and calibration.json's ids_sha256, checked against the file: a
    mismatch is a ValueError."""
    raw = (Path(cal_dir) / "ids.u32").read_bytes()
    want = json.loads((Path(cal_dir) / "calibration.json").read_text())["ids_sha256"]
    if (got := hashlib.sha256(raw).hexdigest()) != want:
        raise ValueError(f"{cal_dir}/ids.u32: sha256 {got}, calibration.json says {want}")
    return np.frombuffer(raw, "<u4"), want


def teacher_sets(model: ModelData, data_dir: Path) -> dict[str, np.ndarray]:
    """The Model's Teacher sets by segment: its ids file, and each *.ids.json in its Teacher rows dirs present."""
    files = [model.ids]
    for rows in model.teacher_rows.values():
        files += sorted((Path(data_dir) / rows).glob("*.ids.json"))
    return {f"{f.name}:{name}": np.asarray(s, np.uint32) for f in files for name, s in ids.read_ids(f).items()}


def make_ids(
    encode: Callable[[str], list[int]],
    tokenizer_sha: str,
    text: Path,
    sets: Mapping[str, np.ndarray],
    calibration_sha: str,
    bos: int | None,
    tokens: int,
) -> dict:
    """The ids file's content: `bos` (None: no lead id), then the text's ids by `encode`, `tokens` in all. Too few
    text ids, or a GRAM-id window shared with one of `sets`, is a ValueError naming the set and position."""
    raw_text = Path(text).read_bytes()
    lead = [] if bos is None else [bos]
    need = tokens - len(lead)
    text_ids = encode(raw_text.decode())
    if len(text_ids) < need:
        raise ValueError(f"{text}: only {len(text_ids)} ids (< {need})")
    text_ids = text_ids[:need]
    if found := overlaps(text_ids, sets):
        raise ValueError(
            "the prompt shares a 32-id window with "
            + "; ".join(f"{name} at {pos} (prompt text id {at})" for name, pos, at in found)
        )
    return {
        "version": "v1",
        "tokens": tokens,
        "tokenizer": tokenizer_sha,
        "text_sha256": hashlib.sha256(raw_text).hexdigest(),
        "calibration_ids_sha256": calibration_sha,
        "ids": [*lead, *text_ids],
    }


def model_ids(
    model: ModelData, encode: Callable[[str], list[int]], tokenizer_sha: str, data_dir: Path, text: Path, tokens: int
) -> dict:
    """make_ids for `model`: its lead id, checked against its Teacher sets and its Calibration Set."""
    cal, cal_sha = calibration(Path(data_dir) / CALIBRATION[model.id])
    sets = {**teacher_sets(model, data_dir), "calibration": cal}
    return make_ids(encode, tokenizer_sha, text, sets, cal_sha, model.bos, tokens)
