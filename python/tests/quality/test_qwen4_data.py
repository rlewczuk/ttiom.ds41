# SPDX-License-Identifier: Apache-2.0
"""The Qwen Teacher data: the committed long-sample manifest, and the built files under
$TTIOM_DATA_DIR/teacher-qwen4/ (each test skips while its directory is absent)."""

import hashlib
import json

import pytest

from ttiom import paths
from ttiom.models import by_id
from ttiom.quality import ids, sessions
from ttiom.quality.ids import TEXTS_DIR
from ttiom.quality.paired import pair
from ttiom.quality.rows import read_rows

TARGET = 262_144
IM_END, NL = 248046, 198


def manifest() -> dict:
    return json.loads(sessions.MANIFEST.read_text())


def test_the_committed_manifest():
    m = manifest()
    recipe, result = m["recipe"], m["result"]
    assert recipe["revision"] == "4fa4c2ae9afc6b397bc50391d43450c79993c138"
    assert (recipe["size"], recipe["sha256"]) == (
        193_890_071,
        "c8415d9b041ae1f712dadea4ad02b2be20eda1aa85a68a0c0ada7fa71cb510b9",
    )
    assert recipe["url"].endswith(f"/resolve/{recipe['revision']}/{recipe['path']}")
    assert (recipe["seed"], recipe["target"], recipe["effort"]) == ("ttiom-qwen4-long-1", TARGET, "xhigh")
    assert recipe["filters"] == sessions.FILTERS
    assert TARGET <= result["tokens"] < TARGET + 65_536
    assert len(result["trajectory_ids"]) >= 3
    whole = result["shares"]["whole"]["categories"]
    assert sessions.composition_ok(whole) and whole["reasoning"] > 0
    assert list(result["shares"]) == ["whole", "last_2048"]


def _dir(name: str):
    d = paths.data_dir() / "teacher-qwen4" / name
    if not d.is_dir():
        pytest.skip(f"{d} not built")
    return d


def _rows_dir(name: str):
    d = _dir(name)
    if not (d / "manifest.json").exists():
        pytest.skip(f"{d}: no Teacher rows")
    return d


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_the_long_sample_matches_the_manifest():
    d = _dir("long")
    result = manifest()["result"]
    long_ids = ids.read_ids(d / "long.ids.json")["long"]
    assert len(long_ids) == result["tokens"]
    assert long_ids[-2:] == [IM_END, NL]
    assert hashlib.sha256(sessions.ids_bytes(long_ids)).hexdigest() == result["sha256"]["ids_u32le"]
    assert _sha(d / "long.txt") == result["sha256"]["long.txt"]


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_the_generation_prompt_opens_each_assistant_message_of_the_long_sample():
    long_ids = ids.read_ids(_dir("long") / "long.ids.json")["long"]
    g = list(by_id("qwen4").generation_prompt)
    assert sum(long_ids[i : i + len(g)] == g for i in range(len(long_ids) - len(g) + 1)) == 280


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_the_trajectories_used_are_resolved_and_allowed():
    import pyarrow.parquet as pq

    recipe, result = manifest()["recipe"], manifest()["result"]
    path = paths.data_dir() / "teacher-qwen4" / "sources" / recipe["dataset"] / recipe["path"]
    if not path.exists():
        pytest.skip(f"{path} not fetched")
    rows = pq.read_table(path, columns=["repo", "license", "resolved", "trajectory_id"]).to_pylist()
    used = {r["trajectory_id"]: r for r in rows if r["trajectory_id"] in set(result["trajectory_ids"])}
    assert sorted(used) == sorted(result["trajectory_ids"])
    for r in used.values():
        assert r["repo"] == result["repository"]
        assert r["resolved"] == 1 and r["license"] in sessions.ALLOWED_LICENSES


def check_rows(d, ids_file, want_segments: dict[str, int]) -> None:
    """Rows per segment as `want_segments`, each row's position and target (field 1) from the ids, and the
    manifest's ids sha256 equal to the ids file's. Only the first two fields of a row are parsed."""
    segments = ids.read_ids(ids_file)
    seg = json.loads((d / "teacher.tsv.seg.json").read_text())["segments"]
    assert {s["name"]: s["n"] for s in seg} == want_segments
    assert json.loads((d / "manifest.json").read_text())["ids_sha256"] == _sha(ids_file)
    with open(d / "teacher.tsv") as f:
        lines = f.read().splitlines()
    assert len(lines) == sum(want_segments.values())
    for s in seg:
        seg_ids = segments[s["name"]]
        for pos, line in enumerate(lines[s["first_line"] : s["end_line"]]):
            p, target, _ = line.split("\t", 2)
            assert (int(p), int(target)) == (pos, seg_ids[pos + 1]), (s["name"], pos)


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_the_set_rows():
    check_rows(_rows_dir("set"), TEXTS_DIR / "qwen4.ids.json", {name: 999 for name in ids.SEGMENTS})


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_the_long_rows():
    d = _rows_dir("long")
    check_rows(d, d / "long.ids.json", {"long": manifest()["result"]["tokens"] - 1})


CEILING = TEXTS_DIR / "qwen4-ceiling.json"


@pytest.mark.needs("TTIOM_DATA_DIR")
@pytest.mark.parametrize("kind", ["set", "long"])
def test_the_ceiling_rows_match_their_manifest(kind):
    d = _rows_dir(f"ceiling/{kind}")
    want = json.loads(CEILING.read_text())[kind]
    m = json.loads((d / "manifest.json").read_text())
    assert (m["precision"], m["ids_sha256"], m["last"]) == (want["precision"], want["ids_sha256"], want["last"])
    assert want["precision"] == "bf16+fp32:hc,qsa,indexer,router"
    assert _sha(d / "teacher.tsv") == want["teacher_tsv_sha256"]


@pytest.mark.needs("TTIOM_DATA_DIR")
def test_pair_reproduces_quant_methods_set_ceil():
    """QUANT-METHODS' set-ceil row: the ceiling's own level and interval against the Teacher, to the printed digits."""
    teacher = read_rows(_rows_dir("set") / "teacher.tsv")
    p = pair(teacher, read_rows(_rows_dir("ceiling/set") / "teacher.tsv"), None)
    level = {k: [round(100 * (1 + p[k][x]), 2) for x in ("delta", "lo", "hi")] for k in ("top1", "top1_confident")}
    assert level == {"top1": [94.23, 93.24, 95.20], "top1_confident": [99.49, 99.10, 99.80]}
    assert [round(p["kl"][x], 4) for x in ("delta", "lo", "hi")] == [0.0381, 0.0244, 0.0545]
