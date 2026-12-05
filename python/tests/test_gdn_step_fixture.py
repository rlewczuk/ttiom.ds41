# SPDX-License-Identifier: Apache-2.0
"""The gdn_step fixture oracle (test/ops/gdn_step_fixture.py): determinism, size, and the case's required features."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

FIXTURE = Path(__file__).resolve().parents[2] / "test" / "ops" / "gdn_step_fixture.py"
INPUTS = ("qkv", "g", "beta", "conv_w", "history0", "state0")
EXPECTED = ("out", "history", "state")


def load_fixture():
    spec = importlib.util.spec_from_file_location("gdn_step_fixture", FIXTURE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digests(d: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in d.iterdir()}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Two runs into the same directory: the first's digests, then the second's files (one run's bytes held)."""
    fx = load_fixture()
    d = tmp_path_factory.mktemp("gdn")
    fx.write(d)
    first = digests(d)
    shutil.rmtree(d)
    fx.write(d)
    return first, d


@pytest.fixture(scope="module")
def out(runs):
    return runs[1]


def cases(out: Path) -> list[dict]:
    return json.loads((out / "cases.json").read_text())


def read(out: Path, c: dict, name: str) -> np.ndarray:
    return np.fromfile(out / f"{c['name']}.{name}", "<f4" if name in INPUTS else "<f8")


def test_deterministic(runs):
    first, d = runs
    assert first == digests(d)


def test_files_and_size(out):
    names = [c["name"] for c in cases(out)]
    want = {"cases.json"} | {f"{n}.{x}" for n in names for x in INPUTS + EXPECTED}
    assert {p.name for p in out.iterdir()} == want
    assert sum(p.stat().st_size for p in out.iterdir()) <= 8 << 20


def test_parts(out):
    (c,) = cases(out)
    assert (c["key_heads"], c["value_heads"], c["sets"]) == (16, 32, 3)
    parts = c["parts"]
    assert sorted(p["rows"] for p in parts) == [1, 5, 16]
    assert any(p["commit"] < p["rows"] for p in parts)
    assert sorted(p["set"] for p in parts) == [0, 1, 2]
    assert [p["set"] for p in parts] != [0, 1, 2]  # sets not in row order
    rows = [r for p in parts for r in range(p["first_row"], p["first_row"] + p["rows"])]
    assert len(rows) == len(set(rows)) and max(rows) < 32 and len(rows) < 32
    assert {0, 1} <= set(c["state_heads"]) and 31 in c["state_heads"]


def test_inputs_bf16_exact_with_history(out):
    for c in cases(out):
        for name in INPUTS:
            assert not np.any(read(out, c, name).view(np.uint32) & 0xFFFF), name
        history0 = read(out, c, "history0").reshape(c["sets"], -1)
        assert np.all(np.any(history0 != 0, axis=1))
        g = read(out, c, "g").reshape(32, c["value_heads"])
        assert np.all(g[:, 0] == 0) and np.all((g[:, 1] < 0) & (g[:, 1] >= -1e-3)) and np.all(g[:, 2] < -1e-3)
        beta = read(out, c, "beta")
        assert np.all((beta > 0) & (beta < 1))


def test_expected(out):
    for c in cases(out):
        o = read(out, c, "out").reshape(32, -1)
        in_part = np.zeros(32, bool)
        for p in c["parts"]:
            in_part[p["first_row"] : p["first_row"] + p["rows"]] = True
        assert np.all(o[~in_part] == 0) and not np.any(np.signbit(o[~in_part]))
        assert np.all(np.any(o[in_part] != 0, axis=1))
        # a part with commit < rows: its set's history holds the inputs of rows commit-3 .. commit-1
        p = next(p for p in c["parts"] if 3 <= p["commit"] < p["rows"])
        qkv = read(out, c, "qkv").reshape(32, -1)
        history = read(out, c, "history").reshape(3 * c["sets"], -1)
        r = p["first_row"] + p["commit"]
        np.testing.assert_array_equal(history[3 * p["set"] : 3 * p["set"] + 3], qkv[r - 3 : r])
