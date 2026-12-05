# SPDX-License-Identifier: Apache-2.0
"""ttiom.quality.manifest.write: the rows first, the manifest renamed into place last, eos passed to the rows."""

import json

import pytest

from ttiom.quality import manifest
from ttiom.quality.rows import Row, read_rows

EOS = 3
ROW = Row(0, 2, -0.5, 2, -0.5, -4.0, tuple((i, -0.5 - i) for i in range(64)))


def test_rows_land_before_the_manifest_and_carry_eos(tmp_path, monkeypatch):
    seen = {}
    real = manifest.write_rows

    def spy(path, segments, eos=1):
        seen["manifest_while_rows"] = (tmp_path / "manifest.json").exists()
        seen["eos"] = eos
        real(path, segments, eos=eos)

    monkeypatch.setattr(manifest, "write_rows", spy)
    manifest.write(tmp_path, {"tool": "x"}, {"a": [ROW]}, eos=EOS)
    assert seen == {"manifest_while_rows": False, "eos": EOS}
    assert json.loads((tmp_path / "manifest.json").read_text()) == {"tool": "x"}
    assert not (tmp_path / "manifest.json.tmp").exists()
    assert read_rows(tmp_path / "teacher.tsv")["a"][0] == ROW


def test_a_failed_rows_write_leaves_no_manifest(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(manifest, "write_rows", fail)
    with pytest.raises(OSError):
        manifest.write(tmp_path / "out", {"tool": "x"}, {"a": [ROW]})
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_sha256(tmp_path):
    (tmp_path / "f").write_bytes(b"abc")
    assert manifest.sha256(tmp_path / "f") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
