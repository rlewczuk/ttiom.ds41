# SPDX-License-Identifier: Apache-2.0
"""A rows run's manifest.json beside its teacher.tsv: the sha256 of its inputs and the write order that puts the
manifest last, shared by `ttiom-quality teacher` and the Qwen Teacher tool (tools/qwen4-teacher). Imports only the
standard library and ttiom.quality.rows, so the tool's venv can import it."""

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from ttiom.quality.rows import Row, write_rows


def sha256(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(out: Path | str, manifest: dict, rows: Mapping[str, Sequence[Row]], eos: int = 1) -> None:
    """teacher.tsv, its .seg.json and manifest.json in `out`, each written as .tmp and renamed, the manifest last: a
    run whose manifest.json exists is complete."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=1) + "\n")
    write_rows(out / "teacher.tsv", rows, eos=eos)
    os.replace(tmp, out / "manifest.json")
