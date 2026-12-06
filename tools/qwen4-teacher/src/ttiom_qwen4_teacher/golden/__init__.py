# SPDX-License-Identifier: Apache-2.0
"""Qwen golden data: the fp32 Teacher's points per layer, captured through hooks on HF's modules, written as
write-once sets in refdata-qwen4/ (docs/REFDATA.md § Qwen golden data). `sites` holds the points and their hooks,
`plans` the sets, `capture` the calls, the recorder and the manifest, `state` the cache rebuilt from a set
(`restore`)."""

import subprocess
from pathlib import Path

from ttiom_qwen4_teacher import REPO
from ttiom_qwen4_teacher.golden.state import restore  # noqa: F401

# the capture's sources: the tool, and python/src/ttiom (ttiom.refdata writes the sets, ttiom.quality reads the ids)
SOURCES = ("tools/qwen4-teacher", "python/src/ttiom")


def tree_dirty(repo: Path = REPO) -> list[str]:
    """The uncommitted changes (untracked files included) under SOURCES, as `git status --porcelain` lines."""
    out = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", *SOURCES], capture_output=True, text=True, check=True
    ).stdout
    return out.splitlines()
