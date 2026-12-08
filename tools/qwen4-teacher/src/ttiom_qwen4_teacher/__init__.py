# SPDX-License-Identifier: Apache-2.0
"""ttiom-qwen4-teacher: the Qwen Teacher, Qwen4-35B-A3B's bf16 checkpoint teacher-forced in HF transformers on the
RTX 5090 and host RAM, writing ttiom.quality rows (docs/REFDATA.md § Qwen Teacher).

The repository's python/src goes on sys.path, for ttiom.quality (rows, ids, manifest) and ttiom.ref (dump.commit),
which need only torch, numpy, safetensors, tokenizers and sympy (torch's). The project never depends on the ttiom
package.

The shared venv (<main checkout>/.cswd/venv/qwen4-teacher) is synced only from the main checkout, so its editable
install points there. scripts/qwen4-teacher run from a Worktree reads it unsynced with the Worktree's src first on
PYTHONPATH, or uses the Worktree's own venv when the shared one lacks its locked packages. It exports
TTIOM_QWEN4_TEACHER_TREE, and the import fails when this code comes from another tree (e.g. PYTHONPATH was lost).

fla (flash-linear-attention) is hidden before transformers is imported: its Blackwell GDN kernels are unsafe with
torch 2.11's triton, and the Teacher runs transformers' torch GDN path (fp32 state).
"""

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]  # <repo>/tools/qwen4-teacher/src/ttiom_qwen4_teacher/__init__.py

_TREE = os.environ.get("TTIOM_QWEN4_TEACHER_TREE")
if _TREE and Path(_TREE).resolve() != REPO:
    raise ImportError(
        f"ttiom_qwen4_teacher is imported from {REPO}, but TTIOM_QWEN4_TEACHER_TREE={_TREE}: another tree's run "
        f"re-pointed the shared venv; rerun scripts/qwen4-teacher from {_TREE}"
    )

if str(REPO / "python" / "src") not in sys.path:
    sys.path.append(str(REPO / "python" / "src"))

if "transformers.models.qwen4_moe.modeling_qwen4_moe" not in sys.modules:
    sys.modules["fla"] = None  # must precede the modeling import: the GDN kernels resolve at decoration time

from ttiom_qwen4_teacher.precision import PARTS, Precision  # noqa: E402
from ttiom_qwen4_teacher.teacher import Teacher  # noqa: E402

__all__ = ["PARTS", "REPO", "Precision", "Teacher"]
