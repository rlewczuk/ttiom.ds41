# SPDX-License-Identifier: Apache-2.0
"""DeepSeek's refdata/: its root, README and provenance (docs/REFDATA.md).

The store itself (write-once sets, SHA256SUMS, verify) is ttiom.refdata, re-exported here; it has no default
root, so callers pass root=root_dir() and source="golden".
"""

import datetime
import importlib.metadata
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
from ttiom import paths
from ttiom.refdata import (
    MANIFEST,
    RAW_DTYPES,
    SUMS,
    IntegrityError,
    SetWriter,
    adopt,
    interrupted_adopt,
    list_file,
    read_file,
    sha256,
    verify,
    write_file,
    write_set,
)

from ttiom_golden import REPO

__all__ = [
    "MANIFEST",
    "RAW_DTYPES",
    "README",
    "REPO",
    "SM120",
    "SUMS",
    "IntegrityError",
    "SetWriter",
    "adopt",
    "commit",
    "golden_tree_dirty",
    "interrupted_adopt",
    "list_file",
    "provenance",
    "read_file",
    "require_sm120",
    "root_dir",
    "sha256",
    "verify",
    "write_file",
    "write_readme",
    "write_set",
]

README = "README.md"
SM120 = (12, 0)


def root_dir() -> Path:
    return paths.data_dir() / "refdata"


def write_readme(text: str, *, root: Path | None = None):
    """refdata/README.md (docs/REFDATA.md as of the capture), with its SHA256SUMS line replaced."""
    root = root or root_dir()
    root.mkdir(parents=True, exist_ok=True)
    (root / README).write_text(text)
    list_file(README, root=root)


def _run(*cmd: str, cwd: Path | None = None) -> str:
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path = REPO) -> str:
    """git HEAD of repo, with -dirty when the working tree has changes."""
    head = _run("git", "-C", str(repo), "rev-parse", "HEAD")
    dirty = _run("git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no")
    return head + ("-dirty" if dirty else "")


def golden_tree_dirty(repo: Path = REPO) -> bool:
    """The capture's sources have uncommitted changes (untracked files included): tools/golden/, and
    python/src/ttiom/, whose ttiom.ref decides the sites, the shapes and the weights a capture reads."""
    return bool(_run("git", "-C", str(repo), "status", "--porcelain", "--", "tools/golden", "python/src/ttiom"))


def provenance(deviations: list[str] | None = None) -> dict:
    """Epic § Golden data's provenance fields. Needs CUDA."""
    from ttiom_golden import upstream

    def _libcuda() -> str:
        """The realpath of the libcuda.so.1 this process mapped (CUDA must be initialised)."""
        for line in Path("/proc/self/maps").read_text().splitlines():
            if "libcuda.so" in line:
                return os.path.realpath(line.split(maxsplit=5)[-1])
        raise RuntimeError("libcuda is not mapped; initialise CUDA first")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    torch.zeros(1, device="cuda")
    nvcc = _run(os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc"), "--version")
    module = Path("/proc/driver/nvidia/version").read_text().splitlines()[0]
    return {
        "upstream_sha256": upstream.check(),
        "tilelang": importlib.metadata.version("tilelang"),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "nvcc": re.search(r"release [^\n]*", nvcc).group(0),
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "nvidia_kernel_module": re.search(r"Kernel Module.*?(\d+\.\d+\.\d+)", module).group(1),
        "nvidia_kernel_module_line": module,
        "libcuda": (libcuda := _libcuda()),
        "libcuda_version": libcuda.rpartition(".so.")[2],
        "uv_lock_sha256": sha256(REPO / "tools" / "golden" / "uv.lock"),
        "ttiom_commit": commit(),
        "tools_golden_tree": _run("git", "-C", str(REPO), "rev-parse", "HEAD:tools/golden"),
        "command": " ".join(["ttiom-golden", *sys.argv[1:]]),
        "utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "deviations": deviations or [],
    }


def require_sm120():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    cap = torch.cuda.get_device_capability(0)
    if cap != SM120:
        raise RuntimeError(f"needs an sm_120 GPU (RTX 5090), found {torch.cuda.get_device_name(0)} {cap}")
