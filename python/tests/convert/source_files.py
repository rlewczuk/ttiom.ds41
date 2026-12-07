# SPDX-License-Identifier: Apache-2.0
"""Helpers of the sources tests (convert/test_sources.py, deepseek/convert/test_sources.py): linked copies of a
source directory, single files replaced, a tensor's stored bytes, the file descriptors open on a directory's files."""

import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def linked_copy(src, dst):
    """dst with a symlink to every entry of src, so a test can replace single files."""
    dst.mkdir(exist_ok=True)
    for entry in src.iterdir():
        (dst / entry.name).symlink_to(entry)
    return dst


def replace(path, data: bytes | str):
    path.unlink()
    path.write_bytes(data) if isinstance(data, bytes) else path.write_text(data)


def stored_bytes(root, shard, name) -> np.ndarray:
    with safe_open(root / shard, "pt") as f:
        return f.get_tensor(name).view(torch.uint8).numpy()


def fds_on(root) -> list[str]:
    """The sorted targets of this process's fds that lie under root (resolved). Unlike a count of all fds, no
    unrelated open or close (garbage collection of other tests' objects, threads) can change it."""
    root = Path(root).resolve()
    targets = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except FileNotFoundError:  # closed since listdir
            continue
        if Path(target).is_relative_to(root):
            targets.append(target)
    return sorted(targets)
