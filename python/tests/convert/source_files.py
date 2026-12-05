# SPDX-License-Identifier: Apache-2.0
"""Helpers of the sources tests (convert/test_sources.py, deepseek/convert/test_sources.py): linked copies of a
source directory, single files replaced, a tensor's stored bytes, the open file descriptors."""

import os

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


def fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))
