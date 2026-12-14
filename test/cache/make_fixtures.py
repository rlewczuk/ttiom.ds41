# SPDX-License-Identifier: Apache-2.0
"""Write synthetic portable MXFP4 GGUF v3 fixtures for test/cache/."""

import argparse
from pathlib import Path

import gguf
import numpy as np

from ttiom.convert.gguf import ALIGNMENT, write_portable_header

MXFP4_BLOCK_ELEMS = 32
MXFP4_BLOCK_BYTES = 17
MIN_VALID_SCALE = 3
MAX_VALID_SCALE = 252


def write_fixture(
    out_dir: Path,
    layers: int,
    experts: int,
    hidden: int,
    intermediate: int,
    seed: int = 0,
) -> Path:
    if hidden <= 0 or hidden % 64 != 0:
        raise ValueError(f"hidden must be a positive multiple of 64, got {hidden}")
    if intermediate <= 0 or intermediate % 64 != 0:
        raise ValueError(f"intermediate must be a positive multiple of 64, got {intermediate}")
    if layers <= 0 or experts <= 0:
        raise ValueError(f"layers and experts must be positive, got {layers}x{experts}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "model.gguf"

    vt = gguf.GGUFValueType
    qt = gguf.GGMLQuantizationType.MXFP4
    kvs = [
        ("general.architecture", vt.STRING, "deepseek41"),
        ("deepseek41.block_count", vt.UINT32, layers),
        ("deepseek41.expert_count", vt.UINT32, experts),
        ("deepseek41.embedding_length", vt.UINT32, hidden),
        ("deepseek41.expert_feed_forward_length", vt.UINT32, intermediate),
    ]

    gate_nbytes = experts * intermediate * (hidden // MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES
    down_nbytes = experts * hidden * (intermediate // MXFP4_BLOCK_ELEMS) * MXFP4_BLOCK_BYTES
    tensors: list[tuple[str, gguf.GGMLQuantizationType, list[int], int]] = []
    for layer in range(layers):
        prefix = f"blk.{layer}."
        tensors.append((prefix + "ffn_gate_exps.weight", qt, [hidden, intermediate, experts], gate_nbytes))
        tensors.append((prefix + "ffn_up_exps.weight", qt, [hidden, intermediate, experts], gate_nbytes))
        tensors.append((prefix + "ffn_down_exps.weight", qt, [intermediate, hidden, experts], down_nbytes))

    offsets = write_portable_header(out_path, kvs, tensors, alignment=ALIGNMENT)

    rng = np.random.default_rng(seed)
    with open(out_path, "r+b") as f:
        for offset, (*_, nbytes) in zip(offsets, tensors, strict=True):
            n_blocks = nbytes // MXFP4_BLOCK_BYTES
            buf = np.empty((n_blocks, MXFP4_BLOCK_BYTES), dtype=np.uint8)
            buf[:, 0] = rng.integers(MIN_VALID_SCALE, MAX_VALID_SCALE + 1, size=n_blocks, dtype=np.uint8)
            buf[:, 1:] = rng.integers(0, 256, size=(n_blocks, MXFP4_BLOCK_BYTES - 1), dtype=np.uint8)
            f.seek(offset)
            f.write(buf.tobytes())

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a portable MXFP4 GGUF v3 fixture for test/cache/.")
    parser.add_argument("out_dir", type=Path, help="Output directory for model.gguf")
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--intermediate", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    write_fixture(args.out_dir, args.layers, args.experts, args.hidden, args.intermediate, args.seed)


if __name__ == "__main__":
    main()
