# SPDX-License-Identifier: Apache-2.0
"""A Qwen Device Pack's tensors back in the checkpoint's names and HF layout: each payload decoded (bf16, fp32 or
bfp8_b), un-tiled, un-oriented, and its stored transform inverted (QWEN-PACKS spec § Stored transforms). The Teacher
check runs the Teacher on these values; QWEN-STACK and QWEN-EXPERT-PACKS may reuse it."""

from pathlib import Path

import gguf
import numpy as np

from ttiom.convert import tiles
from ttiom.convert.plan import PACK_ARCH, PACK_FILE, Format, Orientation
from ttiom.qwen4.convert import stored as tf
from ttiom.qwen4.convert.rules import transform_of


def _field(reader: gguf.GGUFReader, key: str):
    f = reader.fields[key]
    if f.types[0] == gguf.GGUFValueType.ARRAY:
        if f.types[-1] == gguf.GGUFValueType.STRING:
            return [bytes(f.parts[i]).decode() for i in f.data]
        return [f.parts[i][0].item() for i in f.data]
    if f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(f.parts[f.data[0]]).decode()
    return f.parts[f.data[0]][0].item()


def _values(payload: np.ndarray, fmt: Format, padded: tuple[int, int, int]) -> np.ndarray:
    """A tiled payload → fp32 [B, R', C'] (padding kept)."""
    if fmt == Format.bfp8_b:
        t = tiles.from_bfp8(payload.reshape(-1, tiles.BFP8_TILE_BYTES))
    else:
        bits = payload.view("<u2" if fmt == Format.bf16 else "<u4").reshape(-1, 1024)
        t = tiles.from_faces(bits)
        t = (t.astype(np.uint32) << 16).view(np.float32) if fmt == Format.bf16 else t.view(np.float32)
    return tiles.from_tiles(t, padded)


def unpack(model_dir: Path | str, config: dict) -> dict[str, np.ndarray]:
    """{checkpoint name: fp32 values in the checkpoint's shape} of every Device Pack source; `config`: the checkpoint's
    config.json text_config (the transforms' head widths)."""
    reader = gguf.GGUFReader(Path(model_dir) / PACK_FILE)
    a = PACK_ARCH
    formats, orientations = _field(reader, f"{a}.tensor.format"), _field(reader, f"{a}.tensor.orientation")
    tile_keys, shapes = _field(reader, f"{a}.tensor.tile"), _field(reader, f"{a}.tensor.shape")
    padded_shapes, sources = _field(reader, f"{a}.tensor.padded_shape"), _field(reader, f"{a}.tensor.source")
    out = {}
    for i, t in enumerate(reader.tensors):
        fmt, orientation = Format(formats[i]), Orientation(orientations[i])
        b, rows, cols = shape = tuple(shapes[3 * i : 3 * i + 3])
        payload = np.asarray(t.data).reshape(-1)
        if tuple(tile_keys[4 * i : 4 * i + 4]) == (0, 0, 0, 0):
            bits = payload.view("<u2" if fmt == Format.bf16 else "<u4").reshape(shape)
            m = (bits.astype(np.uint32) << 16).view(np.float32) if fmt == Format.bf16 else bits.view(np.float32)
        else:
            m = _values(payload, fmt, tuple(padded_shapes[3 * i : 3 * i + 3]))[:, :rows, :cols]
        if orientation == Orientation.kn:
            m = m.transpose(0, 2, 1)
        hf = np.ascontiguousarray(m).reshape(-1, m.shape[2])  # [B·N, K]
        if b == 1 and rows == 1 and orientation == Orientation.nk:
            hf = hf.reshape(-1)  # a 1-D tensor
        names = sources[i].split(",")
        transform = transform_of(names[0])
        values = (hf,) if transform is None else tf.TRANSFORMS[transform].inverse(config, hf)
        out.update(zip(names, values, strict=True))
    return out


def main(argv: list[str] | None = None) -> None:
    """python -m ttiom.qwen4.convert.unpack MODEL_DIR CHECKPOINT_DIR OUT.npz: unpack's tensors as bf16 bits (uint16;
    every stored value is exact in bf16), uncompressed, for the Teacher check (its environment reads them with numpy
    alone)."""
    import argparse
    import json

    p = argparse.ArgumentParser(prog="python -m ttiom.qwen4.convert.unpack", description=main.__doc__)
    p.add_argument("model_dir", type=Path)
    p.add_argument("checkpoint_dir", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args(argv)
    config = json.loads((a.checkpoint_dir / "config.json").read_text())
    values = unpack(a.model_dir, config.get("text_config", config))
    bits = {}
    for name, v in values.items():
        u = np.ascontiguousarray(v, np.float32).view(np.uint32)
        if np.any(u & 0xFFFF):
            raise ValueError(f"{name}: not exact in bf16")
        bits[name] = (u >> 16).astype(np.uint16)
    np.savez(a.out, **bits)


if __name__ == "__main__":
    main()
