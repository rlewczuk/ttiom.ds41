# SPDX-License-Identifier: Apache-2.0
"""A Qwen checkpoint whose Routed Experts are a Coded Pack's decoded values, for the unchanged Qwen Teacher
(`scripts/qwen4-teacher rows --checkpoint OUT`): REAL-BUILD's Teacher checks of coded-pack.gguf and
coded-pack-bfp8.gguf.

  cd python && uv run python tests/qwen4/convert/decoded_checkpoint.py PACK CHECKPOINT OUT [--jobs N]

Every shard holding a pack layer's `experts.gate_up_proj` or `experts.down_proj` is written to OUT as the source shard
with only those tensors' byte ranges replaced: gate_up_proj[e] = w1's values then w3's, down_proj[e] = w2's, decoded
by the tests' decoders (coded_decode.to_values for mxfp4, bfp8_to_values for bfp8_b; the form from
`ttiom-coded.form`) and stored as bf16; the safetensors header and every other byte stay the source's. A value not
exact in bf16 is refused naming its matrix (both forms' values are exact), before its shard is renamed into place.
Every other file is a hard link to the checkpoint's, so OUT must be on the checkpoint's file system. OUT/decoded.json
records the pack (path, size, form, quant). The real checkpoint: 21 shards rewritten (69.5 GB written), 29 files linked,
on $TTIOM_TMP_DIR (/v/data2, the checkpoint's disk); ≈ 5 min at 8 jobs and 0.6 GB RSS for either pack (REAL-BUILD;
budget 20 min, 32G cap, ram lock). The commands are in python/tests/qwen4/convert/test_model.py.

Why not a transform at the Teacher's stream-in (QUANT-METHODS' trun.py): the BFP8_b pack held in RAM adds 34 GB beside
the Teacher's ~110 GiB peak, and decoding the file at each stream-in re-reads it every chunk.
"""

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

try:
    from ...convert import checks, coded_decode
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "convert"))
    import checks
    import coded_decode

PREFIX = "model.language_model."
_EXPERTS = re.compile(rf"{re.escape(PREFIX)}layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)")
_DECODE = {"mxfp4": coded_decode.to_values, "bfp8_b": coded_decode.bfp8_to_values}


class DecodeError(ValueError):
    pass


def to_bf16(values: np.ndarray, what: str) -> np.ndarray:
    """fp32 values as bf16 bits (uint16), refusing any value whose low 16 bits are not zero."""
    bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
    bad = np.flatnonzero(bits & 0xFFFF)
    if bad.size:
        i = int(bad[0])
        raise DecodeError(f"{what}: {bad.size} values not exact in bf16, the first {values.reshape(-1)[i]!r} at {i}")
    return (bits >> 16).astype(np.uint16)


def read_header(path: Path) -> tuple[int, dict]:
    """(the data start, the tensors) of a safetensors file: name -> {dtype, shape, data_offsets} (relative to start)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return 8 + n, header


def pack_matrices(pack: Path) -> tuple[str, str, dict]:
    """(form, quant, name -> (file offset, bytes)) of a Coded Pack."""
    with checks.gguf_reader(pack) as r:
        form = r.get_field("ttiom-coded.form").contents()
        quant = r.get_field("ttiom-coded.quant").contents()
        matrices = {t.name: (int(t.data_offset), int(t.n_bytes)) for t in r.tensors}
    if form not in _DECODE:
        raise DecodeError(f"{pack}: ttiom-coded.form {form!r}, expected one of {sorted(_DECODE)}")
    return form, quant, matrices


def _items(pack: Path, checkpoint: Path, matrices: dict) -> dict[str, list]:
    """shard name -> [(tensor, layer, kind, absolute offset, shape)] of every expert tensor a pack layer covers."""
    layers = {int(m.group(1)) for m in re.finditer(r"^layers\.(\d+)\.", "\n".join(matrices), re.M)}
    shards: dict[str, list] = {}
    for shard in sorted(p.name for p in checkpoint.glob("*.safetensors")):
        start, header = read_header(checkpoint / shard)
        for name, t in sorted(header.items()):
            m = _EXPERTS.fullmatch(name)
            if m is None or int(m.group(1)) not in layers:
                continue
            if t["dtype"] != "BF16" or len(t["shape"]) != 3:
                raise DecodeError(f"{shard}: {name} is {t['dtype']} {t['shape']}, expected BF16 [E, N, K]")
            offset = start + t["data_offsets"][0]
            shards.setdefault(shard, []).append((name, int(m.group(1)), m.group(2), offset, tuple(t["shape"])))
    found = {layer for items in shards.values() for _, layer, *_ in items}
    if found != layers:
        raise DecodeError(f"{checkpoint}: no expert tensors for the pack's layers {sorted(layers - found)}")
    return shards


def _decode_tensor(pack: str, tmp: str, item: tuple, form: str, matrices: dict) -> str:
    """Writes one expert tensor's decoded bf16 values into the shard's temp file at the tensor's offset."""
    name, layer, kind, offset, (experts, rows, cols) = item
    decode = _DECODE[form]
    parts = [("w1", rows // 2), ("w3", rows // 2)] if kind == "gate_up_proj" else [("w2", rows)]
    with open(pack, "rb") as src, open(tmp, "r+b") as dst:
        at = offset
        for e in range(experts):
            for w, n in parts:
                matrix = f"layers.{layer}.ffn.experts.{e}.{w}.weight"
                if matrix not in matrices:
                    raise DecodeError(f"{pack}: no {matrix} for {name}[{e}]")
                where, size = matrices[matrix]
                data = os.pread(src.fileno(), size, where)
                if len(data) != size:
                    raise DecodeError(f"{pack}: {matrix}: {len(data)} B at {where}, expected {size}")
                values = to_bf16(decode(np.frombuffer(data, np.uint8), n, cols), f"{pack}: {matrix}")
                b = values.tobytes()
                if os.pwrite(dst.fileno(), b, at) != len(b):
                    raise OSError(f"{tmp}: short write at {at}")
                at += len(b)
    return name


def _prepare(source: Path, tmp: Path, items: list) -> None:
    """tmp: source's size, every byte outside the items' tensors copied from source (the header included)."""
    size = source.stat().st_size
    ranges = sorted((offset, offset + 2 * int(np.prod(shape))) for _, _, _, offset, shape in items)
    with open(source, "rb") as src, open(tmp, "wb") as dst:
        dst.truncate(size)
        at = 0
        for begin, end in [*ranges, (size, size)]:
            while at < begin:
                data = os.pread(src.fileno(), min(begin - at, 64 << 20), at)
                if not data or os.pwrite(dst.fileno(), data, at) != len(data):
                    raise OSError(f"{source} -> {tmp}: short copy at {at}")
                at += len(data)
            at = max(at, end)


def _link_tree(checkpoint: Path, out: Path, skip: set[str]) -> None:
    for path in sorted(checkpoint.rglob("*")):
        rel = path.relative_to(checkpoint)
        if rel.parts[0] == "__pycache__" or str(rel) in skip:
            continue
        if path.is_dir():
            (out / rel).mkdir(exist_ok=True)
            continue
        try:
            os.link(path, out / rel)
        except OSError as e:
            if e.errno == 18:  # EXDEV
                raise DecodeError(f"{out}: not on {checkpoint}'s file system; OUT's other files are hard links") from e
            raise


def decode(pack, checkpoint, out, jobs: int = 8) -> dict:
    """Writes the decoded checkpoint OUT (a new directory); returns decoded.json's record."""
    pack, checkpoint, out = Path(pack).absolute(), Path(checkpoint).absolute(), Path(out).absolute()
    form, quant, matrices = pack_matrices(pack)
    shards = _items(pack, checkpoint, matrices)
    out.mkdir(parents=True)
    _link_tree(checkpoint, out, set(shards))
    tmps = {shard: out / f"{shard}.tmp" for shard in shards}
    try:
        for shard, items in shards.items():
            _prepare(checkpoint / shard, tmps[shard], items)
        left = {shard: len(items) for shard, items in shards.items()}
        ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(jobs, mp_context=ctx) as pool:
            futures = {
                pool.submit(_decode_tensor, str(pack), str(tmps[shard]), item, form, matrices): shard
                for shard, items in shards.items()
                for item in items
            }
            for f in concurrent.futures.as_completed(futures):
                f.result()
                shard = futures[f]
                left[shard] -= 1
                if left[shard] == 0:
                    os.replace(tmps[shard], out / shard)
    except BaseException:
        for tmp in tmps.values():
            tmp.unlink(missing_ok=True)
        raise
    record = {
        "pack": str(pack),
        "size": pack.stat().st_size,
        "form": form,
        "quant": quant,
        "checkpoint": str(checkpoint),
    }
    (out / "decoded.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("pack", type=Path, help="coded-pack.gguf or coded-pack-bfp8.gguf")
    p.add_argument("checkpoint", type=Path, help="the Qwen checkpoint directory the pack was built from")
    p.add_argument("out", type=Path, help="a new directory on the checkpoint's file system")
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args(argv)
    try:
        print(json.dumps(decode(args.pack, args.checkpoint, args.out, args.jobs)))
    except DecodeError as e:
        print(f"decoded_checkpoint: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
