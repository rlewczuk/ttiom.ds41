# SPDX-License-Identifier: Apache-2.0
"""The sample rows of model_qwen4_engram: 4,096 table rows of the real checkpoint ($TTIOM_QWEN4_CHECKPOINT_DIR) and
their expected decode, ttiom.convert.rtn's q8_0 then its decoder and .bfloat16() (FAKE-QUANT's generator).

The ids are the first row, the last row, each shard's last row, then random rows (fixed seed) up to 4,096. Writes
OUT/ids.u32 (little-endian) and OUT/rows.bf16 (128 values a row, 1 MiB)."""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch
from ttiom.convert import rtn
from ttiom.convert.sources import Checkpoint

N = 4096
SHARD = re.compile(r"model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    ck = Checkpoint(Path(os.environ["TTIOM_QWEN4_CHECKPOINT_DIR"]))
    shards = sorted(((int(m.group(1)), n) for n in ck.tensors if (m := SHARD.fullmatch(n))))
    names = [n for _, n in shards]
    per = ck.tensors[names[0]].shape[0]
    total = per * len(names)
    ids = [0, total - 1, *(per * (i + 1) - 1 for i in range(len(names)))]
    rng = np.random.default_rng(0x51E6)
    ids += [int(x) for x in rng.integers(0, total, N - len(ids))]
    rows = []
    for r in ids:
        raw = ck.read(names[r // per], rows=range(r % per, r % per + 1))
        rows.append(torch.from_numpy(raw).view(torch.bfloat16))
    x = torch.cat(rows)
    decoded = rtn.decode_q8_0(rtn.q8_0(x)).bfloat16()
    out.mkdir(parents=True, exist_ok=True)
    (out / "ids.u32").write_bytes(np.array(ids, dtype="<u4").tobytes())
    (out / "rows.bf16").write_bytes(decoded.view(torch.int16).numpy().tobytes())


if __name__ == "__main__":
    main()
