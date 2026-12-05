# SPDX-License-Identifier: Apache-2.0
"""Writes the inputs and the Python-made fixtures of test_rtn.py into test/data/rtn/ (raw little-endian, shapes in
rtn.json). Committed with its outputs; rerun only to change them:

  uv run --project python python python/tests/convert/rtn_fixtures.py inputs test/data/rtn
      inputs_f32.bin / inputs_bf16.bin: [256, 32] fp32, 8 tiles of 32 × 32, the BFP8_b edge cases (ties, false ties
      from dropped bits, zeros, subnormals, wide exponent spreads, saturation) and random rows; the bf16 file is the
      same rounded to bf16 (RNE). test/convert/rtn_fixtures.cpp packs both (bfp8_host_*.bin, bfp8tc_*.bin).
  uv run --project python python python/tests/convert/rtn_fixtures.py iq4_nl test/data/rtn [QUANT_ERR_PY]
      iq4_nl_in.bin [32, 128] fp32 and iq4_nl_fake.bin, the research port's values
      (/v/data2/tmp/qwen4-quant-err/quant_err.py `iq4_nl`, its function only; the script itself is not run).
"""

import ast
import json
import sys
from pathlib import Path

import torch

RESEARCH = "/v/data2/tmp/qwen4-quant-err/quant_err.py"
SHAPES = {
    "inputs_f32.bin": [256, 32],
    "inputs_bf16.bin": [256, 32],
    "iq4_nl_in.bin": [32, 128],
    "iq4_nl_fake.bin": [32, 128],
}


def _f(bits: list[int]) -> torch.Tensor:
    return torch.tensor(bits, dtype=torch.int64).to(torch.int32).view(torch.float32)


def _bits(e: int, m: int, sign: int = 0) -> int:
    return ((sign << 31) | (e << 23) | m) & 0xFFFFFFFF


def edge_rows() -> list[torch.Tensor]:
    """16-value face rows, each one BFP8_b block."""
    rows = []
    # ties at the shared exponent 127 (1.0 leads): low 17 bits 0x10000, guard even and odd, both signs
    rows.append(_f([_bits(127, 0)] + [_bits(127, (k << 17) | 0x10000, k % 2) for k in range(15)]))
    rows.append(_f([_bits(127, 0x7FFFFF)] + [_bits(127, (k << 17) | 0x10000) for k in range(48, 63)]))
    # one and two below the shared exponent: true ties, and false ties made by the shifted-out bits
    rows.append(
        _f(
            [_bits(130, 0)]
            + [_bits(129, (k << 18) | 0x20000) for k in range(5)]
            + [_bits(129, (k << 18) | 0x20001) for k in range(5)]
            + [_bits(128, (k << 19) | 0x40000 | (k & 1)) for k in range(5)]
        )
    )
    # just above and just below a tie
    rows.append(_f([_bits(127, 0)] + [_bits(127, (k << 17) | 0x10000 + d) for k in range(5) for d in (-1, 1, 2)]))
    # zeros, negative zero, subnormals beside normals; then a row of only subnormals and zeros
    rows.append(_f([0, _bits(0, 0, 1), _bits(0, 1), _bits(0, 0x7FFFFF, 1), _bits(1, 0), _bits(1, 5, 1)] + [0] * 10))
    rows.append(_f([_bits(0, 1 << k, k % 2) for k in range(16)]))
    rows.append(torch.zeros(16))
    rows.append(_f([0, _bits(0, 0, 1)] * 8))
    # wide exponent spread: 2^100 beside small values, down to the smallest normals
    rows.append(
        _f([_bits(227, 0x123456)] + [_bits(227 - 3 * k, (k * 0x11111) & 0x7FFFFF, k % 2) for k in range(1, 16)])
    )
    rows.append(
        _f([_bits(254, 0x7F0000), _bits(1, 0), _bits(254, 0, 1)] + [_bits(254 - k, 0x400000) for k in range(13)])
    )
    # saturation: the largest mantissas round up past 127
    rows.append(_f([_bits(127, 0x7FFFFF - k, k % 2) for k in range(16)]))
    rows.append(_f([_bits(200, 0x7F0000 | k) for k in range(16)]))
    # magnitudes 1 … 7 bits below the leader (shift 0 … 7, each with the dropped bits set)
    rows.append(_f([_bits(140, 0)] + [_bits(140 - (k % 8), 0x7FFFFF if k < 8 else 0x0FFFF) for k in range(15)]))
    return rows


def inputs() -> torch.Tensor:
    """[256, 32] fp32: the edge rows as faces' rows, then random rows (Gaussian at mixed scales, some bf16-valued)."""
    g = torch.Generator().manual_seed(7)
    edge = torch.stack(edge_rows())
    n = 256 * 32 // 16
    rnd = torch.randn(n - len(edge), 16, generator=g) * torch.exp2(
        torch.randint(-20, 20, (n - len(edge), 1), generator=g)
    )
    rnd[::3] = rnd[::3].bfloat16().float()
    rnd[1::7, ::5] = 0
    return torch.cat([edge, rnd]).reshape(256, 32)


def _research_iq4_nl(path: str):
    """The research port's iq4_nl and its constants, without running the script (it reads a checkpoint)."""
    tree = ast.parse(Path(path).read_text())
    keep = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name == "iq4_nl")
        or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in ("KV", "KMID") for t in n.targets))
    ]
    scope = {"torch": torch}
    exec(compile(ast.Module(keep, type_ignores=[]), path, "exec"), scope)
    return scope["iq4_nl"]


def iq4_nl_input() -> torch.Tensor:
    """[32, 128] fp32: Gaussian rows at the n-gram table's scale, with a zero block, a constant block, ties of the
    max and one outlier block."""
    g = torch.Generator().manual_seed(8)
    x = (torch.randn(32, 128, generator=g) * 0.02).bfloat16().float()
    x[0, :32] = 0
    x[1, :32] = 0.5
    x[2, :32] = torch.where(torch.arange(32) % 2 == 0, 0.1, -0.1)
    x[3, 5] = 3.0
    x[4, :32] = torch.linspace(-1, 1, 32)
    return x


def write(out: Path, name: str, t: torch.Tensor) -> None:
    assert list(t.shape) == SHAPES[name], (name, t.shape)
    (out / name).write_bytes(t.float().contiguous().numpy().tobytes())
    index = out / "rtn.json"
    shapes = json.loads(index.read_text()) if index.exists() else {}
    shapes[name] = list(t.shape)
    index.write_text(json.dumps(dict(sorted(shapes.items())), indent=1) + "\n")


def read(out: Path, name: str) -> torch.Tensor:
    shape = json.loads((out / "rtn.json").read_text())[name]
    return torch.frombuffer(bytearray((out / name).read_bytes()), dtype=torch.float32).reshape(shape)


def main(argv: list[str]) -> int:
    mode, out = argv[0], Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    if mode == "inputs":
        x = inputs()
        write(out, "inputs_f32.bin", x)
        write(out, "inputs_bf16.bin", x.bfloat16().float())
    elif mode == "iq4_nl":
        x = iq4_nl_input()
        write(out, "iq4_nl_in.bin", x)
        write(out, "iq4_nl_fake.bin", _research_iq4_nl(argv[2] if len(argv) > 2 else RESEARCH)(x))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
