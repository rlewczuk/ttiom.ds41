# SPDX-License-Identifier: Apache-2.0
"""Writes test_quant.py's M2 fixture into test/data/quant/: QUANT-METHODS' kept code (qm.py, read from its path, not
vendored) run as `qm.quantize(W, {"H": H}, "m2", damp=1.0)` on the CPU at one torch thread. Committed with its
outputs; rerun only to change them (e.g. after a torch upgrade in python/uv.lock breaks bit-equality):

  uv run --project python python python/tests/convert/quant_fixtures.py test/data/quant [QM_PY]

  m2.npz   per case c: c.w (W's bf16 bits, uint16 [N, K]), c.h (H's bf16 bits, uint16 [K, K]; H's fp32 values are
           bf16-exact), c.codes (E2M1 codes uint8 [N, K/2]), c.scales (E8M0 scale bytes uint8 [N, K/32])
  m2.json  qm.py's path and sha256, the torch version, threads, damp, seed, each case's W shape and what it covers

QM_PY defaults to /v/data2/tmp/qwen4-quant-methods/qm.py (it imports ttiom.convert.rtn); a missing file exits 2.
`load(dir)` is the reader test_quant.py uses; it never touches qm.py.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ttiom.convert import rtn

QM_PY = "/v/data2/tmp/qwen4-quant-methods/qm.py"
DAMP = 1.0
SEED = 20261207
# name: (N, K, covers)
CASES = {
    "two_blocks": (
        32,
        256,
        "two GPTQ blocks (the lazy cross-block update); correlated H, W with outlier columns; a planted floor-1 block",
    ),
    "partial": (32, 160, "a block of 128, then one of 32"),
    "dead": (64, 64, "a dead column (row and column 5 of H zero), an all-zero 32-block of W (byte 3)"),
}
DEAD_COL = 5


def _case(name: str, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """(W bf16 [N, K], H fp32 [K, K] bf16-exact): rows X with a few shared directions plus noise at mixed column
    scales (correlated H), Gaussian W with three outlier columns."""
    N, K, _ = CASES[name]
    n = 4 * K
    basis = torch.randn(4, K, generator=g)
    X = torch.randn(n, 4, generator=g) @ basis * 2 + torch.randn(n, K, generator=g) * torch.exp2(
        torch.randn(K, generator=g)
    )
    W = torch.randn(N, K, generator=g) * 0.02
    W[:, torch.randint(0, K, (3,), generator=g)] *= 8
    if name == "two_blocks":
        # floor-1 on purpose: row 1's first block has its max (1.0 = 4 × the floor scale 2^-2) in column 7, whose
        # H_jj is tiny, and its other values at ±0.1875 (on the halved scale's grid, a tie on the floor one)
        X[:, 7] *= 0.02
        signs = torch.where(torch.rand(32, generator=g) < 0.5, -1.0, 1.0)
        W[1, :32] = 0.1875 * signs
        W[1, 7] = 1.0
    if name == "dead":
        X[:, DEAD_COL] = 0
        W[0, :32] = 0
    H = (X.T @ X / n).bfloat16().float()
    return W.bfloat16(), H


def _load_qm(path: str):
    spec = importlib.util.spec_from_file_location("qm", path)
    qm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qm)
    return qm


def _bits(t: torch.Tensor) -> np.ndarray:
    return t.bfloat16().view(torch.int16).numpy().view(np.uint16)


def _bf16(u16: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(u16.view(np.int16).copy()).view(torch.bfloat16)


def load(out: Path) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """case -> (W bf16 [N, K], H fp32 [K, K], codes uint8 [N, K/2], scales uint8 [N, K/32]) from out/m2.npz."""
    with np.load(Path(out) / "m2.npz") as z:
        return {
            c: (
                _bf16(z[f"{c}.w"]),
                _bf16(z[f"{c}.h"]).float(),
                torch.from_numpy(z[f"{c}.codes"].copy()),
                torch.from_numpy(z[f"{c}.scales"].copy()),
            )
            for c in CASES
        }


def _check_coverage(qm, results: dict) -> None:
    """M1 picks floor-1, floor and floor+1 at least once over the cases; in each case >= 1 % of the codes differ from
    RTN with the same scale bytes (the error feedback acts); dead's zero block has byte 3, H's row and column zero."""
    picks = {-1: 0, 0: 0, 1: 0}
    for name, (W, _, codes, scales) in results.items():
        diff = scales.int() - qm.floor_bytes(W)
        for k in picks:
            picks[k] += int((diff == k).sum())
        rc, _ = rtn.mxfp4(W, scales=scales)
        frac = (rc != codes).float().mean().item()
        assert frac >= 0.01, f"{name}: only {frac:.2%} of the codes differ from RTN"
        print(f"quant_fixtures: {name}: codes != rtn {frac:.1%}, scale bytes {int(scales.min())}..{int(scales.max())}")
    print(f"quant_fixtures: M1 picks floor-1/floor/floor+1: {picks[-1]}/{picks[0]}/{picks[1]}")
    assert all(picks.values()), f"M1 candidates not all picked: {picks}"
    W, H, _, scales = results["dead"]
    assert int(scales[0, 0]) == 3, scales[0, 0]
    assert not H[DEAD_COL].any() and not H[:, DEAD_COL].any()


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[0])
    qm_py = argv[1] if len(argv) > 1 else QM_PY
    if not Path(qm_py).is_file():
        print(f"quant_fixtures: {qm_py}: no such file", file=sys.stderr)
        return 2
    torch.set_num_threads(1)
    qm = _load_qm(qm_py)
    g = torch.Generator().manual_seed(SEED)
    results = {}
    for name in CASES:
        W, H = _case(name, g)
        codes, scales = qm.quantize(W, {"H": H}, "m2", damp=DAMP)
        results[name] = (W, H, codes, scales)
    _check_coverage(qm, results)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, (W, H, codes, scales) in results.items():
        arrays[f"{name}.w"] = _bits(W)
        arrays[f"{name}.h"] = _bits(H)
        arrays[f"{name}.codes"] = codes.numpy()
        arrays[f"{name}.scales"] = scales.numpy()
    np.savez(out / "m2.npz", **arrays)
    meta = {
        "qm_py": qm_py,
        "qm_sha256": hashlib.sha256(Path(qm_py).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "threads": 1,
        "damp": DAMP,
        "seed": SEED,
        "cases": [{"name": n, "w": [N, K], "covers": c} for n, (N, K, c) in CASES.items()],
    }
    (out / "m2.json").write_text(json.dumps(meta, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
