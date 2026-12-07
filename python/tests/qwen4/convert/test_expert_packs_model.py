# SPDX-License-Identifier: Apache-2.0
"""Qwen's real Coded Packs in $TTIOM_QWEN4_MODEL_DIR against independent references (REAL-BUILD; Epic
QWEN-EXPERT-PACKS acceptance items 6 and 8). Both read only; ≤ 60 s at a 16G cap, writes nothing:

  set -a; . .cswd/machine.env; set +a
  systemd-run --user --scope --quiet --slice=ttiom-jobs.slice -p MemoryMax=16G -- \\
      uv run --project python pytest -m model -s python/tests/qwen4/convert/test_expert_packs_model.py

- The fixture check: coded-pack.gguf's w1, w3 and w2 of layers 0 and 39, experts 0 and 1, against QUANT-METHODS' GPU
  fixture of M2 (damp 1.0), copied to $TTIOM_DATA_DIR/expert-packs-qwen4/fixture-m2d1/: scale bytes all equal, at
  most 0.1 % of code bytes different (-0 nibbles as +0), and the Hessian-weighted error e = tr(ΔW H ΔWᵀ) within 1 %
  of the fixture's; the same bounds for quant.m2 on the fixture's own H, so a failure points at the statistics (the
  pack fails alone) or the quantizer (both fail). The captured statistics' distance to the fixture's H is printed while
  $TTIOM_DATA_DIR/expert-stats-qwen4/'s layer files exist.
- The `teacher` cases: the Teacher rows of the decoded packs (decoded_checkpoint.py, then scripts/qwen4-teacher; the
  commands are in python/tests/qwen4/convert/test_model.py) in $TTIOM_DATA_DIR/expert-packs-qwen4/rows/<run>/: the fp32
  runs' top-1 and KL inside the intervals of the runs they reproduce; the 007 target's paired numbers against the
  ceiling rows printed, never asserted. Each skips while its rows are missing.
"""

import json
import os
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from safetensors import safe_open

from ttiom import paths
from ttiom.convert import quant
from ttiom.quality.paired import pair
from ttiom.quality.rows import read_rows

from ...convert import coded_decode

pytestmark = [
    pytest.mark.model,
    pytest.mark.needs("TTIOM_QWEN4_MODEL_DIR", "TTIOM_QWEN4_CHECKPOINT_DIR", "TTIOM_DATA_DIR"),
]

PREFIX = "model.language_model."
LAYERS, EXPERTS = (0, 39), (0, 1)
INTER = 512
# Q1 a (the user): the fixture check's bounds
CODE_BYTES_DIFFERING = 0.001
ERROR_RATIO = 0.01


def _records() -> Path:
    return paths.require("TTIOM_DATA_DIR") / "expert-packs-qwen4"


@pytest.fixture(scope="module")
def pack() -> tuple[Path, dict]:
    p = paths.require("TTIOM_QWEN4_MODEL_DIR") / "coded-pack.gguf"
    if not p.exists():
        pytest.skip(f"no {p}; ttiom-convert build writes it (test_model.py's commands)")
    return p, {t.name: (int(t.data_offset), int(t.n_bytes)) for t in gguf.GGUFReader(p).tensors}


@pytest.fixture(scope="module")
def checkpoint():
    d = paths.require("TTIOM_QWEN4_CHECKPOINT_DIR")
    weight_map = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]

    def read(name: str, e: int) -> torch.Tensor:
        with safe_open(str(d / weight_map[name]), "pt") as f:
            return f.get_slice(name)[e]

    return read


def _plus_zero_nibbles(codes: np.ndarray) -> np.ndarray:
    """E2M1 code bytes with each -0 nibble (8) as +0."""
    lo, hi = codes & 15, codes >> 4
    return np.where(lo == 8, 0, lo) | (np.where(hi == 8, 0, hi) << 4)


def _error(codes: np.ndarray, scales: np.ndarray, W: np.ndarray, H: np.ndarray) -> float:
    d = quant.dequant_fp4(codes, scales).astype(np.float64) - W.astype(np.float64)
    return float(np.einsum("ij,ij->", d @ H.astype(np.float64), d))


def _compare(codes, scales, fcodes, fscales, W, H) -> dict:
    differing = int(np.count_nonzero(_plus_zero_nibbles(codes) != _plus_zero_nibbles(fcodes)))
    e, e_fix = _error(codes, scales, W, H), _error(fcodes, fscales, W, H)
    return {
        "scales_equal": bool(np.array_equal(scales, fscales)),
        "code_bytes_differing": differing / codes.size,
        "e": e,
        "e_fixture": e_fix,
        "ratio": e / e_fix - 1,
    }


def _passes(c: dict) -> bool:
    return c["scales_equal"] and c["code_bytes_differing"] <= CODE_BYTES_DIFFERING and abs(c["ratio"]) <= ERROR_RATIO


def _matrices(fixture: dict, gate_up: torch.Tensor, down: torch.Tensor):
    """(w, W fp32 [N, K], H, fixture codes, fixture scales) of the three matrices of one expert."""
    gu = gate_up.float().numpy()
    for w, rows in (("w1", slice(0, INTER)), ("w3", slice(INTER, 2 * INTER))):
        yield w, gu[rows], fixture["H_gu"], fixture["codes_gu"][rows], fixture["scales_gu"][rows]
    yield "w2", down.float().numpy(), fixture["H_d"], fixture["codes_d"], fixture["scales_d"]


def test_the_pack_and_m2_on_the_fixtures_h_reproduce_quant_methods_gpu_fixture(pack, checkpoint):
    path, matrices = pack
    fixture_dir = _records() / "fixture-m2d1"
    if not fixture_dir.is_dir():
        pytest.skip(f"no {fixture_dir}: copy /v/data2/tmp/qwen4-quant-methods/fixture-m2d1/ there")
    stats_dir = paths.require("TTIOM_DATA_DIR") / "expert-stats-qwen4"
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    failed = []
    try:
        fd = os.open(path, os.O_RDONLY)
        for layer in LAYERS:
            p = f"{PREFIX}layers.{layer}.mlp.experts."
            stats = stats_dir / f"layer-{layer:02d}.safetensors"
            captured = safe_open(str(stats), "np") if stats.exists() else None
            for e in EXPERTS:
                fixture = dict(np.load(fixture_dir / f"L{layer:02d}.E{e:03d}.npz"))
                if captured is not None:
                    for which, key in (("gate_up", "H_gu"), ("down", "H_d")):
                        h = captured.get_tensor(f"experts.{e}.{which}")
                        rel = np.linalg.norm(h - fixture[key]) / np.linalg.norm(fixture[key])
                        print(f"L{layer:02d}.E{e:03d} {which}: ‖H_capture − H_fixture‖_F / ‖H_fixture‖_F = {rel:.3e}")
                    rows = int(captured.get_tensor("rows")[e])
                    print(
                        f"L{layer:02d}.E{e:03d} rows {rows}, fixture n {int(fixture['n'])}; rows < 256: {rows < 256}, "
                        f"fixture fallback: {bool(fixture['fallback'])}"
                    )
                gate_up, down = checkpoint(p + "gate_up_proj", e), checkpoint(p + "down_proj", e)
                for w, W, H, fcodes, fscales in _matrices(fixture, gate_up, down):
                    name = f"layers.{layer}.ffn.experts.{e}.{w}.weight"
                    offset, size = matrices[name]
                    codes, scales = coded_decode.to_checkpoint(
                        np.frombuffer(os.pread(fd, size, offset), np.uint8), *W.shape
                    )
                    mc, ms = quant.m2(torch.from_numpy(W), torch.from_numpy(H), 1.0)
                    for who, c in (
                        ("pack", _compare(codes, scales, fcodes, fscales, W, H)),
                        ("m2", _compare(mc.numpy(), ms.numpy(), fcodes, fscales, W, H)),
                    ):
                        print(
                            f"{name} {who}: scales equal {c['scales_equal']}, code bytes differing "
                            f"{100 * c['code_bytes_differing']:.4f} %, e {c['e']:.6e}, e_fixture {c['e_fixture']:.6e}, "
                            f"e / e_fixture - 1 = {c['ratio']:+.3e}"
                        )
                        if not _passes(c):
                            failed.append(f"{name} {who}")
        os.close(fd)
    finally:
        torch.set_num_threads(threads)
    assert not failed, failed


# --- the Teacher checks

# (pack run, the run it reproduces): that run's interval of top-1 and KL against the Teacher
FP32_RUNS = {
    # QUANT-METHODS report.json fp32/set-m2d1: top-1 90.07 %, KL 0.0955
    "mx-set-fp32": {"top1": (0.8854, 0.9163), "kl": (0.0719, 0.1231)},
    # QUANT-FORMATS findings § Routed Experts, run 3 set-x-bfp8: top-1 94.05 %, KL 0.0332
    "b8-set-fp32": {"top1": (0.9291, 0.9510), "kl": (0.0215, 0.0470)},
}
# the 007 target (the user): against the ceiling rows, Δconfident top-1 ≥ -1.5 pp and ΔKL ≤ +0.06 on the set, ΔKL ≤
# +0.015 on the long sample
CEIL_RUNS = {"mx-set-ceil": "set", "mx-long-ceil": "long", "b8-set-ceil": "set", "b8-long-ceil": "long"}
SET_X_BFP8 = Path("/v/data2/tmp/qwen4-quant-formats/rows/set-x-bfp8/teacher.tsv")


def _rows(run: str) -> Path:
    path = _records() / "rows" / run / "teacher.tsv"
    if not path.exists():
        pytest.skip(f"no {path}; test_model.py has the Teacher commands")
    return path


def _teacher(which: str):
    return read_rows(paths.require("TTIOM_DATA_DIR") / "teacher-qwen4" / which / "teacher.tsv")


@pytest.mark.parametrize("run", sorted(FP32_RUNS))
def test_teacher_fp32_runs_land_in_the_interval_of_the_run_they_reproduce(run):
    got = pair(_teacher("set"), read_rows(_rows(run)), None)
    top1 = 1 + got["top1"]["delta"]
    kl = got["kl"]["delta"]
    t, k = got["top1"], got["kl"]
    print(
        f"{run}: top-1 {100 * top1:.2f} % [{100 * (1 + t['lo']):.2f}, {100 * (1 + t['hi']):.2f}], "
        f"KL {kl:.4f} [{k['lo']:.4f}, {k['hi']:.4f}]"
    )
    lo, hi = FP32_RUNS[run]["top1"]
    assert lo <= top1 <= hi, (run, "top-1", top1)
    lo, hi = FP32_RUNS[run]["kl"]
    assert lo <= kl <= hi, (run, "KL", kl)


@pytest.mark.parametrize("run", sorted(CEIL_RUNS))
def test_teacher_ceil_runs_print_the_007_targets_paired_numbers(run):
    which = CEIL_RUNS[run]
    path = _rows(run)
    ceiling = read_rows(paths.require("TTIOM_DATA_DIR") / "teacher-qwen4" / "ceiling" / which / "teacher.tsv")
    got = pair(_teacher(which), read_rows(path), ceiling)
    c, k = got["top1_confident"], got["kl"]
    kl_target = 0.06 if which == "set" else 0.015
    print(
        f"{run} vs ceiling/{which}: Δconfident top-1 {100 * c['delta']:+.2f} pp [{100 * c['lo']:+.2f}, "
        f"{100 * c['hi']:+.2f}] (target ≥ -1.5 pp{', met' if c['delta'] >= -0.015 else ', MISSED'}), "
        f"ΔKL {k['delta']:+.4f} [{k['lo']:+.4f}, {k['hi']:+.4f}] "
        f"(target ≤ +{kl_target}{', met' if k['delta'] <= kl_target else ', MISSED'})"
    )


def test_teacher_b8_set_fp32_rows_against_quant_formats_set_x_bfp8():
    path = _rows("b8-set-fp32")
    if not SET_X_BFP8.exists():
        pytest.skip(f"no {SET_X_BFP8}")
    print(f"b8-set-fp32 teacher.tsv byte-identical to set-x-bfp8's: {path.read_bytes() == SET_X_BFP8.read_bytes()}")
