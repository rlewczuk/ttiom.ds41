# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.quant against independent oracles: ttiom.ref.quant (torch) for the decoders, and for m2 the committed
fixture test/data/quant/ of QUANT-METHODS' qm.py (written by quant_fixtures.py; this test never reads qm.py)."""

import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

from ttiom.convert import quant
from ttiom.ref import quant as ref

from . import quant_fixtures

DATA = Path(__file__).resolve().parents[3] / "test" / "data" / "quant"

CODES = np.arange(256, dtype=np.uint8)
NAN_E4M3 = (0x7F, 0xFF)


def assert_bits_equal(got: np.ndarray, want: torch.Tensor):
    """Equal shape and dtype float32, equal NaN masks, equal bit patterns elsewhere (plan.md decision 2)."""
    want = want.numpy()
    assert got.dtype == np.float32 and want.dtype == np.float32
    assert got.shape == want.shape
    nan = np.isnan(want)
    np.testing.assert_array_equal(np.isnan(got), nan)
    np.testing.assert_array_equal(got[~nan].view(np.uint32), want[~nan].view(np.uint32))


def test_e4m3_all_codes():
    assert_bits_equal(quant.e4m3_to_f32(CODES), ref.e4m3_to_float(torch.from_numpy(CODES)))
    assert np.isnan(quant.e4m3_to_f32(np.array(NAN_E4M3, np.uint8))).all()


def test_e8m0_all_codes():
    assert_bits_equal(quant.e8m0_to_f32(CODES), ref.e8m0_to_float(torch.from_numpy(CODES)))
    assert np.isnan(quant.e8m0_to_f32(np.array([0xFF], np.uint8))).all()


def test_fp4_all_bytes():
    assert_bits_equal(quant.fp4_to_f32(CODES), ref.unpack_fp4(torch.from_numpy(CODES)))
    assert quant.fp4_to_f32(CODES).shape == (512,)


def test_int8_is_viewed_as_uint8():
    signed = CODES.view(np.int8).reshape(16, 16)
    assert_bits_equal(quant.e4m3_to_f32(signed), ref.e4m3_to_float(torch.from_numpy(signed)))
    assert_bits_equal(quant.fp4_to_f32(signed), ref.unpack_fp4(torch.from_numpy(signed)))
    assert_bits_equal(quant.e8m0_to_f32(signed), ref.e8m0_to_float(torch.from_numpy(CODES.reshape(16, 16))))


@pytest.mark.parametrize("fn", [quant.e4m3_to_f32, quant.e8m0_to_f32, quant.fp4_to_f32])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int32])
def test_decoders_reject_other_dtypes(fn, dtype):
    with pytest.raises(TypeError):
        fn(np.zeros(4, dtype))


def _fp8_codes(rng, shape) -> np.ndarray:
    """Random E4M3 codes without the two NaN codes."""
    codes = rng.integers(0, 256, shape, dtype=np.uint8)
    while (bad := np.isin(codes, NAN_E4M3)).any():
        codes[bad] = rng.integers(0, 256, int(bad.sum()), dtype=np.uint8)
    return codes


def _scales(rng, shape) -> np.ndarray:
    return rng.integers(100, 155, shape, dtype=np.uint8)


@pytest.mark.parametrize("shape", [(1000, 1000), (3, 200, 70), (64, 96)])
def test_dequant_fp8(shape):
    rng = np.random.default_rng(sum(shape))
    w = _fp8_codes(rng, shape)
    scale = _scales(rng, (*shape[:-2], -(-shape[-2] // 32), -(-shape[-1] // 32)))
    want = ref.dequant_fp8(torch.from_numpy(w), torch.from_numpy(scale)).float()
    assert_bits_equal(quant.dequant_fp8(w, scale), want)


def test_dequant_fp8_other_block():
    rng = np.random.default_rng(7)
    w, scale = _fp8_codes(rng, (5, 300)), _scales(rng, (5, 10))
    want = ref.dequant_fp8(torch.from_numpy(w), torch.from_numpy(scale), block=(1, 32)).float()
    assert_bits_equal(quant.dequant_fp8(w, scale, block=(1, 32)), want)


@pytest.mark.parametrize("shape", [(2000, 256), (2, 64, 48)])
def test_dequant_fp4(shape):
    rng = np.random.default_rng(shape[-1])
    w = rng.integers(0, 256, shape, dtype=np.uint8)
    scale = _scales(rng, (*shape[:-1], shape[-1] * 2 // 32))
    want = ref.dequant_fp4(torch.from_numpy(w), torch.from_numpy(scale)).float()
    assert_bits_equal(quant.dequant_fp4(w, scale), want)
    assert_bits_equal(quant.dequant_fp4(w.view(np.int8), scale), want)


def test_dequant_rejects_mismatching_scale_shapes():
    w = np.zeros((64, 70), np.uint8)
    for bad in [(2, 2), (3, 3), (2, 3, 1), (2,)]:
        with pytest.raises(ValueError):
            quant.dequant_fp8(w, np.zeros(bad, np.uint8))
    with pytest.raises(ValueError):
        quant.dequant_fp4(np.zeros((4, 32), np.uint8), np.zeros((4, 1), np.uint8))
    with pytest.raises(ValueError):
        quant.dequant_fp4(np.zeros((4, 32), np.uint8), np.zeros((3, 2), np.uint8))


def test_dequant_rejects_float_inputs():
    with pytest.raises(TypeError):
        quant.dequant_fp8(np.zeros((32, 32), np.float32), np.zeros((1, 1), np.uint8))
    with pytest.raises(TypeError):
        quant.dequant_fp8(np.zeros((32, 32), np.uint8), np.ones((1, 1), np.float32))
    with pytest.raises(TypeError):
        quant.dequant_fp4(np.zeros((4, 16), np.float32), np.zeros((4, 1), np.uint8))
    with pytest.raises(TypeError):
        quant.dequant_fp4(np.zeros((4, 16), np.uint8), np.ones((4, 1), np.float32))


# M2


@pytest.fixture
def one_thread():
    """m2's bits are claimed at one torch thread; the thread count is process-wide, so it is restored."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def m2_cases():
    return quant_fixtures.load(DATA)


@pytest.mark.parametrize("case", list(quant_fixtures.CASES))
def test_m2_matches_fixture(case, m2_cases, one_thread):
    W, H, codes, scales = m2_cases[case]
    N, K = W.shape
    got_codes, got_scales = quant.m2(W, H)
    assert got_codes.dtype == torch.uint8 and got_scales.dtype == torch.uint8
    assert got_codes.shape == (N, K // 2) and got_scales.shape == (N, K // 32)
    assert torch.equal(got_scales, scales)
    assert torch.equal(got_codes, codes)


def test_method_name():
    assert quant.METHOD == "m2 damp=1.0"
    assert inspect.signature(quant.m2).parameters["damp"].default == 1.0


def test_generator_missing_qm_exits_2(tmp_path, capsys):
    missing = tmp_path / "none.py"
    assert quant_fixtures.main([str(tmp_path / "out"), str(missing)]) == 2
    assert str(missing) in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def _m2_inputs(N=4, K=64):
    g = torch.Generator().manual_seed(0)
    X = torch.randn(4 * K, K, generator=g)
    return torch.randn(N, K, generator=g).bfloat16(), X.T @ X / (4 * K)


def _nan_at(t: torch.Tensor, value: float) -> torch.Tensor:
    t = t.clone()
    t.view(-1)[1] = value
    return t


W0, H0 = _m2_inputs()


@pytest.mark.parametrize(
    "W, H",
    [
        pytest.param(W0[0], H0, id="w_1d"),
        pytest.param(W0[None], H0, id="w_3d"),
        pytest.param(W0[:, :48], H0[:48, :48], id="k_48"),
        pytest.param(W0, torch.zeros(64, 96), id="h_not_kk"),
        pytest.param(_nan_at(W0, float("nan")), H0, id="w_nan"),
        pytest.param(W0, _nan_at(H0, float("inf")), id="h_inf"),
        pytest.param(W0.int(), H0, id="w_int"),
        pytest.param(W0, H0.int(), id="h_int"),
    ],
)
def test_m2_rejects(W, H):
    with pytest.raises(ValueError):
        quant.m2(W, H)
