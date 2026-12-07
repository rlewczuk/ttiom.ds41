# SPDX-License-Identifier: Apache-2.0
"""ttiom.convert.rtn against independent oracles: ttiom.convert.quant.dequant_fp4 and coded.pages (MXFP4), gguf-py
(Q8_0, IQ4_NL), ttiom.ref.rounding.fp8_e8m0 (E4M3), and the committed fixtures of test/data/rtn/: tt-metal's host
packer and the device's typecast (BFP8_b), the research port (IQ4_NL)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType, quants

from ttiom.convert import coded, quant, rtn
from ttiom.ref import rounding

from . import rtn_fixtures

DATA = Path(__file__).resolve().parents[3] / "test" / "data" / "rtn"


def gaussian(shape, std=0.02, seed=0, dtype=torch.bfloat16) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * std).to(dtype)


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


def block(values) -> torch.Tensor:
    """One 32-wide fp32 block from leading values, padded with zeros."""
    v = torch.zeros(32)
    v[: len(values)] = torch.tensor(values, dtype=torch.float32)
    return v


# MXFP4


@pytest.mark.parametrize("search", [False, True])
def test_mxfp4_decodes_through_dequant_fp4(search):
    x = gaussian((64, 256), seed=1)
    codes, scales = rtn.mxfp4(x, search=search)
    assert codes.shape == (64, 128) and scales.shape == (64, 8) and codes.dtype == scales.dtype == torch.uint8
    want = quant.dequant_fp4(codes.numpy(), scales.numpy())
    got = rtn.fake(x, "mxfp4s" if search else "mxfp4")
    np.testing.assert_array_equal(got.numpy(), want)
    np.testing.assert_array_equal(rtn.decode_mxfp4(codes, scales).numpy(), want)


def test_mxfp4_floor_rule_edge_blocks():
    rows = torch.stack(
        [
            block([1.0, 0.25, -0.75]),  # amax a power of two: scale 2^-2, 0.75/0.25 = 3 exact
            block([0.99999994, 0.1]),  # amax just below one: floor log2 = -1, scale 2^-3; 0.99999994/0.125 -> 8 -> 6
            block([7.0, 5.0, 1.0]),  # saturation: scale 2^0, 7 -> 6, 5 a tie of 4 and 6 -> 4 (even code)
            torch.zeros(32),  # all zero -> scale byte 3
            block([1.0, 0.0625, 0.1875, -0.3125]),  # ties of E2M1 at scale 2^-2: 0.25, 0.75, 1.25 times 0.25
        ]
    )
    codes, scales = rtn.mxfp4(rows)
    assert scales[:, 0].tolist() == [125, 124, 127, 3, 125]
    v = rtn.decode_mxfp4(codes, scales)
    assert v[0, :3].tolist() == [1.0, 0.25, -0.75]
    assert v[1, :2].tolist() == [0.75, 0.125]
    assert v[2, :3].tolist() == [6.0, 4.0, 1.0]
    assert v[3].abs().sum() == 0
    assert v[4, :4].tolist() == [1.0, 0.0, 0.25, -0.25]  # 0.25 -> 0 (even), 0.75 -> 1, 1.25 -> 1 (even)


@pytest.mark.parametrize("value", [2.0**-125, 2.0**-123])
def test_mxfp4_scale_byte_out_of_range_raises(value):
    with pytest.raises(ValueError, match=r"scale bytes .* outside 3\.\.252"):
        rtn.mxfp4(block([value]).view(1, 32))
    rtn.mxfp4(block([2.0**-122]).view(1, 32))  # byte 3
    with pytest.raises(ValueError, match=r"scale bytes 253\.\.253"):
        rtn.mxfp4(block([1.0]).view(1, 32), scales=torch.tensor([[253]], dtype=torch.uint8))


def test_mxfp4_shape_and_explicit_scales():
    with pytest.raises(ValueError, match=r"\[4, 48\].*multiple of the block 32"):
        rtn.mxfp4(torch.zeros(4, 48))
    x = gaussian((2, 64), seed=2)
    scales = torch.full((2, 2), 122, dtype=torch.uint8)
    codes, s = rtn.mxfp4(x, scales=scales)
    assert torch.equal(s, scales)
    want = torch.clamp(x.float().abs() / 2**-5, max=6)  # magnitude in units of the scale
    got = rtn.decode_mxfp4(codes, s).abs() / 2**-5
    assert (got - want).abs().max() <= 0.5 * 2  # E2M1 steps are at most 2 apart


def _sse(x, q):
    return ((q - x.float()) ** 2).unflatten(-1, (-1, 32)).sum(-1)


def test_mxfp4s_sse_is_the_better_of_two_scales():
    x = gaussian((128, 512), seed=3)
    floor_codes, floor_scales = rtn.mxfp4(x)
    up = rtn.decode_mxfp4(*rtn.mxfp4(x, scales=floor_scales + 1))
    s_floor, s_up = _sse(x, rtn.decode_mxfp4(floor_codes, floor_scales)), _sse(x, up)
    s_search = _sse(x, rtn.fake(x, "mxfp4s"))
    assert torch.equal(s_search, torch.minimum(s_floor, s_up))
    assert (s_search <= s_floor).all()
    assert (s_up < s_floor).any() and (s_up > s_floor).any()  # both choices happen


@pytest.fixture
def one_thread():
    """Many small elementwise ops: torch's threads mostly spin in their barriers (3x the CPU time of one thread), so
    on a loaded machine (load ~100) 16 concurrent copies of the case took 24-27 s each at 4 threads and 0.5-1.1 s at
    one. The thread count is process-wide, so it is restored."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_mxfp4s_beats_mxfp4_on_gaussian_matrices_and_pages_accept_both(one_thread):
    """16 bf16 64 × 2048 Gaussian matrices at the weights' scales (std 0.005 … 0.05, research
    quant-error-by-format.md): mxfp4s has the lower relative RMS error on every one; coded.pages takes both.
    mxfp4s ≤ mxfp4 holds per block by construction (the search keeps the lower-SSE scale), so 4096 blocks a matrix
    make it strict. 512 rows at 4 torch threads took 13.8 s at load 19 (threads oversubscribing a loaded CPU)."""
    for i in range(16):
        x = gaussian((64, 2048), std=0.005 * (1 + 0.6 * i), seed=100 + i)
        xf = x.float()
        rel = {f: ((rtn.fake(x, f) - xf).norm() / xf.norm()).item() for f in ("mxfp4", "mxfp4s")}
        assert rel["mxfp4s"] < rel["mxfp4"], (i, rel)
        if i % 5 == 0:
            for search in (False, True):
                codes, scales = rtn.mxfp4(x, search=search)
                assert coded.pages(codes.numpy(), scales.numpy()).shape == (64 * 2048 // 2048, coded.PAGE)


def test_scale_range_matches_coded():
    assert (rtn.S_MIN, rtn.S_MAX) == (coded.S_MIN, coded.S_MAX)


# E4M3, Q8_0


def test_e4m3_is_fp8_e8m0():
    x = gaussian((64, 128), std=0.3, seed=4)
    x[0, :32] = 0
    y, _, _ = rounding.fp8_e8m0(x)
    assert bits_equal(rtn.fake(x, "e4m3"), y.float())
    codes, scales = rtn.e4m3(x)
    assert codes.shape == (64, 128) and scales.shape == (64, 4)


def test_q8_0_is_gguf_bitwise():
    x = gaussian((64, 256), std=0.5, seed=5).float()
    x[0, :32] = 0
    x[1, :32] = torch.arange(32) - 15.5  # ties of the rounding of x · (1/d) near k + 0.5
    x[2, :32] = torch.linspace(-127, 127, 32)  # q exactly integral
    x[3, :8] = torch.tensor([1e-30, -3e-39, 2.5, -2.5, 0.5, 127.0, -127.0, 63.5])  # tiny, subnormal, ties
    want = quants.quantize(x.numpy(), GGMLQuantizationType.Q8_0)
    got = rtn.q8_0(x)
    np.testing.assert_array_equal(got.numpy(), want)
    np.testing.assert_array_equal(
        rtn.fake(x, "q8_0").numpy(), quants.dequantize(want, GGMLQuantizationType.Q8_0).reshape(x.shape)
    )


def test_fake_formats_and_errors():
    x = gaussian((4, 64), seed=6)
    assert bits_equal(rtn.fake(x, "bf16"), x.float())
    with pytest.raises(ValueError, match="unknown format 'fp6'"):
        rtn.fake(x, "fp6")
    assert set(rtn.FORMATS) == set(rtn.BLOCK)


# IQ4_NL


def test_iq4_nl_blocks_decode_through_gguf():
    x = gaussian((64, 256), seed=9).float()
    x[0, :32] = 0
    blocks = rtn.iq4_nl(x)
    assert blocks.shape == (64, 8 * 18)
    want = quants.dequantize(blocks.numpy(), GGMLQuantizationType.IQ4_NL).reshape(x.shape)
    np.testing.assert_array_equal(rtn.fake(x, "iq4_nl").numpy(), want)


def test_iq4_nl_is_the_research_port_on_the_fixture():
    x = rtn_fixtures.read(DATA, "iq4_nl_in.bin")
    assert bits_equal(rtn.fake(x, "iq4_nl"), rtn_fixtures.read(DATA, "iq4_nl_fake.bin"))


# BFP8_b


def tiles_to_rows(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """A file of 32 × 32 BFP8_b tiles (test/convert/rtn_fixtures.cpp: per tile 64 exponent bytes, then 1024
    sign|magnitude bytes, both in face order: face (tr, tc), its rows 0–15) -> (exponents [R, 2], sm [R, 32]) of the
    row-major [R, 32] matrix of stacked tiles."""
    b = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8).view(-1, 1088)
    e = b[:, :64].reshape(-1, 2, 2, 16).permute(0, 1, 3, 2).reshape(-1, 2)  # [tile, tr, tc, row] -> [tile·32, tc]
    sm = b[:, 64:].reshape(-1, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(-1, 32)
    return e, sm


def _first_difference(got, want, x):
    bad = (got != want).nonzero()
    if len(bad) == 0:
        return None
    r, c = bad[0].tolist()
    return f"{len(bad)} differ; first at [{r}, {c}]: got {got[r, c]:#x}, want {want[r, c]:#x}, x {x[r, c].item()!r}"


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
@pytest.mark.parametrize(("fmt", "fixture"), [("bfp8", "bfp8_host"), ("bfp8tc", "bfp8tc")])
def test_bfp8_equals_the_tt_metal_fixture(fmt, fixture, dtype):
    x = rtn_fixtures.read(DATA, f"inputs_{dtype}.bin")
    if dtype == "bf16":
        x = x.bfloat16()  # exact: the file holds bf16 values
    want_e, want_sm = tiles_to_rows(DATA / f"{fixture}_{dtype}.bin")
    got_e, got_sm = getattr(rtn, fmt)(x)
    assert _first_difference(got_e, want_e, x[:, ::16]) is None
    assert _first_difference(got_sm, want_sm, x) is None
    assert bits_equal(rtn.fake(x, fmt), rtn.decode_bfp8(want_e, want_sm))


def test_bfp8_values_are_exact_in_bf16():
    x = gaussian((64, 256), seed=10).float() * torch.exp2(torch.randint(-30, 30, (64, 1)).float())
    for fmt in ("bfp8", "mxfp4", "mxfp4s"):
        v = rtn.fake(x, fmt)
        assert bits_equal(v, v.bfloat16().float()), fmt


def test_the_host_packer_and_the_device_differ_on_ties():
    """The fixtures tell the two rules apart: the device rounds ties away from zero, the host packer to even."""
    for dtype in ("f32", "bf16"):
        host, device = tiles_to_rows(DATA / f"bfp8_host_{dtype}.bin"), tiles_to_rows(DATA / f"bfp8tc_{dtype}.bin")
        assert torch.equal(host[0], device[0])
        diff = host[1] != device[1]
        assert diff.any() and ((device[1][diff] & 0x7F) == (host[1][diff] & 0x7F) + 1).all()
