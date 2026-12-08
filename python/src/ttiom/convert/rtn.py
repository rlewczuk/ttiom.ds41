# SPDX-License-Identifier: Apache-2.0
"""Round-to-nearest (RTN) codecs of the Qwen formats, torch only (CPU and CUDA alike: the bit work is integer).

Every encoder blocks along the last dim, which must be a multiple of the format's block, and returns the stored form;
its decoder gives fp32 values; `fake(x, fmt)` is encode then decode, fp32 in x's shape. docs/REFDATA.md § Qwen
Teacher lists the formats and their oracles; the Qwen Teacher's fake quantization and the Qwen converters use these.
"""

import torch

from ttiom.ref import rounding

FORMATS = ("bf16", "mxfp4", "mxfp4s", "bfp8", "bfp8tc", "e4m3", "q8_0", "iq4_nl")
BLOCK = {"bf16": 1, "mxfp4": 32, "mxfp4s": 32, "bfp8": 16, "bfp8tc": 16, "e4m3": 32, "q8_0": 32, "iq4_nl": 32}

# ttiom.convert.coded.S_MIN, S_MAX (coded imports gguf, which the Teacher's venv need not have): the scale bytes the
# Coded Form's decode is exact for.
S_MIN, S_MAX = 3, 252

_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
_E2M1_MIDS = (_E2M1[1:] + _E2M1[:-1]) / 2
# gguf-py / llama.cpp kvalues_iq4nl
_IQ4NL = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=torch.float32)
_IQ4NL_MIDS = (_IQ4NL[1:] + _IQ4NL[:-1]) / 2


def _blocks(x: torch.Tensor, block: int, what: str) -> torch.Tensor:
    """x [..., K] -> fp32 [..., K / block, block]."""
    if not x.is_floating_point():
        raise TypeError(f"{what}: a floating input needed, not {x.dtype}")
    if x.dim() == 0 or x.shape[-1] % block:
        raise ValueError(f"{what}: shape {list(x.shape)}: the last dim is no multiple of the block {block}")
    return x.float().unflatten(-1, (-1, block))


def _pow2(e: torch.Tensor) -> torch.Tensor:
    """2^e as fp32 for integer e in -126 … 127, exact."""
    return ((e.int() + 127) << 23).view(torch.float32)


def _like(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return t.to(x.device)


# MXFP4: E2M1 codes [..., K/2] (element 2j in the low nibble of byte j) + E8M0 scale bytes [..., K/32]


def _e2m1_index(a: torch.Tensor) -> torch.Tensor:
    """|value| -> E2M1 magnitude code 0-7, round to nearest, ties to the even code, saturating at 6."""
    mids = _like(_E2M1_MIDS, a)
    idx = torch.bucketize(a, mids, right=True)  # a tie goes up
    tie = (idx > 0) & (a == mids[(idx - 1).clamp(min=0)]) & ((idx - 1) % 2 == 0)
    return torch.where(tie, idx - 1, idx)


def _mx_values(xb: torch.Tensor, byte: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(magnitude codes, fake values) of fp32 blocks xb [..., 32] with scale bytes [...]."""
    scale = _pow2(byte - 127).unsqueeze(-1)
    idx = _e2m1_index(xb.abs() * _pow2(127 - byte).unsqueeze(-1))
    return idx, torch.copysign(_like(_E2M1, xb)[idx] * scale, xb)


def mxfp4(
    x: torch.Tensor, search: bool = False, scales: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """(codes uint8 [..., K/2], scale bytes uint8 [..., K/32]) of x [..., K]. The OCP floor rule: scale
    2^(⌊log2 amax⌋ − 2), saturating at 6·scale, E2M1 round to nearest even; an all-zero block takes S_MIN. `search`
    (mxfp4s) keeps per block the lower-SSE of that scale and the next one up (the floor one on a tie). Explicit
    `scales` replace the rule. A scale byte outside S_MIN … S_MAX raises."""
    xb = _blocks(x, 32, "mxfp4")
    if scales is None:
        e = (xb.abs().amax(-1).view(torch.int32) >> 23) & 0xFF  # amax's biased exponent: ⌊log2 amax⌋ + 127
        byte = torch.where(xb.abs().amax(-1) > 0, e - 2, torch.full_like(e, S_MIN))
    else:
        if scales.shape != xb.shape[:-1]:
            raise ValueError(f"mxfp4: scales {list(scales.shape)} for x {list(x.shape)}: need {list(xb.shape[:-1])}")
        byte = scales.to(xb.device).int()
    lo, hi = int(byte.min()), int(byte.max())
    if lo < S_MIN or hi > S_MAX:
        raise ValueError(f"mxfp4: x {list(x.shape)}: scale bytes {lo}..{hi}, outside {S_MIN}..{S_MAX}")
    idx, q = _mx_values(xb, byte)
    if search and scales is None:
        up = (byte + 1).clamp(max=S_MAX)
        idx2, q2 = _mx_values(xb, up)
        better = ((q2 - xb) ** 2).sum(-1) < ((q - xb) ** 2).sum(-1)
        byte = torch.where(better, up, byte)
        idx = torch.where(better.unsqueeze(-1), idx2, idx)
    code = (idx | ((xb < 0) & (idx > 0)).long() << 3).to(torch.uint8).flatten(-2)
    codes = code[..., 0::2] | (code[..., 1::2] << 4)
    return codes, byte.to(torch.uint8)


def decode_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2).long()
    mag = _like(_E2M1, codes)[nib & 7]
    v = torch.where(nib >= 8, -mag, mag).unflatten(-1, (-1, 32))
    return (v * _pow2(scales.int() - 127).unsqueeze(-1)).flatten(-2)


# BFP8_b: exponent bytes [..., K/16] + sign|magnitude bytes [..., K]


def _bfp8(x: torch.Tensor, what: str, ties_up: bool) -> tuple[torch.Tensor, torch.Tensor]:
    bits = _blocks(x, 16, what).view(torch.int32)
    e = (bits >> 23) & 0xFF
    shared = e.amax(-1, keepdim=True)
    m = torch.where(e > 0, (bits & 0x7FFFFF) | 0x800000, torch.zeros_like(bits))
    m = m >> (shared - e).clamp(max=31)
    rest, m = m & 0x1FFFF, m >> 17
    up = (rest >= 0x10000) if ties_up else (rest > 0x10000) | ((rest == 0x10000) & (m & 1 == 1))
    m = (m + up.int()).clamp(max=127)
    sign = ((bits < 0) & (m > 0)).int() << 7
    return shared.squeeze(-1).to(torch.uint8), (sign | m).to(torch.uint8).flatten(-2)


def bfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(shared exponents uint8 [..., K/16], sign|magnitude uint8 [..., K]) by tt-metal's host packer,
    convert_u32_to_bfp<Bfp8_b, false> (blockfloat_common.cpp): the shared exponent is the largest biased fp32
    exponent of the 16; each value's 24-bit mantissa (hidden 1 added; 0 for a zero or denormal) is shifted right by
    the exponent difference (the shifted-out bits are dropped), then rounded to 7 bits, ties to even on what is left,
    clamped at 127. A zero magnitude drops the sign."""
    return _bfp8(x, "bfp8", ties_up=False)


def bfp8tc(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """As bfp8, but ties round up in magnitude (half away from zero): the device's ttnn::typecast to BFLOAT8_B from
    a FLOAT32 or BFLOAT16 tile, bit-exact on test/data/rtn's fixtures (DeepSeek's KV path,
    src/models/deepseek/dense/kv_io.cpp)."""
    return _bfp8(x, "bfp8tc", ties_up=True)


def decode_bfp8(exponents: torch.Tensor, sm: torch.Tensor) -> torch.Tensor:
    """magnitude · 2^(shared − 133), signed."""
    v = (sm & 0x7F).float() * 2.0**-6
    v = torch.where(sm >= 0x80, -v, v).unflatten(-1, (-1, 16))
    e = exponents.int().clamp(min=1)  # a zero exponent has only zero magnitudes
    return (v * _pow2(e - 127).unsqueeze(-1)).flatten(-2)


# E4M3 + E8M0 per 32: DeepSeek's Engram row format (ttiom.ref.rounding.fp8_e8m0)


def e4m3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E4M3 codes uint8 [..., K], E8M0 scale bytes uint8 [..., K/32]) of x by rounding.fp8_e8m0, which takes bf16:
    other dtypes are rounded to bf16 first."""
    _blocks(x, 32, "e4m3")
    _, s, code = rounding.fp8_e8m0(x.bfloat16())
    return code, ((s.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def decode_e4m3(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    v = codes.view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
    return (v * _pow2(scales.int() - 127).unsqueeze(-1)).flatten(-2)


# GGUF blocks: Q8_0 (fp16 d, 32 int8) and IQ4_NL (fp16 d, 16 bytes of nibbles), [..., K/32 · block bytes]


def _gguf(d: torch.Tensor, qs: torch.Tensor) -> torch.Tensor:
    """fp16 d [..., n] and code bytes [..., n, b] -> uint8 [..., n · (2 + b)]."""
    return torch.cat([d.half().unsqueeze(-1).view(torch.uint8), qs], dim=-1).flatten(-2)


def _gguf_split(blocks: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    if blocks.shape[-1] % (2 + b):
        raise ValueError(f"GGUF blocks {list(blocks.shape)}: the last dim is no multiple of {2 + b}")
    blk = blocks.unflatten(-1, (-1, 2 + b))
    d = blk[..., :2].contiguous().view(torch.float16).squeeze(-1).float()
    return d, blk[..., 2:]


def q8_0(x: torch.Tensor) -> torch.Tensor:
    """gguf-py's Q8_0: d = amax/127, q = round half away from zero(x · (1/d)), d stored fp16."""
    xb = _blocks(x, 32, "q8_0")
    d = xb.abs().amax(-1, keepdim=True) / 127
    inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
    y = xb * inv
    a = y.abs()  # gguf-py's np_roundf, op for op
    q = torch.sign(y) * (torch.floor(a) + torch.floor(2 * (a - torch.floor(a))))
    return _gguf(d.squeeze(-1), q.to(torch.int8).view(torch.uint8))


def decode_q8_0(blocks: torch.Tensor) -> torch.Tensor:
    d, qs = _gguf_split(blocks, 32)
    return (qs.view(torch.int8).float() * d.unsqueeze(-1)).flatten(-2)


def iq4_nl(x: torch.Tensor, ntry: int = 7) -> torch.Tensor:
    """IQ4_NL without imatrix as /v/data2/tmp/qwen4-quant-err/quant_err.py `iq4_nl` ports llama.cpp's
    quantize_row_iq4_nl_impl: unweighted, scale candidates (itry + kvalues[0]) / max for itry in −ntry … ntry, each
    with its least-squares d rounded to fp16, the lowest-SSE kept (the first on a tie); an all-zero block is d 0."""
    xb = _blocks(x, 32, "iq4_nl")
    kv, mids = _like(_IQ4NL, xb), _like(_IQ4NL_MIDS, xb)
    mx = torch.gather(xb, -1, xb.abs().argmax(-1, keepdim=True))
    safe = torch.where(mx != 0, mx, torch.ones_like(mx))
    best_l = best_d = best_err = None
    for itry in range(-ntry, ntry + 1):
        lv = torch.bucketize(xb * ((itry + kv[0]) / safe), mids)
        g = kv[lv]
        d = ((g * xb).sum(-1, keepdim=True) / (g * g).sum(-1, keepdim=True).clamp(min=1e-30)).half().float()
        err = ((g * d - xb) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_l, best_d, best_err = lv, d, err
        else:
            m = err < best_err
            best_l, best_d, best_err = (
                torch.where(m, lv, best_l),
                torch.where(m, d, best_d),
                torch.where(m, err, best_err),
            )
    best_d = torch.where(mx != 0, best_d, torch.zeros_like(best_d))
    lv = best_l.to(torch.uint8)
    return _gguf(best_d.squeeze(-1), lv[..., :16] | (lv[..., 16:] << 4))


def decode_iq4_nl(blocks: torch.Tensor) -> torch.Tensor:
    d, qs = _gguf_split(blocks, 16)
    lv = torch.cat([qs & 0xF, qs >> 4], dim=-1).long()
    return (_like(_IQ4NL, blocks)[lv] * d.unsqueeze(-1)).flatten(-2)


def fake(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """x encoded in `fmt` and decoded: fp32 in x's shape (bf16: x as fp32)."""
    if fmt == "bf16":
        return x.float()
    if fmt in ("mxfp4", "mxfp4s"):
        return decode_mxfp4(*mxfp4(x, search=fmt == "mxfp4s")).view(x.shape)
    if fmt == "bfp8":
        return decode_bfp8(*bfp8(x)).view(x.shape)
    if fmt == "bfp8tc":
        return decode_bfp8(*bfp8tc(x)).view(x.shape)
    if fmt == "e4m3":
        return decode_e4m3(*e4m3(x)).view(x.shape)
    if fmt == "q8_0":
        return decode_q8_0(q8_0(x)).view(x.shape)
    if fmt == "iq4_nl":
        return decode_iq4_nl(iq4_nl(x)).view(x.shape)
    raise ValueError(f"unknown format {fmt!r}: {', '.join(FORMATS)}")
