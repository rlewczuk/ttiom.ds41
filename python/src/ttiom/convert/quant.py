# SPDX-License-Identifier: Apache-2.0
"""Checkpoint decoders and the expert quantizer M2.

- numpy decoders of the checkpoint's FP8 (E4M3), FP4 (E2M1) and E8M0 bytes to float32, bit-exact with
  ttiom.ref.quant (torch). Each format is a 256-entry table built from its bit layout and applied by indexing.
- `m2(W, H, damp)`, CPU torch: QUANT-METHODS' M2, GPTQ on the MXFP4 grid with block scales fixed first by M1 (per
  32-block the byte among the OCP floor rule's floor, floor + 1, floor - 1 minimizing the diag-H-weighted squared
  error), returning the bytes ttiom.convert.coded.pages takes. A port of the m2 path of QUANT-METHODS' kept code qm.py
  (its path and sha256 in test/data/quant/m2.json) with the same operations in the same order, its batched [E, N, K]
  form run with E = 1: bit-equal to `qm.quantize(W, {"H": H}, "m2", damp)` on the CPU at one torch
  thread (the committed fixture test/data/quant/, python/tests/convert/quant_fixtures.py). The thread count is
  process-wide, so the caller sets it, not m2. `METHOD` is m2's name at its default damping.
"""

import numpy as np
import torch

from ttiom.convert import rtn


def _e4m3_table() -> np.ndarray:
    """Sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is subnormal; 0x7F and 0xFF are NaN."""
    code = np.arange(256)
    sign = np.where(code & 0x80, -1.0, 1.0)
    exp, man = (code >> 3) & 0x0F, code & 0x07
    value = np.where(exp == 0, np.ldexp(man / 8, -6), np.ldexp(1 + man / 8, exp - 7))
    table = (sign * value).astype(np.float32)
    table[[0x7F, 0xFF]] = np.nan
    return table


def _e8m0_table() -> np.ndarray:
    """Byte e is 2^(e - 127), exact in fp32 (e = 0 is the subnormal 2^-127); 0xFF is NaN."""
    return np.append(np.ldexp(1.0, np.arange(255) - 127), np.nan).astype(np.float32)


# convert.py L13-15: E2M1 codes 0-15; code 8 decodes to +0 (plan.md decision 1).
_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)

E4M3 = _e4m3_table()
E8M0 = _e8m0_table()
FP4 = np.stack([_E2M1[np.arange(256) & 0x0F], _E2M1[np.arange(256) >> 4]], axis=-1)  # [byte] -> (low, high nibble)


def _bytes(x: np.ndarray) -> np.ndarray:
    if x.dtype not in (np.uint8, np.int8):
        raise TypeError(f"expected uint8 or int8 codes, got {x.dtype}")
    return x.view(np.uint8)


def e4m3_to_f32(x: np.ndarray) -> np.ndarray:
    return E4M3[_bytes(x)]


def e8m0_to_f32(x: np.ndarray) -> np.ndarray:
    return E8M0[_bytes(x)]


def fp4_to_f32(x: np.ndarray) -> np.ndarray:
    """[..., K/2] packed bytes -> [..., K], low nibble first."""
    b = _bytes(x)
    return FP4[b].reshape(*b.shape[:-1], -1)


def _expand_scale(scale: np.ndarray, shape: tuple[int, ...], block: tuple[int, int]) -> np.ndarray:
    """E8M0 block scales [..., ceil(R/br), ceil(C/bc)] as fp32 [..., R, C], the partial last blocks cropped."""
    (br, bc), (r, c) = block, shape[-2:]
    want = (*shape[:-2], -(-r // br), -(-c // bc))
    s = e8m0_to_f32(scale)
    if s.shape != want:
        raise ValueError(f"scale shape {s.shape} does not match {shape} in blocks of {block}: expected {want}")
    return s.repeat(br, axis=-2).repeat(bc, axis=-1)[..., :r, :c]


def dequant_fp8(w: np.ndarray, scale: np.ndarray, block: tuple[int, int] = (32, 32)) -> np.ndarray:
    """w [..., R, C] E4M3 times its E8M0 scale per block [..., ceil(R/br), ceil(C/bc)] -> fp32 [..., R, C]."""
    v = e4m3_to_f32(w)
    return v * _expand_scale(scale, v.shape, block)


def dequant_fp4(w: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """w [..., R, C/2] packed E2M1 times its E8M0 scale per 32 along C [..., R, C/32] -> fp32 [..., R, C]."""
    v = fp4_to_f32(w)
    return v * _expand_scale(scale[..., None, :], v[..., None, :].shape, (1, 32))[..., 0, :]


# M2: GPTQ on the MXFP4 grid with M1's scale bytes (qm.py's m2 path; the private helpers keep its batched form)

METHOD = "m2 damp=1.0"


def _floor_bytes(W: torch.Tensor) -> torch.Tensor:
    """The OCP floor rule's scale bytes [..., N, K/32] (rtn.mxfp4's), all-zero blocks S_MIN."""
    xb = W.float().unflatten(-1, (-1, 32))
    amax = xb.abs().amax(-1)
    e = (amax.view(torch.int32) >> 23) & 0xFF
    return torch.where(amax > 0, e - 2, torch.full_like(e, rtn.S_MIN)).clamp(rtn.S_MIN, rtn.S_MAX)


def _m1_bytes(W: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Per 32-block the scale byte among floor + c minimizing sum v_j (w_j - q_j)^2, each clamped to S_MIN..S_MAX;
    candidates in the order floor, floor + 1, floor - 1, and only a strictly lower error replaces (ties keep the
    earlier one)."""
    xb = W.float().unflatten(-1, (-1, 32))
    vb = v.float().unflatten(-1, (-1, 32)).unsqueeze(-3)  # [..., 1, K/32, 32]
    f = _floor_bytes(W)
    best_b, best_e = None, None
    for c in (0, 1, -1):
        b = (f + c).clamp(rtn.S_MIN, rtn.S_MAX)
        q = rtn._mx_values(xb, b)[1]
        err = (vb * (q - xb) ** 2).sum(-1)
        if best_b is None:
            best_b, best_e = b, err
        else:
            better = err < best_e
            best_b, best_e = torch.where(better, b, best_b), torch.where(better, err, best_e)
    return best_b


def _encode(Q: torch.Tensor, byte: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bytes of on-grid values Q [..., N, K] with scale bytes [..., N, K/32]. Q is on the grid, so its RTN codes give
    Q back: checked, a value off the grid raises."""
    codes, scales = rtn.mxfp4(Q, scales=byte.to(torch.uint8))
    back = rtn.decode_mxfp4(codes, scales).view(Q.shape)
    if not torch.equal(back, Q.float()):
        raise ValueError(f"m2: values off the grid ({(back != Q.float()).sum().item()} differ)")
    return codes, scales


def _q_col(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Round w [..., N] to the E2M1 grid of scales s [..., N] (fp32 powers of two): nearest, ties to even code."""
    a = w.abs() / s
    idx = rtn._e2m1_index(a)
    return torch.copysign(rtn._E2M1.to(w.device)[idx] * s, w)


def _gptq(W: torch.Tensor, H: torch.Tensor, byte: torch.Tensor, damp: float, block: int = 128) -> torch.Tensor:
    """GPTQ's on-grid values fp32 [E, N, K] of W [E, N, K] with Hessians H [E, K, K] and fixed scale bytes
    [E, N, K/32]; columns in natural order, lazy blocks of `block`."""
    W = W.float().clone()
    E, N, K = W.shape
    H = H.float().clone()
    d = H.diagonal(dim1=-2, dim2=-1)
    # dead columns (H_jj <= 0) take the mean of the live diagonal (qm.py's code; its gptq docstring says H_jj = 1)
    dead = d <= 0
    live_mean = (d * ~dead).sum(-1) / (~dead).sum(-1).clamp(min=1)  # [E]
    d.copy_(torch.where(dead, live_mean[:, None].expand_as(d), d))
    lam = damp * d.mean(-1)  # [E]
    d += lam[:, None]
    for tries in range(6):
        L, info = torch.linalg.cholesky_ex(H)
        if not bool((info != 0).any()):
            break
        bad = info != 0
        H.diagonal(dim1=-2, dim2=-1)[bad] += (lam[bad] * 10**tries)[:, None]
    else:
        raise RuntimeError("m2: Hessian not positive definite after damping")
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True)  # [E, K, K]
    S = rtn._pow2(byte.int() - 127).repeat_interleave(32, -1)  # [E, N, K]
    Q = torch.empty_like(W)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, :, i1:i2].clone()
        Err = torch.empty_like(W1)
        U1 = U[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, :, i]
            q = _q_col(w, S[:, :, i1 + i])
            Q[:, :, i1 + i] = q
            err = (w - q) / U1[:, i, i][:, None]
            W1[:, :, i:] -= err[:, :, None] * U1[:, None, i, i:]
            Err[:, :, i] = err
        if i2 < K:
            W[:, :, i2:] -= torch.bmm(Err, U[:, i1:i2, i2:])
    return Q


def m2(W: torch.Tensor, H: torch.Tensor, damp: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """W bf16 or fp32 [N, K] (K a multiple of 32), H fp32 [K, K] (X^T X / n of W's input) -> (E2M1 codes uint8
    [N, K/2], element 2j in the low nibble of byte j; E8M0 scale bytes uint8 [N, K/32] in 3..252), torch tensors on
    the inputs' device: coded.pages' input after .numpy(). Computes in fp32; damping adds damp × mean diag H to the
    diagonal (more on a failed Cholesky, then RuntimeError)."""
    if W.dim() != 2 or not W.is_floating_point():
        raise ValueError(f"m2: W {list(W.shape)} {W.dtype}: a 2-D floating [N, K] needed")
    K = W.shape[1]
    if K % 32:
        raise ValueError(f"m2: W {list(W.shape)}: K = {K} is no multiple of 32")
    if H.shape != (K, K) or not H.is_floating_point():
        raise ValueError(f"m2: H {list(H.shape)} {H.dtype} for W {list(W.shape)}: a floating [{K}, {K}] needed")
    if not bool(torch.isfinite(W).all()) or not bool(torch.isfinite(H).all()):
        raise ValueError(f"m2: W {list(W.shape)} or H {list(H.shape)} has non-finite values")
    W, H = W.unsqueeze(0), H.unsqueeze(0)  # qm.quantize's batched form, E = 1
    byte = _m1_bytes(W, H.diagonal(dim1=-2, dim2=-1))
    codes, scales = _encode(_gptq(W, H, byte, damp), byte)
    return codes[0], scales[0]
