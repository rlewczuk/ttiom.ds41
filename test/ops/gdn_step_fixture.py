# SPDX-License-Identifier: Apache-2.0
"""The fixture oracle of gdn_step: HF's own Gated DeltaNet functions, run in float64 on one step's parts.

The functions between the vendored markers are copied verbatim, decorators removed, from transformers 5.26.0's
/v/data2/venvs/qwen4-teacher/lib/python3.12/site-packages/transformers/models/qwen4_moe/modeling_qwen4_moe.py
(causal_conv1d_update, l2norm, torch_recurrent_gated_delta_rule). The recurrence hard-codes float32; it runs here
with its globals rebound so that torch.float32 is torch.float64 (_Float64Torch), its text unchanged.

One case, "mixed", at Qwen's dims (H_k 16, H_v 32, C 8,192 conv channels) with N = 3 state sets and the parts
(set 2, row 0, 1 row, commit 1), (set 0, rows 3-7, commit 3), (set 1, rows 12-27, commit 16); rows 1-2, 8-11 and
28-31 are in no part. Every set has non-zero conv history; the state of value heads STATE_HEADS starts non-zero and
is stored, the other heads start at S = 0 and their state is not stored. Value head h has decay class h % 3: g = 0,
g in [-1e-3, 0), g in [-5, -1e-3). Inputs are bf16-exact, from numpy's default_rng(SEED).

For each case of cases.json ([{name, key_heads, value_heads, sets, parts: [{set, first_row, rows, commit}],
state_heads}]), little-endian raw files in --output, in gdn_step's logical (row-major) layouts:
  <name>.qkv       float32 [32, C]                    the in-projection rows, q ‖ k ‖ v
  <name>.g         float32 [32, H_v]                  log-space decay
  <name>.beta      float32 [32, H_v]                  β, in (0, 1)
  <name>.conv_w    float32 [4, C]                     tap j multiplies position t - 3 + j
  <name>.history0  float32 [3N, C]                    conv_state before the call
  <name>.state0    float32 [N, len(state_heads), 128, 128]  state before the call, the stored heads
  <name>.out       float64 [32, H_v·128]              expected out; rows in no part 0
  <name>.history   float64 [3N, C]                    expected conv_state after the call
  <name>.state     float64 [N, len(state_heads), 128, 128]  expected state of the stored heads

  gdn_step_fixture.py --output DIR
"""

import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ACT2FN = {"silu": F.silu}  # transformers' SiLUActivation is F.silu

HEAD = 128
ROWS = 32
SEED = 7001
STATE_HEADS = [0, 1, 2, 31]


# fmt: off
# --- vendored from transformers 5.26.0, models/qwen4_moe/modeling_qwen4_moe.py (path above) ---
def causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = out[:, :, -seq_len:]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)

def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6):
    """This function is intended to align with the l2norm implementation in the FLA library."""
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm

def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes linear attention using the gated delta rule, by iterating over each token in the sequence dimension.
    Same args and return value as torch_chunk_gated_delta_rule, except for `chunk_size` because the sequence dim is not
    chunked."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    decay = g  # rename for clarity: argument name must stay "g" to match flash_linear_attention's API

    # Grouped value attention: each query/key head serves num_v_heads // num_k_heads consecutive value heads
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

    # Make sure all tensors are fp32 and reshape them to [batch_size, num_*_heads, seqlen, ...]
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # If enabled, normalize query and key vectors (done once in fp32 for better accuracy)
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    # And always normalize queries by the head dimension
    query = query / (query.shape[-1] ** 0.5)

    # Create the storage for the last recurrent state, which will be updated in place. If a previous state is provided,
    # it is the starting point, otherwise start with a zeroed buffer.
    if initial_state is None:
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=value.dtype, device=value.device)
    else:
        last_recurrent_state = initial_state.to(value)
    core_attn_out = torch.zeros_like(value)

    # Loop over each token and update the recurrent state
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        # Decay the recurrent state
        decay_t = decay[:, :, i].exp()[..., None, None]
        last_recurrent_state = last_recurrent_state * decay_t
        # Update the recurrent state with the current token
        beta_t = beta[:, :, i].unsqueeze(-1)
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        # And use it to compute the attention output for the current token
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    # Discard the final state if not requested
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # Convert back to the original shape [batch_size, sequence_length, num_v_heads, v_head_dim] and dtype
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state
# --- end vendored ---
# fmt: on


class _Float64Torch:
    """torch, except that torch.float32 is torch.float64."""

    float32 = torch.float64

    def __getattr__(self, name):
        return getattr(torch, name)


recurrent_gated_delta_rule_fp64 = types.FunctionType(
    torch_recurrent_gated_delta_rule.__code__,
    {**globals(), "torch": _Float64Torch()},
    "recurrent_gated_delta_rule_fp64",
    torch_recurrent_gated_delta_rule.__defaults__,
)


def bf16(x: np.ndarray) -> np.ndarray:
    """Round float values to the nearest bf16 (ties to even), as float32."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def inputs(key_heads: int, value_heads: int, sets: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = (2 * key_heads + value_heads) * HEAD
    g = np.empty((ROWS, value_heads), np.float64)
    for h in range(value_heads):
        g[:, h] = (0.0, rng.uniform(-1e-3, 0.0, ROWS), rng.uniform(-5.0, -1e-3, ROWS))[h % 3]
    return {
        "qkv": bf16(rng.normal(0.0, 1.0, (ROWS, c))),
        "g": bf16(g),
        "beta": bf16(rng.uniform(0.05, 0.95, (ROWS, value_heads))),
        "conv_w": bf16(rng.uniform(-0.5, 0.5, (4, c))),
        "history0": bf16(rng.normal(0.0, 1.0, (3 * sets, c))),
        "state0": bf16(rng.normal(0.0, 0.1, (sets, len(STATE_HEADS), HEAD, HEAD))),
    }


def t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, np.float64))


def run_part(x: dict[str, np.ndarray], key_heads: int, part: dict, rows: int):
    """HF's conv and recurrence on the part's first `rows` rows: (out [rows, H_v·128], history [3, C], state)."""
    value_heads = x["g"].shape[1]
    s, r0 = part["set"], part["first_row"]
    qkv = t(x["qkv"][r0 : r0 + rows]).T[None]  # [1, C, rows]
    conv_state = t(x["history0"][3 * s : 3 * s + 3]).T[None].contiguous()  # [1, C, 3], in place
    mixed = causal_conv1d_update(qkv, conv_state, t(x["conv_w"]).T.contiguous(), None, "silu").transpose(1, 2)
    kd = key_heads * HEAD
    query, key, value = torch.split(mixed, [kd, kd, value_heads * HEAD], dim=-1)
    state = torch.zeros((1, value_heads, HEAD, HEAD), dtype=torch.float64)
    state[0, STATE_HEADS] = t(x["state0"][s])
    out, state = recurrent_gated_delta_rule_fp64(
        query.reshape(1, rows, key_heads, HEAD),
        key.reshape(1, rows, key_heads, HEAD),
        value.reshape(1, rows, value_heads, HEAD),
        g=t(x["g"][r0 : r0 + rows])[None],
        beta=t(x["beta"][r0 : r0 + rows])[None],
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert out.dtype == torch.float64 and state.dtype == torch.float64
    return out.reshape(rows, value_heads * HEAD).numpy(), conv_state[0].T.numpy(), state[0, STATE_HEADS].numpy()


def expected(x: dict[str, np.ndarray], key_heads: int, parts: list[dict]) -> dict[str, np.ndarray]:
    value_heads = x["g"].shape[1]
    out = np.zeros((ROWS, value_heads * HEAD), np.float64)
    history = x["history0"].astype(np.float64)
    state = x["state0"].astype(np.float64)
    for p in parts:
        out[p["first_row"] : p["first_row"] + p["rows"]] = run_part(x, key_heads, p, p["rows"])[0]
        if p["commit"] > 0:
            _, h, s = run_part(x, key_heads, p, p["commit"])
            history[3 * p["set"] : 3 * p["set"] + 3] = h
            state[p["set"]] = s
    return {"out": out, "history": history, "state": state}


def cases() -> list[dict]:
    return [
        {
            "name": "mixed",
            "key_heads": 16,
            "value_heads": 32,
            "sets": 3,
            "parts": [
                {"set": 2, "first_row": 0, "rows": 1, "commit": 1},
                {"set": 0, "first_row": 3, "rows": 5, "commit": 3},
                {"set": 1, "first_row": 12, "rows": 16, "commit": 16},
            ],
            "state_heads": STATE_HEADS,
        }
    ]


def write(out: Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    meta = cases()
    for c in meta:
        x = inputs(c["key_heads"], c["value_heads"], c["sets"], SEED)
        for name, a in x.items():
            a.astype("<f4").tofile(out / f"{c['name']}.{name}")
        for name, a in expected(x, c["key_heads"], c["parts"]).items():
            a.astype("<f8").tofile(out / f"{c['name']}.{name}")
    (out / "cases.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, required=True)
    write(ap.parse_args(argv).output)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
