# SPDX-License-Identifier: Apache-2.0
"""Qwen's stored transforms as pure functions (QWEN-PACKS spec § Stored transforms, acceptance's RoPE and GR tests),
against HF's RoPE (vendored below) and REF's adjacent-pair RoPE as the second oracle."""

import numpy as np
import pytest
import torch

from ttiom.convert.sources import Checkpoint
from ttiom.qwen4.convert import stored as tf
from ttiom.qwen4.convert import testing
from ttiom.qwen4.convert.rules import RULES, read
from ttiom.ref import model as ref_model

THETA, RD = 1e7, 64


# Vendored from transformers' modeling_qwen4_moe.py (/v/data2/venvs/qwen4-teacher/lib/python3.12/site-packages/
# transformers/models/qwen4_moe/modeling_qwen4_moe.py L1247-1251 rotate_half, L1254-1289 apply_rotary_pos_emb, the
# q-only branch), and the default rope's cos/sin (Qwen4MoeTextRotaryEmbedding: inv_freq, emb = cat(freqs, freqs)).
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, cos, sin):
    rotary_dim = cos.shape[-1]
    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rope = (q_rope * cos) + (rotate_half(q_rope) * sin)
    return torch.cat([q_rope, q_nope], dim=-1)


def hf_cos_sin(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (THETA ** (torch.arange(0, RD, 2, dtype=torch.int64).float() / RD))
    freqs = positions.float()[:, None] * inv_freq[None]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def ref_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """REF's apply_rotary_emb on the last RD dims, adjacent pairs, θ 10⁷, no YaRN."""
    out = []
    for p, row in zip(positions.tolist(), x, strict=True):
        freqs = ref_model.precompute_freqs_cis(RD, p, p + 1, 0, THETA, 1.0, 0, 0)
        out.append(ref_model.apply_rotary_emb(row.view(1, 1, -1), RD, freqs).view(-1))
    return torch.stack(out)


def _close(got: torch.Tensor, want: torch.Tensor, rel: float = 1e-6) -> None:
    scale = want.abs().max().item()
    err = (got - want).abs().max().item()
    assert err <= rel * scale, f"max error {err}, {err / scale:.2e} relative"


@pytest.mark.parametrize("d", [256, 128])
def test_the_rope_permutation_turns_hfs_rope_into_adjacent_pairs_on_the_last_64(d):
    g = torch.Generator().manual_seed(d)
    q, k = torch.randn(64, d, generator=g), torch.randn(64, d, generator=g)
    positions = torch.randint(0, 1 << 20, (64,), generator=g)
    perm = torch.from_numpy(tf.rope_permutation(d, RD))
    cos, sin = hf_cos_sin(positions)
    hq, hk = apply_rotary_pos_emb(q, cos, sin), apply_rotary_pos_emb(k, cos, sin)
    dq, dk = ref_rope(q[:, perm], positions), ref_rope(k[:, perm], positions)
    _close(dq, hq[:, perm])
    _close(dk, hk[:, perm])
    _close((dq * dk).sum(-1), (hq * hk).sum(-1))


def test_the_permuted_norm_weight_gives_the_permuted_rmsnorm_output_exactly():
    g = torch.Generator().manual_seed(3)
    x, w = torch.randn(16, 256, generator=g), torch.randn(256, generator=g)
    perm = torch.from_numpy(tf.rope_permutation(256, RD))

    def rms(v, weight):  # the mean square over sorted squares: the same sum in either element order
        return v * torch.rsqrt(v.pow(2).sort(-1).values.mean(-1, keepdim=True) + 1e-6) * weight

    assert torch.equal(rms(x[:, perm], w[perm]), rms(x, w)[:, perm])


def test_the_permutation_of_the_spec():
    perm = tf.rope_permutation(8, 4)  # d − r = 4 kept dims first, then pairs (0, 2), (1, 3)
    assert perm.tolist() == [4, 5, 6, 7, 0, 2, 1, 3]
    rows = np.arange(32.0)[:, None] * np.ones((1, 3))
    q = tf.permute_heads(rows, 8, 4, block=16)  # [q 8 ‖ gate 8] per head: the gate half untouched
    assert q[:8, 0].tolist() == [4, 5, 6, 7, 0, 2, 1, 3] and q[8:16, 0].tolist() == list(range(8, 16))
    assert q[16:24, 0].tolist() == [20, 21, 22, 23, 16, 18, 17, 19]
    assert np.array_equal(tf.unpermute_heads(q, 8, 4, block=16), rows)


def test_down_inject_gives_the_down_the_inject_at_pitch_32_and_zeros():
    g = torch.Generator().manual_seed(4)
    down, inject = torch.randn(256, 512, generator=g), torch.randn(4, 512, generator=g)
    stored_kn = torch.from_numpy(tf.down_inject(down.numpy(), inject.numpy())).T  # [K, 256 + 128]
    x = torch.randn(8, 512, generator=g)
    y = x @ stored_kn
    assert y.shape == (8, 384)
    _close(y[:, :256], x @ down.T)
    for s in range(4):
        _close(y[:, 256 + 32 * s], x @ inject[s])
    others = [c for c in range(256, 384) if (c - 256) % 32]
    assert torch.equal(y[:, others], torch.zeros(8, len(others)))
    d2, i2 = tf.split_down_inject(tf.down_inject(down.numpy(), inject.numpy()), 4)
    assert np.array_equal(d2, down.numpy()) and np.array_equal(i2, inject.numpy())


def test_conv_taps_is_one_row_per_tap():
    w = np.arange(24.0).reshape(6, 1, 4)
    t = tf.conv_taps(w)
    assert t.shape == (4, 6) and t[2, 5] == w[5, 0, 2]
    assert np.array_equal(tf.conv_weight(t), w)


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen4-mini") / "checkpoint"
    testing.write_mini_checkpoint(d)
    with testing.pinned(d):
        yield RULES.open(Checkpoint(d, RULES.metadata), {})


def _entry(name: str, src):
    inject = name.replace("input_mix_weight_down", "block_inject_weight")
    return type("E", (), {"sources": (name, inject) if inject != name else (name,)})()


def test_the_rules_transform_only_the_rope_inject_and_conv_tensors(mini):
    p = "model.language_model.layers."
    s = testing.DEFAULT_SHAPE
    for name in (
        f"{p}3.self_attn.v_proj.weight",
        f"{p}3.self_attn.o_proj.weight",
        *(f"{p}0.linear_attn.{t}" for t in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight")),
        *(f"{p}0.linear_attn.{t}" for t in ("in_proj_b.weight", "out_proj.weight", "A_log", "dt_bias", "norm.weight")),
        "lm_head.weight",
    ):
        assert RULES.stored(mini, _entry(name, mini)) is None, name
    q = RULES.stored(mini, _entry(f"{p}3.self_attn.q_proj.weight", mini))
    hf = read(mini.checkpoint, f"{p}3.self_attn.q_proj.weight")
    d, r = s.head_dim, s.head_dim // 4
    perm = tf.rope_permutation(d, r)
    for h in range(s.heads):
        assert np.array_equal(q[2 * d * h : 2 * d * h + d], hf[2 * d * h : 2 * d * h + d][perm])
        assert np.array_equal(q[2 * d * h + d : 2 * d * (h + 1)], hf[2 * d * h + d : 2 * d * (h + 1)])  # the gate
    kn = RULES.stored(mini, _entry(f"{p}3.self_attn.indexer.k_layernorm.weight", mini))
    hk = read(mini.checkpoint, f"{p}3.self_attn.indexer.k_layernorm.weight")
    assert np.array_equal(kn, hk[tf.rope_permutation(s.index_head_dim, r)])
