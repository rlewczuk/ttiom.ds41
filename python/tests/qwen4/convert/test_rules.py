# SPDX-License-Identifier: Apache-2.0
"""Qwen's ModelRules: every checkpoint name to one class (the mini checkpoint and the real index), the stored formats
against ../QUANT-FORMATS/findings.md § Answer, with and without --dense-bf16, and the Routed Experts' Coded Pack
plan."""

import collections

import pytest

from ttiom import paths
from ttiom.convert import plan, registry
from ttiom.convert.plan import Format, Orientation, PlanError
from ttiom.convert.rules import CODED, ENGRAM, EXCLUDED, PACK, PART
from ttiom.convert.sources import Checkpoint
from ttiom.qwen4.convert import testing
from ttiom.qwen4.convert.rules import RULES, weight_class

BF16, BFP8_B = Format.bf16, Format.bfp8_b

# The real checkpoint's index per class (counted from docs/architecture.md § 11.1's tensors: 40 layers, 30 GDN, 10 QSA,
# 2 hyper-connections a layer, the Engram layer's 3 norms and 128 shards + 3 constants; 333 vision and 31 MTP tensors).
REAL_COUNTS = {
    **dict.fromkeys(("qsa_q", "qsa_k", "qsa_v", "qsa_o", "indexer_qk"), 10),
    **dict.fromkeys(("gdn_qkv", "gdn_z", "gdn_a", "gdn_b", "gdn_out", "A_log", "dt_bias"), 30),
    **dict.fromkeys(("shared_gate", "shared_up", "shared_down", "shared_expert_gate", "router"), 40),
    "conv1d": 31,
    "hc_mix_down": 81,
    "hc_mix_up": 81,
    "hc_block_inject": 80,
    "norm": 154,
    **dict.fromkeys(("engram_key", "engram_value", "lm_head", "embed"), 1),
    "expert": 80,
    "engram": 131,
    "excluded": 364,
}

# ../QUANT-FORMATS/findings.md § Answer: bf16 by the decision rule, the rest of the dense 2-D classes BFP8_b
FINDINGS_BF16 = {"qsa_o", "gdn_qkv", "gdn_out", "hc_mix_down"}
FINDINGS_BFP8 = {
    *("qsa_q", "qsa_k", "qsa_v", "indexer_qk", "gdn_z", "shared_gate", "shared_up", "shared_down", "hc_mix_up"),
    *("engram_key", "engram_value", "lm_head"),
}


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen4-mini") / "checkpoint"
    testing.write_mini_checkpoint(d)
    with testing.pinned(d):
        yield RULES.open(Checkpoint(d, RULES.metadata), {})


def test_qwen4_moe_is_registered():
    assert registry.by_model_type("qwen4_moe") is RULES
    assert registry.by_manifest_name("Qwen4-35B-A3B") is RULES


def test_every_mini_tensor_has_one_class(mini):
    counts = collections.Counter(weight_class(n) for n in mini.checkpoint.tensors)
    s = testing.DEFAULT_SHAPE
    gdn, qsa = 3 * s.layers // 4, s.layers // 4
    assert counts["gdn_qkv"] == gdn and counts["qsa_q"] == qsa and counts["hc_block_inject"] == 2 * s.layers
    assert counts["hc_mix_down"] == 2 * s.layers + 1 and counts["expert"] == 2 * s.layers
    assert counts["engram"] == s.engram_shards + 3 and counts["excluded"] == 7
    kinds = collections.Counter(RULES.classify(mini, n).kind for n in mini.checkpoint.tensors)
    assert kinds[CODED] == 2 * s.layers and kinds[ENGRAM] == s.engram_shards + 3 and kinds[EXCLUDED] == 7
    assert kinds[PART] == 2 * s.layers
    assert kinds[PACK] == len(mini.checkpoint.tensors) - sum(kinds[k] for k in (CODED, ENGRAM, EXCLUDED, PART))


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_every_name_of_the_real_index_has_one_class():
    """RULES.classify, the build's, on the real checkpoint (headers only): its kinds, and the class names it derives
    them from."""
    src = RULES.open(Checkpoint(paths.require("TTIOM_QWEN4_CHECKPOINT_DIR"), RULES.metadata), {})
    names = list(src.checkpoint.tensors)
    assert len(names) == 1466
    kinds = {n: RULES.classify(src, n).kind for n in names}
    assert dict(collections.Counter(weight_class(n) for n in names)) == REAL_COUNTS
    want = {"expert": CODED, "engram": ENGRAM, "excluded": EXCLUDED, "hc_block_inject": PART}
    assert all(kinds[n] == want.get(weight_class(n), PACK) for n in names)
    assert all(kinds[n] == EXCLUDED for n in names if n.startswith(("mtp.", "model.visual.")))


def test_an_unknown_name_raises_naming_it(mini):
    with pytest.raises(PlanError, match=r"model\.language_model\.layers\.0\.mlp\.nope\.weight: no Device Pack class"):
        RULES.classify(mini, "model.language_model.layers.0.mlp.nope.weight")
    with pytest.raises(PlanError, match="layer 9, but the config has num_hidden_layers 4"):
        RULES.classify(mini, "model.language_model.layers.9.mlp.gate.weight")


def _formats(mini, dense_bf16: bool) -> dict[str, tuple[Format, Orientation]]:
    p = plan.make_plan(RULES, mini, dense_bf16=dense_bf16)
    return {e.sources[0]: (e.format, e.orientation) for e in p.pack}


def test_the_stored_formats_are_the_findings_table(mini):
    got = _formats(mini, False)
    assert len(got) == 91  # 20 per layer (11 shared by both kinds, 9 GDN or QSA), 6 Engram, the 5 of the tail
    for name, (fmt, orientation) in got.items():
        cls = weight_class(name)
        want = BFP8_B if cls in FINDINGS_BFP8 else BF16
        assert fmt == want, (name, cls)
        dense = cls in FINDINGS_BF16 | FINDINGS_BFP8 | {"router", "shared_expert_gate", "gdn_a", "gdn_b"}
        assert orientation == (Orientation.kn if dense else Orientation.nk), name
    # down_inject: the finer of hc_mix_down (bf16) and hc_block_inject
    inject = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
    assert got[inject][0] == BF16


def test_only_the_layers_hyper_connections_get_inject_columns(mini):
    s = testing.DEFAULT_SHAPE
    shapes = {e.name: e.shape for e in plan.make_plan(RULES, mini).pack}
    wide, low = s.hc_count * s.hidden, s.hc_lowrank
    assert shapes["layers.0.attn_hyper_connection.down_inject.weight"] == (1, wide, low + 32 * s.hc_count)
    assert shapes["hyper_connection_mixer.input_mix_weight_down.weight"] == (1, wide, low)


def test_dense_bf16_stores_every_tensor_bf16(mini):
    assert {fmt for fmt, _ in _formats(mini, True).values()} == {BF16}


def test_the_expert_plan_names_shapes_and_sources(mini):
    s = testing.DEFAULT_SHAPE
    specs = RULES.coded_tensors(mini)
    assert len(specs) == 3 * s.layers * s.experts
    w1, w3, w2 = specs[3 * (s.experts + 2) : 3 * (s.experts + 2) + 3]  # layer 1, expert 2
    p = "model.language_model.layers.1.mlp.experts."
    i, h = s.intermediate, s.hidden
    assert (w1["name"], w1["shape"], w1["sources"]) == (
        "layers.1.ffn.experts.2.w1.weight",
        (i, h),
        (f"{p}gate_up_proj[2,0:{i}]",),
    )
    assert (w3["name"], w3["shape"], w3["sources"]) == (
        "layers.1.ffn.experts.2.w3.weight",
        (i, h),
        (f"{p}gate_up_proj[2,{i}:{2 * i}]",),
    )
    assert (w2["name"], w2["shape"], w2["sources"]) == (
        "layers.1.ffn.experts.2.w2.weight",
        (h, i),
        (f"{p}down_proj[2]",),
    )
    assert w1["source_file"] == mini.checkpoint.files.index("model-00002-of-00002.safetensors")


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_real_expert_shapes():
    d = paths.require("TTIOM_QWEN4_CHECKPOINT_DIR")
    src = RULES.open(Checkpoint(d, RULES.metadata), {})
    w1, w3, w2 = RULES.coded_tensors(src)[:3]
    assert [w1["shape"], w3["shape"], w2["shape"]] == [(512, 2048), (512, 2048), (2048, 512)]
    assert w3["sources"] == ("model.language_model.layers.0.mlp.experts.gate_up_proj[0,512:1024]",)
