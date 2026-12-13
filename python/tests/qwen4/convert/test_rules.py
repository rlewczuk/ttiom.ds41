# SPDX-License-Identifier: Apache-2.0
"""Qwen's ModelRules: every checkpoint name to one class (the mini checkpoint and the real index), the stored formats
against ../QUANT-FORMATS/findings.md § Answer, with and without --dense-bf16, and the Routed Experts' Coded Pack
plan."""

import collections
import hashlib

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from ttiom import paths
from ttiom.convert import coded, plan, quant, registry, rtn, tiles
from ttiom.convert.plan import Format, Orientation, PlanError
from ttiom.convert.rules import CODED, ENGRAM, EXCLUDED, PACK, PART
from ttiom.convert.sources import Checkpoint
from ttiom.qwen4.convert import testing
from ttiom.qwen4.convert.rules import RULES, weight_class

from ...convert import coded_decode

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


@pytest.fixture(scope="module")
def profile(tmp_path_factory):
    return testing.write_mini_profile(tmp_path_factory.mktemp("qwen4-profile") / "usage-profile.shipped")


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


def _formats(mini, dense_bf16: bool, profile) -> dict[str, tuple[Format, Orientation]]:
    p = plan.make_plan(RULES, mini, dense_bf16=dense_bf16, profile=profile)
    return {e.sources[0]: (e.format, e.orientation) for e in p.pack}


def test_the_stored_formats_are_the_findings_table(mini, profile):
    got = _formats(mini, False, profile)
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


def test_only_the_layers_hyper_connections_get_inject_columns(mini, profile):
    s = testing.DEFAULT_SHAPE
    shapes = {e.name: e.shape for e in plan.make_plan(RULES, mini, profile=profile).pack}
    wide, low = s.hc_count * s.hidden, s.hc_lowrank
    assert shapes["layers.0.attn_hyper_connection.down_inject.weight"] == (1, wide, low + 32 * s.hc_count)
    assert shapes["hyper_connection_mixer.input_mix_weight_down.weight"] == (1, wide, low)


def test_dense_bf16_stores_every_tensor_bf16(mini, profile):
    assert {fmt for fmt, _ in _formats(mini, True, profile).values()} == {BF16}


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


# The Coded Packs' files, quant key and pages (CODED-V2): pages against independent decoders, W and H read with
# safetensors' own loader.


def test_files_list_both_coded_packs_after_the_profile_and_the_statistics_source():
    assert [(f.name, f.role, f.major, f.optional) for f in RULES.files] == [
        ("device-pack.gguf", "device-pack", 3, False),
        ("engram.gguf", "engram", 2, False),
        ("usage-profile.shipped", "usage-profile", RULES.files[2].major, False),
        ("coded-pack.gguf", "coded-pack", 2, False),
        ("coded-pack-bfp8.gguf", "coded-pack-bfp8", 2, True),
    ]
    assert RULES.source_dirs == {"expert-stats": "TTIOM_QWEN4_EXPERT_STATS_DIR"}


@pytest.fixture(scope="module")
def stats_dir(mini, tmp_path_factory):
    return testing.write_expert_stats(tmp_path_factory.mktemp("qwen4-stats") / "expert-stats")


@pytest.fixture(scope="module")
def with_stats(mini, stats_dir):
    return RULES.open(mini.checkpoint, {"expert-stats": stats_dir})


def _entries(src, form):
    return coded.make_plan(RULES, src, "conv", form).entries


def _w(src, entry) -> torch.Tensor:
    """W bf16 [N, K] of the entry from safetensors' loader: gate_up_proj[E]'s halves, down_proj[E]."""
    _, layer, _, _, e, w, _ = entry.name.split(".")
    stacked = "gate_up_proj" if w in ("w1", "w3") else "down_proj"
    name = f"model.language_model.layers.{layer}.mlp.experts.{stacked}"
    t = load_file(src.checkpoint.dir / src.checkpoint.tensors[name].file)[name][int(e)]
    n = entry.shape[0]
    return {"w1": t[:n], "w3": t[n:], "w2": t}[w]


def _h(stats_dir, entry) -> torch.Tensor:
    _, layer, _, _, e, w, _ = entry.name.split(".")
    which = "down" if w == "w2" else "gate_up"
    return load_file(stats_dir / f"layer-{int(layer):02d}.safetensors")[f"experts.{e}.{which}"]


def test_coded_quant_names_the_method_and_the_statistics(with_stats, stats_dir, mini):
    sha = hashlib.sha256((stats_dir / "manifest.json").read_bytes()).hexdigest()
    assert RULES.coded_quant(with_stats, "mxfp4") == f"m2 damp=1.0 stats={sha}"
    assert RULES.coded_quant(with_stats, "bfp8_b") == RULES.coded_quant(mini, "bfp8_b") == "rtn bfp8"


def test_mxfp4_without_statistics_is_refused_naming_the_flag(mini):
    with pytest.raises(PlanError, match="--expert-stats-dir"):
        RULES.coded_quant(mini, "mxfp4")
    entry = _entries(mini, "bfp8_b")[0]
    with pytest.raises(PlanError, match="--expert-stats-dir"):
        list(RULES.expert_pages(mini, entry, "mxfp4", coded.CHUNK_BUDGET))


def test_bfp8_b_pages_are_rtn_bfp8_of_w_in_bands_of_whole_tile_rows(mini):
    for entry in _entries(mini, "bfp8_b"):
        n, k = entry.shape
        w = _w(mini, entry)
        whole = coded.bfp8_pages(w.float().numpy(), entry.name)
        assert whole.shape == (n * k // 1024, 1088)
        row = k // 32 * 1088  # one tile row of pages
        for budget in (row, 1 << 30):
            bands = list(RULES.expert_pages(mini, entry, "bfp8_b", budget))
            assert all(b.nbytes % row == 0 and b.nbytes <= max(budget, row) for b in bands), entry.name
            assert len(bands) == (n // 32 if budget == row else 1)
            assert np.array_equal(np.concatenate(bands), whole), entry.name
        values = tiles.from_tiles(tiles.from_bfp8(whole), (n, k))[0]
        want = rtn.decode_bfp8(*rtn.bfp8(w.float())).reshape(n, k).numpy()
        assert np.array_equal(values.view(np.uint32), want.view(np.uint32)), entry.name


def test_mxfp4_pages_are_m2_of_w_and_the_statistics_bitwise(with_stats, stats_dir, one_thread):
    entries = _entries(with_stats, "mxfp4")
    assert len(entries) == 48
    for entry in entries:
        n, k = entry.shape
        codes, scales = quant.m2(_w(with_stats, entry), _h(stats_dir, entry))
        want = coded_decode.plus_zero(quant.dequant_fp4(codes.numpy(), scales.numpy()))
        row = k // 64 * 1088
        for budget in (row, 1 << 30):
            bands = list(RULES.expert_pages(with_stats, entry, "mxfp4", budget))
            assert all(b.nbytes % row == 0 for b in bands) and len(bands) == (n // 32 if budget == row else 1)
            got = coded_decode.to_values(np.concatenate(bands), n, k)
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), entry.name
