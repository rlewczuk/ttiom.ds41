# SPDX-License-Identifier: Apache-2.0
"""Fake quantization on the tiny_q checkpoint (CPU): classes, the quant spec, the weight transform at configure and at
each stream-in, the cache's K/V and index keys, the Engram rows."""

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import quant
from ttiom_qwen4_teacher.quant import ACTIVATION_CLASSES, ALIASES, NEVER, WEIGHT_CLASSES, QuantError

from ttiom.convert import rtn  # isort: skip

QUANT_FORMATS = [f for f in rtn.FORMATS if f != "bf16"]


def _expert_weights(teacher, ids, chunk):
    """{param name: [the values each Experts module computes with, per stream-in]}, captured after the Teacher's
    stream-in."""
    seen = {}
    handles = []
    for mname, m in teacher.model.named_modules():
        if isinstance(m, M.Qwen4MoeTextExperts):

            def capture(module, args, mname=mname):
                for attr in ("gate_up_proj", "down_proj"):
                    seen.setdefault(f"{mname}.{attr}", []).append(getattr(module, attr).detach().clone())

            handles.append(m.register_forward_pre_hook(capture))
    try:
        for _ in teacher.forward(ids, chunk=chunk):
            pass
    finally:
        for h in handles:
            h.remove()
    return seen


def _want(w: torch.Tensor, cls, c: str, fmt: str) -> torch.Tensor:
    """The pristine bf16 w with class c in fmt: the expected fp32 values."""
    if isinstance(cls, tuple):
        half = w.shape[-2] // 2
        return torch.cat([_want(w[..., :half, :], cls[0], c, fmt), _want(w[..., half:, :], cls[1], c, fmt)], dim=-2)
    return rtn.fake(w, fmt) if cls == c else w.float()


def test_every_parameter_has_exactly_one_class(teacher_q):
    classes = quant.classify(teacher_q.model)
    names = [n for n, _ in teacher_q.model.named_parameters()]
    assert sorted(classes) == sorted(names)
    used = set()
    for name, p in teacher_q.model.named_parameters():
        cls = classes[name]
        parts = cls if isinstance(cls, tuple) else (cls,)
        used.update(parts)
        if cls in NEVER:
            assert p.dim() == 1 or cls == "conv1d", name
        else:
            assert p.dim() in (2, 3) and all(c in (*WEIGHT_CLASSES, "engram") for c in parts), name
    assert set(WEIGHT_CLASSES) | {"engram"} <= used
    assert used <= set(WEIGHT_CLASSES) | {"engram"} | set(NEVER)


@pytest.mark.parametrize("fmt", QUANT_FORMATS)
def test_each_weight_class_changes_exactly_its_tensors(teacher_q, make_ids, fmt, monkeypatch):
    """Resident tensors after configure, Routed Experts at each of two stream-ins per layer; the transform in slices
    of 1,000 elements (one row where a row is longer), so slicing is shown to leave the values unchanged."""
    monkeypatch.setattr(quant, "SLICE_ELEMENTS", 1000)
    classes = teacher_q._classes
    ids = make_ids(8)
    for c in WEIGHT_CLASSES:
        teacher_q.configure(quant=f"{c}={fmt}")
        for name, p in teacher_q._resident.items():
            assert torch.equal(p.data, _want(teacher_q._pristine[name], classes[name], c, fmt)), (c, name)
        streamed = _expert_weights(teacher_q, ids, chunk=4)
        assert streamed and all(len(v) == 2 for v in streamed.values())
        for name, values in streamed.items():
            want = _want(teacher_q._pristine[name], classes[name], c, fmt)
            assert all(torch.equal(v, want) for v in values), (c, name)
        changed = any(not torch.equal(v[0], teacher_q._pristine[n].float()) for n, v in streamed.items())
        assert changed == c.startswith("expert_"), c
    teacher_q.configure()


def test_aliases_order_and_errors():
    assert quant.parse("experts=mxfp4s") == dict.fromkeys(("expert_gate", "expert_up", "expert_down"), "mxfp4s")
    dense = quant.parse("dense=bfp8,lm_head=bf16,kv=bfp8tc")
    assert set(dense) == set(ALIASES["dense"]) | {"kv"} and len(ALIASES["dense"]) == 16
    assert dense["lm_head"] == "bf16" and dense["qsa_q"] == dense["shared_down"] == dense["engram_key"] == "bfp8"
    assert quant.parse("lm_head=bf16,dense=bfp8")["lm_head"] == "bfp8"
    assert quant.parse("shared=q8_0,engram_proj=iq4_nl") == dict.fromkeys(ALIASES["shared"], "q8_0") | dict.fromkeys(
        ("engram_key", "engram_value"), "iq4_nl"
    )
    resolved = quant.resolve(quant.parse("engram=e4m3"))
    assert set(resolved) == set(WEIGHT_CLASSES) | set(ACTIVATION_CLASSES) and resolved["engram"] == "e4m3"
    with pytest.raises(QuantError, match="unknown quant class 'expert'"):
        quant.parse("expert=bfp8")
    with pytest.raises(QuantError, match="unknown quant format 'bfp4'"):
        quant.parse("dense=bfp4")
    with pytest.raises(QuantError, match="CLASS=FORMAT"):
        quant.parse("dense")


def test_a_tensor_changed_by_the_spec_and_the_transform_raises(teacher_q):
    teacher_q.configure()
    before = {n: p.data for n, p in teacher_q._resident.items()}

    def double_q(name, w):
        return w * 2 if name.endswith("q_proj.weight") else None

    with pytest.raises(ValueError, match="q_proj.weight: changed by both"):
        teacher_q.configure(quant="qsa_q=bfp8", transform=double_q, transform_label="x2")
    assert teacher_q.quant is None and all(torch.equal(p.data, before[n]) for n, p in teacher_q._resident.items())

    def double_down(name, w):
        return w * 2 if name.endswith("experts.down_proj") else None

    # a Routed Expert: at its first stream-in, before any of its module's tensors is replaced
    teacher_q.configure(quant="expert_down=bfp8", transform=double_down, transform_label="x2")
    with pytest.raises(ValueError, match=r"experts\.down_proj: changed by both"):
        teacher_q.rows({"a": [1, 2, 3, 4]}, chunk=4)
    for params in teacher_q._streamed.values():
        assert all(p.data_ptr() == teacher_q._pristine[n].data_ptr() for n, p in params)
    teacher_q.configure(quant="expert_gate=bfp8", transform=double_down, transform_label="x2")  # disjoint
    teacher_q.rows({"a": [1, 2, 3, 4]}, chunk=4)
    teacher_q.configure(quant="qsa_k=bfp8", transform=double_q, transform_label="x2")  # disjoint: both apply
    q = next(n for n in teacher_q._resident if n.endswith("q_proj.weight"))
    k = next(n for n in teacher_q._resident if n.endswith("k_proj.weight") and "indexer" not in n)
    assert torch.equal(teacher_q._resident[q].data, teacher_q._pristine[q].float() * 2)
    assert torch.equal(teacher_q._resident[k].data, rtn.fake(teacher_q._pristine[k], "bfp8"))
    teacher_q.configure()


def test_kv_and_index_keys_are_stored_as_their_codec_across_chunks(teacher_q, make_ids, monkeypatch):
    """The QuantCache equals a plain DynamicCache fed the codec's values of the unquantized K, V and pooled keys
    (captured as they come in), call by call over three chunks; and those values differ from the unquantized."""
    from transformers import DynamicCache

    teacher_q.configure(quant="kv=bfp8tc,index_keys=bfp8")
    shadows, calls = {}, {"kv": 0, "index_keys": 0}
    real_update, real_compressed = quant.QuantCache.update, quant.QuantCache.update_compressed_states

    def shadow(cache):
        return shadows.setdefault(id(cache), DynamicCache(config=teacher_q.model.config))

    def update(self, k, v, layer_idx, *args, **kwargs):
        want = DynamicCache.update(
            shadow(self), rtn.fake(k, "bfp8tc").to(k.dtype), rtn.fake(v, "bfp8tc").to(v.dtype), layer_idx
        )
        assert not torch.equal(want[0][..., -k.shape[-2] :, :], k)
        got = real_update(self, k, v, layer_idx, *args, **kwargs)
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        calls["kv"] += 1
        return got

    def update_compressed(self, states, layer_idx, *args, **kwargs):
        want = DynamicCache.update_compressed_states(
            shadow(self), rtn.fake(states, "bfp8").to(states.dtype), layer_idx, *args, **kwargs
        )
        assert not torch.equal(rtn.fake(states, "bfp8").to(states.dtype), states)
        got = real_compressed(self, states, layer_idx, *args, **kwargs)
        assert torch.equal(got, want)
        calls["index_keys"] += 1
        return got

    monkeypatch.setattr(quant.QuantCache, "update", update)
    monkeypatch.setattr(quant.QuantCache, "update_compressed_states", update_compressed)
    for _ in teacher_q.forward(make_ids(48), chunk=16):
        pass
    assert calls == {"kv": 3, "index_keys": 3}  # one QSA layer, three chunks
    teacher_q.configure()


@pytest.mark.parametrize("fmt", ["e4m3", "q8_0", "iq4_nl", "bfp8"])
def test_engram_rows_are_the_codec_of_the_gathered_rows(teacher_q, make_ids, fmt):
    teacher_q.configure(quant=f"engram={fmt}")
    seen = []
    tables = [m.ngram_embedding for m in teacher_q.model.modules() if isinstance(m, M.Qwen4MoeTextNGramEmbedding)]
    assert tables
    handles = [t.register_forward_hook(lambda m, a, out: seen.append((m, a[0], out))) for t in tables]
    try:
        for _ in teacher_q.forward(make_ids(24), chunk=12):
            pass
    finally:
        for h in handles:
            h.remove()
    assert len(seen) == 2 * len(tables)
    for table, ids, out in seen:
        rows = table.weight[ids]
        assert rows.dtype == torch.bfloat16
        assert torch.equal(out, rtn.fake(rows, fmt))
        assert torch.equal(out, rtn.fake(table.weight, fmt)[ids])
        assert not torch.equal(out, rows.float())
    teacher_q.configure()


def test_unquantized_again_is_bitwise_fresh_and_the_manifest_lists_the_formats(teacher_q, make_ids, tmp_path):
    ids = {"a": make_ids(40, seed=3)}
    teacher_q.configure()
    fresh = teacher_q.rows(ids, chunk=16)
    spec = "experts=mxfp4s,dense=bfp8,kv=bfp8tc,index_keys=bfp8tc,engram=e4m3,router=q8_0"
    teacher_q.configure(quant=spec)
    quantized = teacher_q.rows(ids, chunk=16)
    assert quantized != fresh
    ids_file = tmp_path / "ids.json"
    ids_file.write_text("{}")
    resolved = teacher_q.manifest(ids_file)["quant"]
    assert resolved == quant.resolve(quant.parse(spec))
    assert resolved["expert_down"] == "mxfp4s" and resolved["qsa_v"] == "bfp8" and resolved["embed"] == "bf16"
    teacher_q.configure()
    assert teacher_q.rows(ids, chunk=16) == fresh
    assert teacher_q.manifest(ids_file)["quant"] is None
