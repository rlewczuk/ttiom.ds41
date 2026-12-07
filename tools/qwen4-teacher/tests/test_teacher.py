# SPDX-License-Identifier: Apache-2.0
"""Placement, configure and the weight transform on the tiny checkpoint (CPU: the streaming hooks copy, no pinning)."""

import collections

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as M

from ttiom_qwen4_teacher import Precision

EXPERT = "model.layers.0.mlp.experts.gate_up_proj"


def _logits(teacher, ids, chunk=32):
    h = torch.cat([x for _, x in teacher.forward(ids, chunk)])
    return teacher.logits(h).float()


def test_identity_transform_leaves_the_logits_bitwise_equal(teacher, make_ids):
    ids = make_ids(32)
    teacher.configure()
    plain = _logits(teacher, ids)
    teacher.configure(transform=lambda name, w: None, transform_label="identity")
    assert torch.equal(_logits(teacher, ids), plain)


def test_fp32_expert_values_reach_the_forward_unrounded_and_are_called_at_each_stream_in(teacher, make_ids):
    ids = make_ids(32)
    teacher.configure()
    pristine = teacher._pristine[EXPERT]
    wanted = pristine.float() * (1 + 1e-3)  # not representable in bf16
    assert not torch.equal(wanted, wanted.bfloat16().float())
    calls = collections.Counter()

    def transform(name, w):
        calls[name] += 1
        assert w.dtype == torch.bfloat16 and torch.equal(w, teacher._pristine[name])
        return wanted if name == EXPERT else None

    teacher.configure(transform=transform, transform_label="scaled")
    configure_calls = sum(calls.values())
    assert EXPERT not in calls  # streamed: only at stream-in
    experts = teacher.model.model.layers[0].mlp.experts
    seen = []

    def capture(module, args):
        seen.append([module.gate_up_proj.detach().clone(), [a.detach().clone() for a in args]])

    h1 = experts.register_forward_pre_hook(capture)
    h2 = experts.register_forward_hook(lambda m, a, out: seen[-1].append(out.detach().clone()))
    try:
        _logits(teacher, ids, chunk=16)
    finally:
        h1.remove()
        h2.remove()
    assert calls[EXPERT] == 2  # two chunks, one stream-in each
    streamed = sum(n.endswith(("experts.gate_up_proj", "experts.down_proj")) for n in calls)
    assert sum(calls.values()) - configure_calls == 2 * streamed
    for weight, args, out in seen:
        assert weight.dtype == torch.float32 and torch.equal(weight, wanted)
        # the same values set directly give the same output
        saved = experts.gate_up_proj.data
        experts.gate_up_proj.data = wanted
        experts.down_proj.data = teacher._pristine[EXPERT.replace("gate_up_proj", "down_proj")].float()
        try:
            with torch.no_grad():
                assert torch.equal(M.Qwen4MoeTextExperts.forward(experts, *args), out)
        finally:
            experts.gate_up_proj.data = saved
            experts.down_proj.data = teacher._pristine[EXPERT.replace("gate_up_proj", "down_proj")]
    teacher.configure()


def test_configure_a_then_b_then_a_gives_bitwise_equal_rows(teacher, make_ids):
    segments = {"s": make_ids(40, seed=3)}
    a = {"precision": Precision("bf16", fp32={"hc"}), "qsa": "sparse"}
    teacher.configure(**a)
    first = teacher.rows(segments, chunk=16)
    teacher.configure(precision=Precision("fp32"), qsa="hf", transform=lambda n, w: w * 2, transform_label="x2")
    other = teacher.rows(segments, chunk=16)
    teacher.configure(**a)
    assert teacher.rows(segments, chunk=16) == first != other
    teacher.configure()


def test_the_forward_runs_without_grad_on_the_device(teacher, make_ids):
    teacher.configure()
    for _, h in teacher.forward(make_ids(8), 4):
        assert not h.requires_grad and h.device.type == "cpu" and h.dtype == torch.float32
    assert torch.is_grad_enabled()


def test_host_bytes_count_shared_memory_as_pinned_copies_are():
    """The pinned expert copies are shared memory, which RssAnon alone missed (the first real load reported 38.6 GiB
    against ~105 GiB)."""
    from ttiom_qwen4_teacher.teacher import host_bytes

    before = host_bytes()
    shared = torch.ones(4 << 20).share_memory_()  # 16 MiB in /dev/shm, touched
    assert host_bytes() - before >= 15 << 20
    del shared


def test_a_failing_transform_leaves_the_previous_configuration(teacher, make_ids):
    ids = make_ids(24, seed=4)
    a = {"precision": Precision("bf16", fp32={"moe"}), "qsa": "hf"}
    teacher.configure(**a)
    before = _logits(teacher, ids)

    def bad(name, w):
        if name.endswith("layers.2.mlp.gate.weight"):  # partway through the resident tensors
            return w[:1]
        return w * 3

    with pytest.raises(ValueError, match="transform of"):
        teacher.configure(precision=Precision("fp32"), qsa="sparse", transform=bad, transform_label="bad")
    assert (teacher.precision, teacher.qsa, teacher.transform, teacher.transform_label) == (
        a["precision"],
        "hf",
        None,
        None,
    )
    assert torch.equal(_logits(teacher, ids), before)
    teacher.configure()


def _old_forward(teacher, ids, chunk):
    """The chunk loop before `calls` (the reference of `forward`'s results)."""
    from transformers import DynamicCache

    x = torch.as_tensor(list(ids), dtype=torch.long).view(1, -1)
    cache = DynamicCache(config=teacher.model.config)
    for s in range(0, x.size(1), chunk):
        with torch.no_grad():
            out = teacher.model.model(input_ids=x[:, s : s + chunk], cache=cache, use_cache=True)
        yield s, out.last_hidden_state[0]


@pytest.mark.parametrize("chunk", [4, 16])
def test_forward_and_uniform_calls_equal_the_old_chunk_loop_bitwise(teacher, make_ids, chunk):
    ids = make_ids(40, seed=5)
    teacher.configure()
    old = list(_old_forward(teacher, ids, chunk))
    new = list(teacher.forward(ids, chunk))
    ends = [*range(chunk, 40, chunk), 40]
    calls = list(teacher.calls(ids, ends))
    assert [s for s, _ in new] == [s for s, _ in old] == [s for s, *_ in calls]
    assert [e for _, e, *_ in calls] == ends
    for (_, a), (_, b), (_, _, c, _) in zip(old, new, calls, strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)


def test_calls_continue_on_a_given_cache(teacher, make_ids):
    ids = make_ids(40, seed=6)
    teacher.configure()
    *_, (_, _, _, cache) = teacher.calls(ids, [16, 40])
    ((start, end, hidden, _),) = teacher.calls([7], [1], cache=cache)
    assert (start, end) == (40, 41)
    *_, (_, _, longer, _) = teacher.calls([*ids, 7], [16, 40, 41])
    assert torch.equal(hidden[-1], longer[-1])


@pytest.mark.parametrize("ends", [[], [8, 8, 16], [0, 16], [8], [8, 20], [10, 8, 16]])
def test_calls_refuse_bad_ends(teacher, make_ids, ends):
    with pytest.raises(ValueError, match="ends"):
        next(teacher.calls(make_ids(16), ends))


@pytest.mark.parametrize("chunk", [48, 7])
def test_teacher_logits_equal_plain_hf_with_eos_and_specials_in_the_ids(teacher, tiny, make_ids, chunk):
    """The Teacher (placement, hooks, host embedding, expert streaming, cache carry; fp32, HF's dense QSA) against a
    plain `from_pretrained` fp32 forward of the same checkpoint in the same calls: the tiny eos (300) and the ids
    above it, which the random ids leave out, at the start and in the middle, as a chat's control tokens are. (Same
    calls: HF's own one-shot and chunked results differ once the QSA selection is sparse, past 19 positions here.)"""
    from transformers import AutoModelForCausalLM, DynamicCache

    ids = [301, 300, 315, *make_ids(20, seed=7), 300, 301, 319, *make_ids(22, seed=8)]
    teacher.configure(qsa="hf")
    ours = _logits(teacher, ids, chunk)
    teacher.configure()
    plain = AutoModelForCausalLM.from_pretrained(tiny, dtype=torch.float32, device_map="cpu").eval()
    x, cache = torch.tensor([ids]), DynamicCache(config=plain.config)
    with torch.no_grad():
        ref = torch.cat(
            [plain(x[:, s : s + chunk], cache=cache, use_cache=True).logits[0] for s in range(0, len(ids), chunk)]
        )
    torch.testing.assert_close(ours, ref.float(), rtol=1e-4, atol=1e-4)
