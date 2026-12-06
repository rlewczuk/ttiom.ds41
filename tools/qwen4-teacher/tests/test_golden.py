# SPDX-License-Identifier: Apache-2.0
"""Qwen golden capture on the tiny checkpoint on the CPU: the sites, the plans, the capture and the golden command."""

import dataclasses
import functools
import json
import math
import os
import shutil
import subprocess

import pytest
import torch

from ttiom_qwen4_teacher.golden import plans, sites

CORE = {
    "in", "attn.x", "attn.post", "attn.y", "mid", "ffn.x", "ffn.post", "router.logits", "router.weights",
    "router.picks", "shared.out", "shared.gate", "routed.out", "ffn.y", "out",
}  # fmt: skip
ENGRAM = {
    "engram.ids", "engram.rows", "engram.key", "engram.query", "engram.value", "engram.gated", "engram.conv_in",
    "engram.out",
}  # fmt: skip
TOP = {"ids", "embed", "final.x", "logits", "argmax"}
GR = {f"{h}.gr.{p}" for h in ("attn", "ffn") for p in ("norm", "down", "up", "inject")}
GDN = {"gdn.qkv", "gdn.z", "gdn.a", "gdn.b", "gdn.q", "gdn.k", "gdn.v", "gdn.g", "gdn.beta", "gdn.core", "gdn.normed"}
QSA = {"qsa.q_normed", "qsa.k_normed", "qsa.q", "qsa.gate", "qsa.attn", "qsa.gated"}
INDEXER = {"indexer.qk", "indexer.q_normed", "indexer.scores", "indexer.topk"}
FUNCTIONS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "select_compression_indices")


def all_shapes(t, end):
    """The `all` points' per-row shapes in the tiny dims (the tests' own copy), in a file ending at `end`."""
    s, kd, vd = t["hc_count"] * t["hidden_size"], t["linear_key_head_dim"], t["linear_value_head_dim"]
    hk, hv, heads = t["linear_num_key_heads"], t["linear_num_value_heads"], (t["num_attention_heads"], t["head_dim"])
    ratio, ih = t["indexer_compress_ratio"], t["indexer_head_dim"]
    gr = {"norm": (s,), "down": (t["hc_lowrank"],), "up": (s,), "inject": (t["hc_count"],)}
    return {f"{h}.gr.{p}": v for h in ("attn", "ffn") for p, v in gr.items()} | {
        "gdn.qkv": (2 * hk * kd + hv * vd,), "gdn.z": (hv * vd,), "gdn.a": (hv,), "gdn.b": (hv,),
        "gdn.q": (hk, kd), "gdn.k": (hk, kd), "gdn.v": (hv, vd), "gdn.g": (hv,), "gdn.beta": (hv,),
        "gdn.core": (hv, vd), "gdn.normed": (hv * vd,),
        "qsa.q_normed": heads, "qsa.k_normed": (t["num_key_value_heads"], t["head_dim"]), "qsa.q": heads,
        "qsa.gate": (heads[0] * heads[1],), "qsa.attn": heads, "qsa.gated": (heads[0] * heads[1],),
        "indexer.qk": ((t["indexer_n_heads"] + t["indexer_kv_heads"]) * ih,),
        "indexer.q_normed": (t["indexer_n_heads"], ih), "indexer.scores": (-(-end // ratio),),
        "indexer.topk": (t["indexer_budget"] + ratio - 1,),
    }  # fmt: skip


def _originals():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    from ttiom_qwen4_teacher import qsa

    return [getattr(M, n) for n in FUNCTIONS] + [ALL_ATTENTION_FUNCTIONS[qsa.NAME]]


def _logits(teacher, ids):
    return teacher.logits(torch.cat([h for _, h in teacher.forward(ids, 16)])).float()


def test_an_identity_hook_leaves_the_logits_bitwise_equal(teacher, make_ids):
    ids = make_ids(24, seed=7)
    teacher.configure()
    plain = _logits(teacher, ids)
    seen = []
    handle = sites.attach(teacher, 0, "out", lambda v: seen.append(v.shape) or v)
    try:
        assert torch.equal(_logits(teacher, ids), plain)
    finally:
        handle.remove()
    assert seen and seen[0][-1] == 256


def test_a_replacing_hook_changes_the_next_layers_input_and_remove_restores(teacher, make_ids):
    ids = make_ids(24, seed=7)
    teacher.configure()
    plain = _logits(teacher, ids)
    seen = []
    watch = sites.attach(teacher, 1, "in", lambda v: seen.append(v.clone()))
    handle = sites.attach(teacher, 0, "out", lambda v: v * 0)
    try:
        assert not torch.equal(_logits(teacher, ids), plain)
        assert seen and not seen[-1].any()
    finally:
        handle.remove()
        watch.remove()
    assert torch.equal(_logits(teacher, ids), plain)


def test_one_element_of_a_tuple_output_is_replaced(teacher, make_ids):
    teacher.configure()
    ids = make_ids(8)
    plain = _logits(teacher, ids)
    seen = []
    replace = sites.attach(teacher, 2, "attn.post", lambda v: torch.ones_like(v))
    watch = sites.attach(teacher, 2, "attn.x", lambda v: seen.append(v.shape))
    try:
        assert not torch.equal(_logits(teacher, ids), plain)
    finally:
        replace.remove()
        watch.remove()
    assert seen == [torch.Size([1, 8, 64])]


@pytest.mark.parametrize(
    "layer, name",
    [
        (3, "qsa.k"), (None, "logits"), (None, "ids"), (0, "engram.out"), (0, "embed"), (None, "out"),
        (3, "gdn.q"), (3, "gdn.qkv"), (2, "qsa.q"), (2, "indexer.topk"), (2, "qsa.gate"),
    ],
)  # fmt: skip
def test_attach_refuses_what_is_not_a_hook_here(teacher, layer, name):
    with pytest.raises(ValueError):
        sites.attach(teacher, layer, name, lambda v: None)


def test_attach_gives_every_all_point_its_per_row_shape(teacher, make_ids, text):
    teacher.configure()
    seen: dict = {}
    names = [(2, n) for n in sorted(GR | GDN)] + [(3, n) for n in sorted(GR | QSA | INDEXER)]
    handles = []
    try:
        for layer, name in names:
            handles.append(sites.attach(teacher, layer, name, lambda v, k=(layer, name): seen.__setitem__(k, v.shape)))
        _logits(teacher, make_ids(8))
    finally:
        for h in handles:
            h.remove()
    shapes = all_shapes(text, 8)
    for layer, name in names:
        shape, want = seen[(layer, name)], shapes[name]
        # [1, T = 8, ..]: one row per position; qsa.gate is [1, T, heads, head_dim] (the per-row shape flattens it)
        assert shape[:2] == (1, 8) and shape[2:].numel() == torch.Size(want).numel(), (layer, name, shape)
        assert tuple(shape[2:]) == want or name == "qsa.gate", (layer, name, shape)


def test_function_wrappers_replace_and_pass_through_and_remove_restores(teacher, make_ids):
    teacher.configure()
    before = _originals()
    ids = make_ids(24, seed=3)
    plain = _logits(teacher, ids)
    handles = [sites.attach(teacher, 3, "indexer.topk", lambda v: v), sites.attach(teacher, 2, "gdn.core", lambda v: v)]
    try:
        assert torch.equal(_logits(teacher, ids), plain)
    finally:
        for h in handles:
            h.remove()
    assert all(a is b for a, b in zip(_originals(), before, strict=True))
    ys = []
    watch = sites.attach(teacher, 3, "attn.y", lambda v: ys.append(v.clone()))
    try:
        _logits(teacher, ids)
        force = sites.attach(teacher, 3, "indexer.topk", lambda v: torch.where(v >= 0, 0, v))
        try:
            _logits(teacher, ids)
        finally:
            force.remove()
    finally:
        watch.remove()
    assert not torch.equal(ys[0], ys[1])
    assert all(a is b for a, b in zip(_originals(), before, strict=True))
    boom = sites.attach(teacher, 2, "gdn.q", lambda v: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        with pytest.raises(RuntimeError, match="boom"):
            _logits(teacher, ids)
    finally:
        boom.remove()
    assert all(a is b for a, b in zip(_originals(), before, strict=True))
    assert torch.equal(_logits(teacher, ids), plain)


def test_a_function_site_handle_kept_across_a_raising_forward_still_works(teacher, make_ids):
    # regression: the owner's forward raised, its leave hook did not run, and the next forward applied layer 2's
    # fns to layer 0's (unattached) call
    teacher.configure()
    ids = make_ids(24, seed=3)
    plain = _logits(teacher, ids)
    calls = []

    def fn(v):
        calls.append(v.shape)
        if len(calls) == 1:
            raise RuntimeError("once")

    handle = sites.attach(teacher, 2, "gdn.q", fn)
    try:
        with pytest.raises(RuntimeError, match="once"):
            _logits(teacher, ids)
        assert torch.equal(_logits(teacher, ids), plain)
    finally:
        handle.remove()
    assert [c[1] for c in calls] == [16, 16, 8]  # the raising call, then the second forward's two calls


def test_a_point_with_a_view_only_observes(teacher, make_ids):
    teacher.configure()
    handle = sites.attach(teacher, 3, "qsa.gate", lambda v: v)
    try:
        with pytest.raises(ValueError, match="view"):
            _logits(teacher, make_ids(8))
    finally:
        handle.remove()


# plans


@pytest.fixture(scope="module")
def cfg(tiny):
    """The tiny checkpoint's config.json text config."""
    return plans.text_config(tiny / "config.json")


def _tiny_all(layer):
    """The `all` points the tiny plan holds at `layer`."""
    return {0: set(), 1: GR | GDN, 2: GR | GDN, 3: GR | QSA | INDEXER}[layer]


def test_tiny_selects_core_at_every_layer_kv_at_qsa_engram_at_layer_1_all_at_1_to_3(cfg):
    r = plans.resolve(plans.PLANS["tiny"], cfg)
    for phase, first, first_all in (("prefill", 0, plans.TINY_ALL_FROM), ("decode", 48, 48)):
        for layer in range(4):
            want = CORE | (ENGRAM if layer == 1 else set()) | ({"qsa.k", "qsa.v"} if layer == 3 else set())
            want = dict.fromkeys(want, first) | dict.fromkeys(_tiny_all(layer), first_all)
            assert r.select(phase, layer) == {p: want[p] for p in sites.POINTS if p in want}
        assert r.select(phase, "top").keys() == TOP
    assert r.logits_rows == (0, 51)
    assert [f.relpath for f in r.files()][:5] == [f"prefill/L0{i}.safetensors" for i in range(4)] + [
        "prefill/top.safetensors"
    ]
    assert r.files()[-1].relpath == "decode/02/top.safetensors"


def test_tiny_ids_hold_the_eos_at_14_only(cfg):
    r = plans.resolve(plans.PLANS["tiny"], cfg)
    assert len(r.ids) == 48 and r.ids[14] == 300 and max(r.ids[:14] + r.ids[15:]) < 290
    assert r.calls == [(0, 16), (16, 48)]


def test_tiny_dumps_state_at_every_call_end_and_after_decode(cfg):
    r = plans.resolve(plans.PLANS["tiny"], cfg)
    assert r.state_at == [16, 48, 51]
    files = r.state_files()
    assert [f.relpath for f in files[:4]] == [f"state/00016/L0{i}.safetensors" for i in range(4)]
    assert len(files) == 12 and files[-1].relpath == "state/00051/L03.safetensors"
    gdn = ("gdn.conv", "gdn.state")
    assert [f.points for f in files[:4]] == [
        gdn,
        (*gdn, "engram.conv", "engram.history"),
        gdn,
        ("indexer.keys", "indexer.tail"),
    ]


@pytest.mark.parametrize(
    "change, field",
    [
        ({"eos_token_id": 248044}, "eos_token_id"),
        ({"vocab_size": 200}, "vocab_size"),
        ({"layer_types": ["linear_attention"] * 3 + ["sliding"]}, "layer_types"),
    ],
)
def test_a_config_mismatch_names_the_field(cfg, change, field):
    with pytest.raises(ValueError, match=field):
        plans.resolve(plans.PLANS["tiny"], cfg | change)


def test_overlapping_rules_take_the_earliest_row(cfg):
    plan = plans.Plan(
        "x", plans.PLANS["tiny"].prompt, (16, 48), 1,
        (plans.Rule(("out",), "qsa", 20), plans.Rule(("out",), (3,), 10), plans.Rule(("top",), from_pos=40)),
        1, 14,
    )  # fmt: skip
    r = plans.resolve(plan, cfg)
    assert r.select("prefill", 3) == {"out": 10} and r.select("prefill", 2) == {}
    assert r.logits_rows == (40, 49)
    sizes = {f.relpath: f.end - min(f.select.values()) for f in r.files()}
    assert sizes == {
        "prefill/L03.safetensors": 38,
        "prefill/top.safetensors": 8,
        "decode/00/L03.safetensors": 1,
        "decode/00/top.safetensors": 1,
    }
    per_row_top = 8 + 64 * 4 * 2 + 320 * 4 + 8
    # per R: 3 GDN layers' state [4, 8, 8] and conv [64, 4]; the Engram's conv [256, 9] and history [2] (I64); the
    # QSA layer's tail [4, 16 + 2 · 4] and R // 4 keys of 16
    state = sum(3 * (256 + 256) * 4 + 256 * 9 * 4 + 2 * 8 + 4 * 24 * 4 + R // 4 * 16 * 4 for R in (16, 48, 49))
    assert r.state_at == [16, 48, 49]
    assert r.estimate_bytes() == (38 + 1) * 256 * 4 + (8 + 1) * per_row_top + state


def _real_config():
    ck = os.environ.get("TTIOM_QWEN4_CHECKPOINT_DIR")
    if not ck or not os.path.exists(os.path.join(ck, "config.json")):
        pytest.skip("no TTIOM_QWEN4_CHECKPOINT_DIR")
    return plans.text_config(os.path.join(ck, "config.json"))


def test_s1_resolves_against_the_real_config():
    r = plans.resolve(plans.PLANS["s1"], _real_config())
    assert len(r.ids) == 96 and r.ids[63] == 248044
    assert r.estimate_bytes() <= r.plan.budget
    assert r.select("prefill", 3).keys() == CORE | {"qsa.k", "qsa.v"} | GR | QSA | INDEXER
    assert r.select("prefill", 1).keys() == CORE | ENGRAM | GR | GDN
    assert r.select("prefill", 4).keys() == CORE and r.state_at == [64, 96, 104]


def test_l1_resolves_against_the_real_config():
    config = _real_config()
    try:
        long = plans.long_ids_file()
    except LookupError:
        pytest.skip("no TTIOM_DATA_DIR")
    if not long.exists():
        pytest.skip(f"no {long}")
    r = plans.resolve(plans.PLANS["l1"], config)
    assert len(r.ids) == 2560 and r.estimate_bytes() <= r.plan.budget
    assert r.logits_rows == (2496, 2568)
    assert r.select("prefill", 3) == {**dict.fromkeys(CORE | QSA | INDEXER, 2048), "qsa.k": 0, "qsa.v": 0}
    assert r.state_at == [2048, 2496, 2560, 2568]
    assert r.select("prefill", 0) == dict.fromkeys(CORE, 2496)
    assert r.select("prefill", "top") == {"ids": 0, **dict.fromkeys(TOP - {"ids"}, 2496)}


# capture


def _capture(teacher, resolved, root, name="tiny"):
    from ttiom import refdata

    from ttiom_qwen4_teacher.golden import capture

    writer = refdata.SetWriter(f"model/{name}", root=root, source="teacher")
    try:
        manifest = capture.capture_set(teacher, resolved, writer, ceiling="bf16")
        writer.finish(manifest)
    except BaseException:
        writer.abort()
        raise
    return root / "model" / name


def _engram_ids(set_dir):
    from safetensors.torch import load_file

    files = [set_dir / "prefill" / "L01.safetensors"]
    files += sorted((set_dir / "decode").glob("*/L01.safetensors"))
    return torch.cat([load_file(f)["engram.ids"] for f in files])


def test_the_engram_eos_cut_hides_what_precedes_it(teacher, cfg, tmp_path):
    tiny = plans.resolve(plans.PLANS["tiny"], cfg)
    other = list(tiny.ids)
    other[:14] = [(i + 1) % 290 for i in other[:14]]
    a = _engram_ids(_capture(teacher, tiny, tmp_path / "a"))
    b = _engram_ids(_capture(teacher, plans.resolve(plans.PLANS["tiny"], cfg, ids=other), tmp_path / "b"))
    assert a.shape == (51, 4)
    assert torch.equal(a[15:], b[15:])
    assert not torch.equal(a[:14], b[:14])


# the golden command


def _no_load(*a, **k):
    raise AssertionError("the model was loaded")


@pytest.mark.parametrize(
    "command, options",
    [
        (["golden", "model"], ["--ceiling", "--sets", "--force", "--root", "--checkpoint"]),
        (["golden", "verify"], ["--root"]),
    ],
)
def test_golden_help_lists_the_options(command, options, capsys):
    from ttiom_qwen4_teacher import cli

    assert cli.main([*command, "--help"]) == 0
    text = capsys.readouterr().out
    assert all(o in text for o in options)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--ceiling", "fp16"],
        ["--ceiling", "bf16+"],
        ["--ceiling", "bf16+fp32:"],
        ["--ceiling", "bf16+fp32:hc,nope"],
        ["--ceiling", "fp32"],
        ["--ceiling", "bf16+fp32:hc,qsa,indexer,router,gdn,moe,engram,head"],
        ["--ceiling", "bf16", "--sets", "s1,nope"],
    ],
)
def test_golden_usage_errors_exit_2_before_any_load(argv, monkeypatch, tmp_path, capsys):
    from ttiom_qwen4_teacher import cli

    monkeypatch.setattr(cli, "_load", _no_load)
    assert cli.main(["golden", "model", "--root", str(tmp_path), *argv]) == 2
    assert not any(tmp_path.iterdir())


@pytest.fixture
def default_root(tmp_path, monkeypatch):
    """TTIOM_DATA_DIR in tmp_path, the model never loaded; the refdata-qwen4 root."""
    from ttiom_qwen4_teacher import cli

    monkeypatch.setenv("TTIOM_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(cli, "_load", _no_load)
    return tmp_path / "data" / "refdata-qwen4"


def test_a_plan_over_its_budget_is_refused(default_root, tiny, monkeypatch, capsys):
    from ttiom_qwen4_teacher import cli, golden

    monkeypatch.setattr(golden, "tree_dirty", lambda: [])
    monkeypatch.setitem(plans.PLANS, "tiny", dataclasses.replace(plans.PLANS["tiny"], budget=1))
    assert cli.main(["golden", "model", "--sets", "tiny", "--ceiling", "bf16", "--checkpoint", str(tiny)]) == 1
    assert "model/tiny" in capsys.readouterr().err and not default_root.exists()


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.mark.parametrize(
    "where, refused", [("tools/qwen4-teacher", True), ("python/src/ttiom", True), ("other", False)]
)
def test_uncommitted_sources_are_refused(default_root, tiny, tmp_path, monkeypatch, capsys, where, refused):
    from ttiom_qwen4_teacher import cli, golden

    repo = tmp_path / "repo"
    for d in ("tools/qwen4-teacher", "python/src/ttiom", "other"):
        (repo / d).mkdir(parents=True)
        (repo / d / "a.py").write_text("a\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x")
    (repo / where / "a.py").write_text("b\n")
    monkeypatch.setattr(golden, "tree_dirty", functools.partial(golden.tree_dirty, repo=repo))
    monkeypatch.setitem(plans.PLANS, "tiny", dataclasses.replace(plans.PLANS["tiny"], budget=1))
    assert cli.main(["golden", "model", "--sets", "tiny", "--ceiling", "bf16", "--checkpoint", str(tiny)]) == 1
    err = capsys.readouterr().err
    # a clean tree gets to the budget refusal (monkeypatched to 1), a dirty one stops before it, naming the file
    assert (f"{where}/a.py" in err) == refused and ("budget" in err) != refused
    assert not default_root.exists()


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    """Every test here runs with 1 torch thread, as the committed golden-tiny's command (OMP_NUM_THREADS=1): CPU
    matmul bits can depend on the thread count, and the tests compare reruns with `captured` bitwise."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def captured(one_thread, tiny, tmp_path_factory):
    """`golden model --sets tiny --ceiling bf16` on the CPU into its own root, through cli.main (one load), with 1
    torch thread."""
    from ttiom_qwen4_teacher import cli

    root = tmp_path_factory.mktemp("golden") / "refdata-qwen4"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(cli.DEVICE_ENV, "cpu")
        argv = [
            "golden",
            "model",
            "--sets",
            "tiny",
            "--ceiling",
            "bf16",
            "--root",
            str(root),
            "--checkpoint",
            str(tiny),
        ]
        assert cli.main(argv) == 0
    return root


def _files(set_dir, state=False):
    """{relpath: (tensors, metadata)} of the row files (prefill/, decode/), or with `state` of the state files."""
    from safetensors import safe_open

    out = {}
    for path in sorted(set_dir.rglob("*.safetensors")):
        rel = path.relative_to(set_dir).as_posix()
        if rel.startswith("state/") != state:
            continue
        with safe_open(path, "pt") as f:
            out[rel] = ({k: f.get_tensor(k) for k in f.keys()}, f.metadata())
    return out


FILES = [
    f"{d}/{s}.safetensors"
    for d in ("prefill", "decode/00", "decode/01", "decode/02")
    for s in ("L00", "L01", "L02", "L03", "top")
]
STATE_FILES = [f"state/{R:05d}/L{layer:02d}.safetensors" for R in (16, 48, 51) for layer in range(4)]
REPORT_FILES = ["reports/ceiling/manifest.json", "reports/ceiling/tiny.json"]
N_FILES = len(FILES) + len(STATE_FILES) + 2 + len(REPORT_FILES)
GDN_STATE = {"gdn.state", "gdn.conv"}
STATE_POINTS = {
    0: GDN_STATE,
    1: GDN_STATE | {"engram.conv", "engram.history"},
    2: GDN_STATE,
    3: {"indexer.keys", "indexer.tail"},
}


def test_layout(captured):
    from ttiom import refdata

    set_dir = captured / "model" / "tiny"
    assert sorted(_files(set_dir)) == sorted(FILES)
    assert sorted(_files(set_dir, state=True)) == STATE_FILES
    assert sorted(p.name for p in set_dir.iterdir()) == ["decode", "ids.json", "manifest.json", "prefill", "state"]
    manifest = json.loads((set_dir / "manifest.json").read_text())
    assert manifest.keys() >= {
        "set", "prompt", "calls", "plan", "select", "points", "logits_rows", "budget", "estimate_bytes", "bytes",
        "ceiling", "wall_seconds", "peak_gpu_bytes", "peak_host_bytes", "checkpoint", "precision", "qsa", "versions",
        "load", "argv",
    }  # fmt: skip
    assert manifest["state_at"] == [16, 48, 51]
    assert (manifest["set"], manifest["ceiling"], manifest["precision"], manifest["qsa"]) == (
        "model/tiny", "bf16", "fp32", "sparse",
    )  # fmt: skip
    assert manifest["prompt"] | {"sources": None} == {"name": "tiny", "n_tokens": 48, "n_decode": 3, "sources": None}
    assert manifest["calls"] == [[0, 16], [16, 48]] and manifest["logits_rows"] == [0, 51]
    assert manifest["peak_gpu_bytes"] == 0 and "ttiom_commit" in manifest["versions"]
    for rel, (_, meta) in _files(set_dir).items():
        phase, step = ("prefill", "") if rel.startswith("prefill") else ("decode", str(int(rel.split("/")[1])))
        layer = "top" if rel.endswith("top.safetensors") else str(int(rel[-14:-12]))
        assert {k: meta[k] for k in ("fixture", "prompt", "phase", "step", "layer", "source", "precision")} == {
            "fixture": "model/tiny", "prompt": "tiny", "phase": phase, "step": step, "layer": layer,
            "source": "teacher", "precision": "fp32",
        }  # fmt: skip
        start = 0 if phase == "prefill" else 48 + int(step)
        assert meta["start_pos"] == meta["first_pos"] == str(start) and meta["commit"]
    for rel, (tensors, meta) in _files(set_dir, state=True).items():
        R, layer = int(rel.split("/")[1]), int(rel[-14:-12])
        assert tensors.keys() == STATE_POINTS[layer], rel
        assert meta.pop("commit") and meta == {
            "fixture": "model/tiny", "prompt": "tiny", "phase": "state", "step": "", "layer": str(layer),
            "position": str(R), "source": "teacher", "precision": "fp32",
        }  # fmt: skip
    for p in [set_dir, *set_dir.rglob("*")]:
        assert p.stat().st_mode & 0o777 == (0o555 if p.is_dir() else 0o444), p
    sums = (captured / "SHA256SUMS").read_text().splitlines()
    assert sorted(line.split("  ")[1] for line in sums) == sorted(
        [f"model/tiny/{f}" for f in [*FILES, *STATE_FILES, "ids.json", "manifest.json"]] + REPORT_FILES
    )
    assert refdata.verify(captured) == N_FILES


def test_verify_passes_and_fails_after_a_flipped_byte(captured, tmp_path, capsys):
    from ttiom_qwen4_teacher import cli

    assert cli.main(["golden", "verify", "--root", str(captured)]) == 0
    copy = tmp_path / "copy"
    shutil.copytree(captured, copy)
    victim = copy / "model" / "tiny" / "prefill" / "L02.safetensors"
    victim.chmod(0o644)
    data = bytearray(victim.read_bytes())
    data[-3] ^= 1
    victim.write_bytes(bytes(data))
    victim.chmod(0o444)
    assert cli.main(["golden", "verify", "--root", str(copy)]) == 1
    assert "L02.safetensors" in capsys.readouterr().err


def test_points(captured, text, cfg):
    h, s, hc = text["hidden_size"], text["hc_count"] * text["hidden_size"], text["hc_count"]
    k, kv = text["num_experts_per_tok"], (text["num_key_value_heads"], text["head_dim"])
    shapes = {
        "in": (s,), "attn.x": (h,), "attn.post": (hc,), "attn.y": (h,), "mid": (s,), "ffn.x": (h,),
        "ffn.post": (hc,), "router.logits": (text["num_experts"],), "router.weights": (k,), "router.picks": (k,),
        "shared.out": (h,), "shared.gate": (1,), "routed.out": (h,), "ffn.y": (h,), "out": (s,),
    }  # fmt: skip
    engram = {
        "engram.ids": ((text["ngram_size"] - 1) * text["heads_per_ngram"],), "engram.rows": (text["ple_embed_dim"],),
        "engram.key": (s,), "engram.query": (s,), "engram.value": (h,), "engram.gated": (s,), "engram.conv_in": (s,),
        "engram.out": (s,),
    }  # fmt: skip
    top = {"ids": (), "embed": (h,), "final.x": (h,), "logits": (text["vocab_size"],), "argmax": ()}
    ints = {"router.picks", "engram.ids", "ids", "argmax"}
    set_dir = captured / "model" / "tiny"
    manifest = json.loads((set_dir / "manifest.json").read_text())
    r = plans.resolve(plans.PLANS["tiny"], cfg)
    for rel, (tensors, meta) in _files(set_dir).items():
        key = meta["layer"] if meta["layer"] == "top" else int(meta["layer"])
        end = 48 if meta["phase"] == "prefill" else 49 + int(meta["step"])
        alls = {} if key == "top" else {p: v for p, v in all_shapes(text, end).items() if p in _tiny_all(key)}
        want = (
            top
            if key == "top"
            else shapes | (engram if key == 1 else {}) | ({"qsa.k": kv, "qsa.v": kv} if key == 3 else {}) | alls
        )
        assert tensors.keys() == want.keys(), rel
        for name, t in tensors.items():
            rows = (48 - (plans.TINY_ALL_FROM if name in alls else 0)) if meta["phase"] == "prefill" else 1
            assert tuple(t.shape) == (rows, *want[name]), (rel, name)
            dtype = torch.int32 if name == "indexer.topk" else torch.int64 if name in ints else torch.float32
            assert t.dtype == dtype, (rel, name)
            assert t.is_floating_point() is False or torch.isfinite(t).all(), (rel, name)
        if "indexer.topk" in tensors:
            assert (tensors["indexer.topk"] >= -1).all()
        for name in ("attn.post", "ffn.post"):
            if name in tensors:
                assert ((tensors[name] > 0) & (tensors[name] < 2)).all()
        phase, stem = meta["phase"], "top" if key == "top" else f"L{key:02d}"
        if meta["step"] in ("", "0"):
            assert manifest["select"][phase][stem] == r.select(phase, key)
        assert int(meta["first_pos"]) == min(r.select(phase, key).values()) + (int(meta["step"]) if meta["step"] else 0)


def test_the_estimate_is_the_bytes_written(captured, cfg):
    set_dir = captured / "model" / "tiny"
    files = [*_files(set_dir).values(), *_files(set_dir, state=True).values()]
    written = sum(t.numel() * t.element_size() for ts, _ in files for t in ts.values())
    manifest = json.loads((set_dir / "manifest.json").read_text())
    assert plans.resolve(plans.PLANS["tiny"], cfg).estimate_bytes() == written == manifest["estimate_bytes"]
    assert manifest["bytes"] == written <= manifest["budget"]


def _series(files, stem, name):
    """The point's rows over the prefill and decode files, in position order, and the files' first positions."""
    parts = [
        (int(m.get(f"first_pos.{name}", m["first_pos"])), t[name])
        for rel, (t, m) in sorted(files.items())
        if rel.endswith(f"{stem}.safetensors")
    ]
    parts.sort(key=lambda x: x[0])
    return parts


def test_consistency(captured):
    set_dir = captured / "model" / "tiny"
    files = _files(set_dir)
    for d in ("prefill", "decode/00", "decode/01", "decode/02"):
        for layer in range(3):
            out = files[f"{d}/L{layer:02d}.safetensors"][0]["out"]
            assert torch.equal(out, files[f"{d}/L{layer + 1:02d}.safetensors"][0]["in"]), (d, layer)
    for rel, (tensors, _) in files.items():
        stem = rel.rsplit("/", 1)[1].removesuffix(".safetensors")
        if rel.startswith("prefill"):
            for name in tensors:
                parts = _series(files, stem, name)
                at = plans.TINY_ALL_FROM if name in sites.POINTS and sites.POINTS[name].tier == "all" else 0
                for first, t in parts:
                    assert first == at, (stem, name)
                    at += t.size(0)
                assert at == 51
    top = [t for _, t in _series(files, "top", "logits")]
    logits = torch.cat(top)
    picks = torch.cat([t for _, t in _series(files, "top", "argmax")])
    lowest = torch.tensor([int((row == row.max()).nonzero()[0]) for row in logits])
    assert torch.equal(picks, lowest)
    ids = json.loads((set_dir / "ids.json").read_text())
    assert ids["decode"] == picks[47:].tolist() and len(ids["decode"]) == 4
    assert ids["prompt"] == plans.PLANS["tiny"].prompt()[0]
    fed = torch.cat([t for _, t in _series(files, "top", "ids")])
    assert fed[48:].tolist() == ids["decode"][:3]


def test_absent_derived_and_cache_layout(captured):
    manifest = json.loads((captured / "model" / "tiny" / "manifest.json").read_text())
    assert manifest["absent"].keys() == {"routed.each", "indexer.q"}
    assert manifest["derived"].keys() == {"router.probs", "indexer.blocks", "attn.gr.in"}
    assert all(isinstance(v, str) and v for v in [*manifest["absent"].values(), *manifest["derived"].values()])
    layout = manifest["cache_layout"]
    assert layout.keys() == set(sites.STATE) | {"kv", "from_R"}
    for name, entry in layout.items():
        if name != "from_R":
            assert entry.keys() >= {"layers", "get", "set", "shape", "dtype"}, name
    assert layout["indexer.keys"]["shape"] == ["R // 4", 16] and layout["engram.history"]["dtype"] == "I64"
    assert layout["engram.conv"]["layers"] == [1] and layout["gdn.state"]["layers"] == [0, 1, 2]
    assert layout["kv"]["layers"] == layout["indexer.tail"]["layers"] == [3] and layout["from_R"]


# the test's own reading of HF's cache: (layer, point) -> tensor, B dropped; the manifest's `get` must name it
GETTERS = {
    "gdn.state": ("get_recurrent_state(l, 0)", lambda c, i, R: c.get_recurrent_state(i, 0)[0]),
    "gdn.conv": ("get_conv_state(l, 0)", lambda c, i, R: c.get_conv_state(i, 0)[0]),
    "engram.conv": ("get_conv_state(l, 1)", lambda c, i, R: c.get_conv_state(i, 1)[0]),
    "engram.history": ("get_conv_state(l, 2)", lambda c, i, R: c.get_conv_state(i, 2)[0]),
    "indexer.keys": (
        'layers[l].compressed_states["indexer"][:, : R // ratio]',
        lambda c, i, R: c.layers[i].compressed_states["indexer"][0, : R // 4],
    ),
    "indexer.tail": ('get_compression_tail(l, "indexer")', lambda c, i, R: c.get_compression_tail(i, "indexer")[0]),
}


def _kv_rows(files, name, R):
    """qsa.k or qsa.v at layer 3, rows [0, R), from the set's prefill and decode files."""
    rows = torch.cat([t for _, t in _series(files, "L03", name)])
    return rows[:R]


def test_state_files_and_kv_rows_equal_a_fresh_run_of_the_cache(captured, teacher, cfg):
    from ttiom_qwen4_teacher.golden import capture

    set_dir = captured / "model" / "tiny"
    manifest = json.loads((set_dir / "manifest.json").read_text())
    assert {k: v[0] for k, v in GETTERS.items()} == {k: manifest["cache_layout"][k]["get"] for k in GETTERS}
    files, state = _files(set_dir), _files(set_dir, state=True)
    decode = json.loads((set_dir / "ids.json").read_text())["decode"]
    teacher.configure()
    resolved = plans.resolve(plans.PLANS["tiny"], cfg)
    checked = []
    for _, _, _, end, _, cache in capture.run_calls(teacher, resolved, decode=decode):
        if end not in manifest["state_at"]:
            continue
        layer3 = cache.layers[3]
        assert torch.equal(_kv_rows(files, "qsa.k", end), layer3.keys[0, :, :end].transpose(0, 1))
        assert torch.equal(_kv_rows(files, "qsa.v", end), layer3.values[0, :, :end].transpose(0, 1))
        for layer in range(4):
            tensors = state[f"state/{end:05d}/L{layer:02d}.safetensors"][0]
            for name, t in tensors.items():
                assert torch.equal(t, GETTERS[name][1](cache, layer, end)), (end, layer, name)
        checked.append(end)
    assert checked == [16, 48, 51]


def test_a_cache_restored_at_16_reproduces_the_rest_of_the_set_bitwise(captured, teacher, cfg):
    from ttiom_qwen4_teacher import golden
    from ttiom_qwen4_teacher.golden import capture

    set_dir = captured / "model" / "tiny"
    files, state = _files(set_dir), _files(set_dir, state=True)
    decode = json.loads((set_dir / "ids.json").read_text())["decode"]
    teacher.configure()
    resolved = plans.resolve(plans.PLANS["tiny"], cfg)
    cache = golden.restore(set_dir, 16, teacher.model)
    assert cache.get_seq_length() == 16
    rec = capture.Recorder(teacher, resolved, start=16)
    got: dict = {}
    ends = []
    try:
        for phase, step, start, end, hidden, c in capture.run_calls(teacher, resolved, decode=decode, cache=cache):
            assert rec.call == (phase, step, start, end)
            capture._after_call(teacher, rec, hidden, c)
            for key, points in rec.buffers.items():
                for name, parts in points.items():
                    got.setdefault((key, name), []).extend(parts)
            rec.buffers.clear()
            if end in (48, 51):
                for f, tensors in capture.state_tensors(c, resolved, end):
                    for name, t in tensors.items():
                        assert torch.equal(t, state[f.relpath][0][name]), (f.relpath, name)
            ends.append(end)
    finally:
        rec.remove()
    assert ends == [48, 49, 50, 51]
    for (key, name), parts in got.items():
        stem = "top" if key == "top" else f"L{key:02d}"
        # per file (indexer.scores' width is its file's): the rows from 16
        want = [t[max(0, 16 - first) :] for first, t in _series(files, stem, name)]
        assert len(parts) == len(want) and all(map(torch.equal, parts, want)), (stem, name)
    held = {(f.layer, p) for f in resolved.files() for p, first in f.select.items() if first < 51}
    assert got.keys() == held


def test_sparse_rows_select_budget_over_4_blocks(captured, text):
    files = _files(captured / "model" / "tiny")
    parts = _series(files, "L03", "indexer.topk")
    budget, ratio = text["indexer_budget"], text["indexer_compress_ratio"]
    seen = 0
    for first, t in parts:
        for i, row in enumerate(t):
            p = first + i
            if p < 19:
                continue
            picked = row[:budget]
            blocks = set((picked[picked >= 0] // ratio).tolist())
            assert len(blocks) == budget // ratio < (p + 1) // ratio, (p, row)
            seen += 1
    assert seen == 51 - plans.TINY_ALL_FROM >= 4


def test_indexer_scores_of_an_earlier_call_are_padded_to_the_files_width(teacher, cfg, tmp_path):
    tiny = plans.PLANS["tiny"]
    plan = dataclasses.replace(tiny, rules=(plans.Rule(("indexer.scores",), (3,)), plans.Rule(("top",))))
    files = _files(_capture(teacher, plans.resolve(plan, cfg), tmp_path))
    scores = files["prefill/L03.safetensors"][0]["indexer.scores"]
    assert scores.shape == (48, 12) and torch.isfinite(scores).all()
    assert not scores[:16, 4:].any() and scores[:16, :4].any() and scores[16:, 4:].any()
    assert files["decode/02/L03.safetensors"][0]["indexer.scores"].shape == (1, 13)


def _registered():
    from ttiom_qwen4_teacher import qsa

    qsa.register()  # what Teacher.configure does first; idempotent
    return _originals()


ORIGINALS = _registered()  # at collection, before any capture


def test_a_golden_run_and_a_failed_capture_leave_the_functions_and_the_forward_as_before(
    captured, teacher, cfg, make_ids, tmp_path, monkeypatch
):
    from ttiom import refdata

    teacher.configure()
    ids = make_ids(24, seed=5)
    assert all(a is b for a, b in zip(_originals(), ORIGINALS, strict=True))
    plain = torch.cat([h for _, h in teacher.forward(ids, 16)])
    _capture(teacher, plans.resolve(plans.PLANS["tiny"], cfg), tmp_path / "ok")
    assert all(a is b for a, b in zip(_originals(), ORIGINALS, strict=True))
    assert torch.equal(torch.cat([h for _, h in teacher.forward(ids, 16)]), plain)

    def boom(*a, **k):
        raise RuntimeError("injected")

    monkeypatch.setattr(refdata.SetWriter, "add", boom)
    with pytest.raises(RuntimeError, match="injected"):
        _capture(teacher, plans.resolve(plans.PLANS["tiny"], cfg), tmp_path / "failed")
    monkeypatch.undo()
    assert all(a is b for a, b in zip(_originals(), ORIGINALS, strict=True))
    assert torch.equal(torch.cat([h for _, h in teacher.forward(ids, 16)]), plain)


def _sums(root):
    return (root / "SHA256SUMS").read_text()


def test_reruns_skip_or_replace_and_a_failed_force_keeps_the_old_set(teacher, tiny, tmp_path, monkeypatch, capsys):
    from ttiom import refdata

    from ttiom_qwen4_teacher import cli
    from ttiom_qwen4_teacher.golden import capture

    root = tmp_path / "refdata-qwen4"
    argv = ["golden", "model", "--sets", "tiny", "--ceiling", "bf16", "--root", str(root), "--checkpoint", str(tiny)]
    monkeypatch.setattr(cli, "_load", lambda checkpoint: teacher)
    assert cli.main(argv) == 0
    before, old = _sums(root), (root / "model" / "tiny" / "manifest.json").stat().st_ino
    monkeypatch.setattr(cli, "_load", _no_load)
    capsys.readouterr()
    assert cli.main(argv) == 0
    assert "skipped" in capsys.readouterr().out and _sums(root) == before

    real = capture.capture_set

    def failing(*a, **k):
        real(*a, **k)
        raise RuntimeError("injected")

    monkeypatch.setattr(cli, "_load", lambda checkpoint: teacher)
    monkeypatch.setattr(capture, "capture_set", failing)
    assert cli.main([*argv, "--force"]) == 1
    assert _sums(root) == before and refdata.verify(root) == N_FILES
    assert (root / "model" / "tiny" / "manifest.json").stat().st_ino == old
    assert not (root / "model" / "tiny.tmp").exists()
    monkeypatch.setattr(capture, "capture_set", real)
    assert cli.main([*argv, "--force"]) == 0
    assert refdata.verify(root) == N_FILES
    assert (root / "model" / "tiny" / "manifest.json").stat().st_ino != old  # the new set's own file


# the ceiling report


@pytest.fixture(scope="module")
def fp32_set(teacher, cfg, tmp_path_factory):
    """One fp32 capture of `tiny` with its held values: (resolved, set_dir, held)."""
    from ttiom_qwen4_teacher.golden import ceiling

    resolved = plans.resolve(plans.PLANS["tiny"], cfg)
    held = ceiling.Held(resolved)
    root = tmp_path_factory.mktemp("fp32-set")
    from ttiom import refdata

    from ttiom_qwen4_teacher.golden import capture

    writer = refdata.SetWriter("model/tiny", root=root, source="teacher")
    try:
        writer.finish(capture.capture_set(teacher, resolved, writer, ceiling="bf16", held=held))
    except BaseException:
        writer.abort()
        raise
    return resolved, root / "model" / "tiny", held


def test_held_values_cover_every_position_and_equal_the_sets_rows(fp32_set, text):
    resolved, set_dir, held = fp32_set
    files = _files(set_dir)
    assert held.bytes() == resolved.held_bytes()
    widths = {"in": text["hc_count"] * text["hidden_size"], "router.picks": text["num_experts_per_tok"]}
    widths["indexer.topk"] = text["indexer_budget"] + text["indexer_compress_ratio"] - 1
    for layer in range(4):
        names = ("in", "router.picks") + (("indexer.topk",) if layer == 3 else ())
        assert resolved.held_points(layer) == names
        for name in names:
            t = held.rows(layer, name, 0, 51)
            assert t.shape == (51, widths[name]) and t.dtype == sites.POINTS[name].dtype, (layer, name)
            for first, rows in _series(files, f"L{layer:02d}", name):
                assert torch.equal(t[first : first + rows.size(0)], rows), (layer, name, first)


def test_l1_held_values_stay_under_4_gib():
    from ttiom_qwen4_teacher.golden import ceiling

    config = _real_config()
    try:
        long = plans.long_ids_file()
    except LookupError:
        pytest.skip("no TTIOM_DATA_DIR")
    if not long.exists():
        pytest.skip(f"no {long}")
    assert plans.resolve(plans.PLANS["l1"], config).held_bytes() <= ceiling.HELD_LIMIT == 4 * 2**30


def _float_points(mode_report):
    for phase, layers in mode_report["points"].items():
        for layer, pts in layers.items():
            for name, m in pts.items():
                yield phase, layer, name, m


def _held_entries(resolved, mode):
    """(phase, layer, point) where the set holds a compared point."""
    out = set()
    for f in resolved.files():
        phase = "prefill" if f.phase == "prefill" else f"decode/{f.step:02d}"
        for name in f.select:
            if name in {"ids", "engram.ids", "argmax", "logits"} or (name == "in" and mode == "per-layer"):
                continue
            out.add((phase, str(f.layer), name))
    return out


@pytest.mark.parametrize("mode", ["per-layer", "free"])
def test_at_fp32_both_modes_reproduce_the_capture(fp32_set, teacher, mode):
    from ttiom_qwen4_teacher import Precision
    from ttiom_qwen4_teacher.golden import ceiling

    resolved, set_dir, held = fp32_set
    try:
        rep = ceiling.run_mode(teacher, resolved, set_dir, held, mode, Precision("fp32"))
    finally:
        teacher.configure()
    assert rep["forced"] == (["in", "router.picks", "indexer.topk"] if mode == "per-layer" else [])
    seen = set()
    for phase, layer, name, m in _float_points(rep):
        seen.add((phase, layer, name))
        assert m["rows"] > 0, (phase, layer, name)
        if "unequal" in m:
            assert m["unequal"] == 0 and m["untied"] == 0 and m["gap"] == 0, (phase, layer, name, m)
        else:
            assert m["rel_l2"] == 0 and m["max_abs"] == 0, (phase, layer, name, m)
    assert seen == _held_entries(resolved, mode)
    assert rep["logits"].keys() == {"prefill", "decode/00", "decode/01", "decode/02", "decode"}
    for key, e in rep["logits"].items():
        assert set(e["kl"]) == {0.0} and set(e["top1"]) == {1}, key
        assert e["confident_top1_agreement"] == 1 or e["confident"] == 0
    assert rep["logits"]["decode"]["positions"] == [48, 49, 50]
    assert rep["logits"]["prefill"]["positions"] == list(range(48))


def test_per_layer_reports_the_runs_own_indexer_choices_and_uses_the_held_ones(fp32_set, teacher, cfg):
    from ttiom_qwen4_teacher import Precision
    from ttiom_qwen4_teacher.golden import ceiling

    resolved, set_dir, held = fp32_set
    teacher.configure()
    forward = teacher.model.model.forward
    perturb = sites.attach(teacher, 3, "indexer.scores", lambda v: -v)  # before the selection: other blocks
    try:
        rep = ceiling.run_mode(teacher, resolved, set_dir, held, "per-layer", Precision("fp32"))
    finally:
        perturb.remove()
        teacher.configure()
    for phase, layer3 in rep["points"].items():
        topk = layer3["3"]["indexer.topk"]
        assert topk["unequal"] > 0 and topk["untied"] > 0 and topk["gap"] > 0, (phase, topk)
        assert layer3["3"]["qsa.attn"]["rel_l2"] == 0 and layer3["3"]["out"]["rel_l2"] == 0, phase
    assert all("forward" not in vars(sites._module(teacher, i, "mlp.gate")) for i in range(4))
    assert teacher.model.model.forward == forward
    assert all(a is b for a, b in zip(_originals(), ORIGINALS, strict=True))


def test_per_layer_feeds_each_layer_its_held_input_and_the_held_picks(fp32_set, teacher, text):
    import copy

    from ttiom_qwen4_teacher import Precision
    from ttiom_qwen4_teacher.golden import ceiling

    resolved, set_dir, held = fp32_set
    changed = copy.copy(held)
    changed.tensors = dict(held.tensors)
    changed.tensors[(2, "in")] = held.tensors[(2, "in")] * 1.5 + 0.25  # not a pure scale: the norms would undo it
    changed.tensors[(0, "router.picks")] = (held.tensors[(0, "router.picks")] + 1) % text["num_experts"]
    try:
        rep = ceiling.run_mode(teacher, resolved, set_dir, changed, "per-layer", Precision("fp32"))
    finally:
        teacher.configure()
    for phase, layers in rep["points"].items():
        assert all(m.get("rel_l2", 0) == 0 and m.get("unequal", 0) == 0 for m in layers["1"].values()), phase
        assert all(m["rel_l2"] > 0 for n, m in layers["2"].items() if n != "router.picks"), phase
        assert all(m.get("rel_l2", 0) == 0 and m.get("unequal", 0) == 0 for m in layers["3"].values()), phase
        assert layers["0"]["router.picks"]["unequal"] == 0, phase  # the run's own picks are reported
        assert layers["0"]["routed.out"]["rel_l2"] > 0, phase  # the held picks drove the experts
    # the held picks in reverse order: the same experts, each with its own weight, so `routed.out` stays exact only
    # if the weights are gathered at the held picks and paired with them
    changed.tensors = dict(held.tensors)
    changed.tensors[(0, "router.picks")] = held.tensors[(0, "router.picks")].flip(-1)
    try:
        rep = ceiling.run_mode(teacher, resolved, set_dir, changed, "per-layer", Precision("fp32"))
    finally:
        teacher.configure()
    for phase, layers in rep["points"].items():
        assert layers["0"]["router.picks"]["unequal"] == 0 and layers["0"]["routed.out"]["rel_l2"] == 0, phase
        assert layers["0"]["router.weights"]["rel_l2"] > 0, phase  # in the held order


REPORT_KEYS = {
    "format", "set", "ceiling", "golden", "qsa", "n_tokens", "n_decode", "calls", "logits_rows", "tie_tol",
    "confident_margin", "modes",
}  # fmt: skip
LOGITS_KEYS = {
    "positions", "kl", "top1", "margin", "mean_kl", "max_kl", "top1_agreement", "confident",
    "confident_top1_agreement",
}  # fmt: skip


FLOAT_KEYS = {"rows", "rel_l2", "max_abs"}
SET_KEYS = {"rows", "unequal", "untied", "gap"}


def _report(root, name="tiny.json"):
    return json.loads((root / "reports" / "ceiling" / name).read_text())


def test_the_ceiling_report_layout(captured, capsys):
    from ttiom_qwen4_teacher import cli

    d = captured / "reports" / "ceiling"
    assert sorted(p.name for p in d.iterdir()) == ["manifest.json", "tiny.json"]
    assert d.stat().st_mode & 0o777 == 0o555
    assert all(p.stat().st_mode & 0o777 == 0o444 for p in d.iterdir())
    rep = _report(captured)
    assert rep.keys() == REPORT_KEYS
    assert (rep["format"], rep["set"], rep["ceiling"], rep["golden"], rep["qsa"]) == (
        1,
        "tiny",
        "bf16",
        "fp32",
        "sparse",
    )
    assert (rep["n_tokens"], rep["n_decode"], rep["calls"], rep["logits_rows"]) == (48, 3, [[0, 16], [16, 48]], [0, 51])
    assert rep["tie_tol"] == {"router.picks": 0.0, "indexer.topk": 0.01} and rep["confident_margin"] == 1.0
    assert list(rep["modes"]) == ["per-layer", "free"]
    for mode, m in rep["modes"].items():
        assert m.keys() == {"forced", "wall_seconds", "points", "logits"}, mode
        assert m["points"].keys() == {"prefill", "decode/00", "decode/01", "decode/02"}
        assert m["points"]["prefill"].keys() == {"0", "1", "2", "3", "top"}
        assert m["points"]["prefill"]["top"].keys() == {"embed", "final.x"}
        assert m["logits"].keys() == {"prefill", "decode/00", "decode/01", "decode/02", "decode"}
        assert all(e.keys() == LOGITS_KEYS for e in m["logits"].values())
        for phase, layer, name, metrics in _float_points(m):
            keys = SET_KEYS if name in ("router.picks", "indexer.topk") else FLOAT_KEYS
            assert metrics.keys() == keys, (mode, phase, layer, name)
    assert rep["modes"]["per-layer"]["forced"] == ["in", "router.picks", "indexer.topk"]
    assert rep["modes"]["free"]["forced"] == [] and "in" in rep["modes"]["free"]["points"]["prefill"]["2"]
    assert "in" not in rep["modes"]["per-layer"]["points"]["prefill"]["2"]
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest.keys() >= {
        "format", "ceiling", "findings", "matches_findings", "sets", "peak_gpu_bytes", "peak_host_bytes", "argv",
        "tool", "checkpoint", "versions", "load",
    }  # fmt: skip
    assert manifest["findings"] == {
        "issue": "007-QWEN4-35B/CEILING", "file": "findings.md", "precision": "bf16+fp32:hc,qsa,indexer,router",
    }  # fmt: skip
    assert (manifest["format"], manifest["ceiling"], manifest["matches_findings"]) == (1, "bf16", False)
    assert manifest["sets"].keys() == {"tiny"} and manifest["sets"]["tiny"]["file"] == "tiny.json"
    assert manifest["sets"]["tiny"]["held_bytes"] == 51 * 4 * (256 * 4 + 2 * 8) + 51 * 19 * 4
    assert "ttiom_commit" in manifest["versions"]
    assert cli.main(["golden", "verify", "--root", str(captured)]) == 0
    assert f"{N_FILES} files verified" in capsys.readouterr().out


def _writable_copy(root, out):
    shutil.copytree(root, out)
    for p in [out, *out.rglob("*")]:
        p.chmod(0o755 if p.is_dir() else 0o644)
    return out


def test_verify_fails_on_a_set_without_its_report(captured, tmp_path, capsys):
    from ttiom import refdata

    from ttiom_qwen4_teacher import cli

    copy = _writable_copy(captured, tmp_path / "copy")
    (copy / "reports" / "ceiling" / "tiny.json").unlink()
    sums = copy / "SHA256SUMS"
    sums.write_text("".join(x for x in sums.read_text().splitlines(True) if "reports/ceiling/tiny.json" not in x))
    for p in [*(copy / "model").rglob("*"), *(copy / "reports").rglob("*")]:
        p.chmod(0o555 if p.is_dir() else 0o444)
    for p in (copy / "model" / "tiny", copy / "reports" / "ceiling"):
        p.chmod(0o555)
    assert refdata.verify(copy) == N_FILES - 1  # the store itself is consistent
    assert cli.main(["golden", "verify", "--root", str(copy)]) == 1
    assert "reports/ceiling/tiny.json" in capsys.readouterr().err


def test_another_ceiling_on_a_root_is_refused_before_the_load(captured, tiny, monkeypatch, capsys):
    from ttiom_qwen4_teacher import cli

    monkeypatch.setattr(cli, "_load", _no_load)
    argv = ["golden", "model", "--sets", "tiny", "--root", str(captured), "--checkpoint", str(tiny)]
    before = _sums(captured)
    assert cli.main([*argv, "--ceiling", "bf16+fp32:hc"]) == 1  # checked before the skip: nothing to skip it
    assert "bf16" in capsys.readouterr().err and _sums(captured) == before
    assert cli.main([*argv, "--ceiling", "bf16"]) == 0  # the same ceiling: present, skipped
    assert "skipped" in capsys.readouterr().out


def test_a_set_without_its_report_is_redone_not_skipped(captured, teacher, tiny, tmp_path, monkeypatch, capsys):
    from ttiom_qwen4_teacher import cli

    copy = _writable_copy(captured, tmp_path / "copy")
    report = copy / "reports" / "ceiling" / "tiny.json"
    report.unlink()
    sums = copy / "SHA256SUMS"
    sums.write_text("".join(x for x in sums.read_text().splitlines(True) if "reports/ceiling/tiny.json" not in x))
    monkeypatch.setattr(cli, "_load", lambda checkpoint: teacher)
    argv = ["golden", "model", "--sets", "tiny", "--ceiling", "bf16", "--root", str(copy), "--checkpoint", str(tiny)]
    try:
        assert cli.main(argv) == 0
    finally:
        teacher.configure()
    assert "skipped" not in capsys.readouterr().out
    assert report.stat().st_mode & 0o777 == 0o444 and _report(copy).keys() == REPORT_KEYS
    assert cli.main(["golden", "verify", "--root", str(copy)]) == 0
    for p in [copy, *copy.rglob("*")]:
        p.chmod(0o755 if p.is_dir() else 0o644)  # tmp_path stays removable


def test_held_values_over_4_gib_are_refused_before_the_load(tiny, tmp_path, monkeypatch, capsys):
    from ttiom_qwen4_teacher import cli

    monkeypatch.setattr(cli, "_load", _no_load)
    monkeypatch.setattr(plans.Resolved, "held_bytes", lambda self: 4 * 2**30 + 1)
    root = tmp_path / "root"
    argv = ["golden", "model", "--sets", "tiny", "--ceiling", "bf16", "--root", str(root), "--checkpoint", str(tiny)]
    assert cli.main(argv) == 1
    assert "held" in capsys.readouterr().err and not root.exists()


# float points exact at bf16 by construction, with the reason, per mode
# ((layer, point): reason) per mode
_LOOKUPS = {
    ("top", "embed"): "embed_tokens' lookup of the bf16 table, the same ids",
    ("1", "engram.rows"): "the n-gram table's bf16 lookup, the same ids (the table stays bf16 at any precision)",
}
EXACT_AT_BF16 = {
    "per-layer": _LOOKUPS,
    "free": _LOOKUPS | {("0", "in"): "the embedding rows, copied into the hc streams"},
}


def test_at_bf16_every_float_point_differs_and_the_sets_and_logits_are_measured(captured):
    rep = _report(captured)
    for mode, m in rep["modes"].items():
        zero = set()
        for phase, layer, name, metrics in _float_points(m):
            assert metrics["rows"] > 0, (mode, phase, layer, name)
            if "unequal" in metrics:
                continue
            assert isinstance(metrics["rel_l2"], float) and math.isfinite(metrics["rel_l2"]), (mode, phase, name)
            if metrics["rel_l2"] == 0:
                zero.add((layer, name))
        assert zero == set(EXACT_AT_BF16[mode]), (mode, sorted(zero))
        sets = {(layer, n) for _, layer, n, x in _float_points(m) if "unequal" in x}
        assert sets == {(str(i), "router.picks") for i in range(4)} | {("3", "indexer.topk")}, mode
        for key in ("prefill", "decode"):
            e = m["logits"][key]
            assert math.isfinite(e["mean_kl"]) and math.isfinite(e["top1_agreement"]), (mode, key)


def test_the_margin_is_the_golden_top1_minus_top2_and_confident_counts_over_1_nat(captured):
    files = _files(captured / "model" / "tiny")
    gold = torch.cat([t for _, t in _series(files, "top", "logits")])
    two = gold.double().topk(2, dim=-1).values
    margin = (two[:, 0] - two[:, 1]).tolist()
    rep = _report(captured)
    for mode, m in rep["modes"].items():
        for key, e in m["logits"].items():
            assert e["margin"] == [margin[p] for p in e["positions"]], (mode, key)
            confident = [t for t, x in zip(e["top1"], e["margin"], strict=True) if x > rep["confident_margin"]]
            assert e["confident"] == len(confident), (mode, key)
            want = sum(confident) / len(confident) if confident else "nan"
            assert e["confident_top1_agreement"] == want, (mode, key)
            assert e["top1_agreement"] == sum(e["top1"]) / len(e["top1"])
        assert m["logits"]["prefill"]["confident"] > 0, mode  # the tiny model has confident positions


# keys of the committed fixture's manifests and reports that depend on the run, not the code (dropped recursively)
PROVENANCE = {"wall_seconds", "versions", "argv", "load", "peak_gpu_bytes", "peak_host_bytes"}


def _without_provenance(x):
    if isinstance(x, dict):
        out = {k: _without_provenance(v) for k, v in x.items() if k not in PROVENANCE}
        if "dir" in out and "config_sha256" in out:  # checkpoint.dir
            del out["dir"]
        return out
    if isinstance(x, list):
        return [_without_provenance(v) for v in x]
    return x


def test_the_committed_golden_tiny_is_current(captured):
    """test/data/qwen4/golden-tiny/ against `captured` (the same command on the session's tiny checkpoint, 1 thread).
    Regenerate it with docs/REFDATA.md § Qwen golden data › Ceiling report's command."""
    from safetensors import safe_open

    from ttiom_qwen4_teacher import REPO

    committed = REPO / "test" / "data" / "qwen4" / "golden-tiny"

    def listing(root):
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    assert listing(committed) == listing(captured)
    for rel in listing(captured):
        a, b = committed / rel, captured / rel
        if rel.endswith(".safetensors"):
            with safe_open(a, "pt") as fa, safe_open(b, "pt") as fb:
                assert sorted(fa.keys()) == sorted(fb.keys()), rel
                assert all(torch.equal(fa.get_tensor(k), fb.get_tensor(k)) for k in fa.keys()), rel
                ma, mb = fa.metadata(), fb.metadata()
                assert ma.pop("commit") and mb.pop("commit") and ma == mb, rel
        elif rel.endswith(".json"):
            got, want = json.loads(b.read_text()), json.loads(a.read_text())
            assert _without_provenance(want) == _without_provenance(got), rel
        else:
            assert rel == "SHA256SUMS"  # not compared: the files carry the commit
