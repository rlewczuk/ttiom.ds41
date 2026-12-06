# SPDX-License-Identifier: Apache-2.0
"""Qwen golden capture on the tiny checkpoint on the CPU: the sites, the plans, the capture and the golden command."""

import dataclasses
import functools
import json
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
    "layer, name", [(3, "qsa.k"), (None, "logits"), (None, "ids"), (0, "engram.out"), (0, "embed"), (None, "out")]
)
def test_attach_refuses_what_is_not_a_hook_here(teacher, layer, name):
    with pytest.raises(ValueError):
        sites.attach(teacher, layer, name, lambda v: None)


# plans


@pytest.fixture(scope="module")
def cfg(tiny):
    """The tiny checkpoint's config.json text config."""
    return plans.text_config(tiny / "config.json")


def test_tiny_selects_core_at_every_layer_kv_at_qsa_engram_at_layer_1(cfg):
    r = plans.resolve(plans.PLANS["tiny"], cfg)
    for phase, first in (("prefill", 0), ("decode", 48)):
        for layer in range(4):
            want = CORE | (ENGRAM if layer == 1 else set()) | ({"qsa.k", "qsa.v"} if layer == 3 else set())
            assert r.select(phase, layer) == dict.fromkeys(sorted(want, key=list(sites.POINTS).index), first)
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
    assert r.estimate_bytes() == (38 + 1) * 256 * 4 + (8 + 1) * per_row_top


def _real_config():
    ck = os.environ.get("TTIOM_QWEN4_CHECKPOINT_DIR")
    if not ck or not os.path.exists(os.path.join(ck, "config.json")):
        pytest.skip("no TTIOM_QWEN4_CHECKPOINT_DIR")
    return plans.text_config(os.path.join(ck, "config.json"))


def test_s1_resolves_against_the_real_config():
    r = plans.resolve(plans.PLANS["s1"], _real_config())
    assert len(r.ids) == 96 and r.ids[63] == 248044
    assert r.estimate_bytes() <= r.plan.budget
    assert len(r.select("prefill", 3)) == len(CORE) + 2 and r.select("prefill", 1).keys() == CORE | ENGRAM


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
    assert r.select("prefill", 3) == {**dict.fromkeys(CORE, 2048), "qsa.k": 0, "qsa.v": 0}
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


@pytest.fixture(scope="module")
def captured(tiny, tmp_path_factory):
    """`golden model --sets tiny --ceiling bf16` on the CPU into its own root, through cli.main (one load)."""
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


def _files(set_dir):
    from safetensors import safe_open

    out = {}
    for path in sorted(set_dir.rglob("*.safetensors")):
        with safe_open(path, "pt") as f:
            out[path.relative_to(set_dir).as_posix()] = ({k: f.get_tensor(k) for k in f.keys()}, f.metadata())
    return out


FILES = [
    f"{d}/{s}.safetensors"
    for d in ("prefill", "decode/00", "decode/01", "decode/02")
    for s in ("L00", "L01", "L02", "L03", "top")
]


def test_layout(captured):
    from ttiom import refdata

    set_dir = captured / "model" / "tiny"
    assert sorted(_files(set_dir)) == sorted(FILES)
    assert sorted(p.name for p in set_dir.iterdir()) == ["decode", "ids.json", "manifest.json", "prefill"]
    manifest = json.loads((set_dir / "manifest.json").read_text())
    assert manifest.keys() >= {
        "set", "prompt", "calls", "plan", "select", "points", "logits_rows", "budget", "estimate_bytes", "bytes",
        "ceiling", "wall_seconds", "peak_gpu_bytes", "peak_host_bytes", "checkpoint", "precision", "qsa", "versions",
        "load", "argv",
    }  # fmt: skip
    assert not manifest.keys() & {"state_at", "absent", "derived", "cache_layout"}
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
    for p in [set_dir, *set_dir.rglob("*")]:
        assert p.stat().st_mode & 0o777 == (0o555 if p.is_dir() else 0o444), p
    sums = (captured / "SHA256SUMS").read_text().splitlines()
    assert sorted(line.split("  ")[1] for line in sums) == sorted(
        f"model/tiny/{f}" for f in [*FILES, "ids.json", "manifest.json"]
    )
    assert refdata.verify(captured) == len(FILES) + 2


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
        want = (
            top
            if key == "top"
            else shapes | (engram if key == 1 else {}) | ({"qsa.k": kv, "qsa.v": kv} if key == 3 else {})
        )
        assert tensors.keys() == want.keys(), rel
        rows = 48 if meta["phase"] == "prefill" else 1
        for name, t in tensors.items():
            assert tuple(t.shape) == (rows, *want[name]), (rel, name)
            assert t.dtype == (torch.int64 if name in ints else torch.float32), (rel, name)
            assert t.is_floating_point() is False or torch.isfinite(t).all(), (rel, name)
        for name in ("attn.post", "ffn.post"):
            if name in tensors:
                assert ((tensors[name] > 0) & (tensors[name] < 2)).all()
        phase, stem = meta["phase"], "top" if key == "top" else f"L{key:02d}"
        if meta["step"] in ("", "0"):
            assert manifest["select"][phase][stem] == r.select(phase, key)
        assert int(meta["first_pos"]) == min(r.select(phase, key).values()) + (int(meta["step"]) if meta["step"] else 0)


def test_the_estimate_is_the_bytes_written(captured, cfg):
    set_dir = captured / "model" / "tiny"
    written = sum(t.numel() * t.element_size() for ts, _ in _files(set_dir).values() for t in ts.values())
    manifest = json.loads((set_dir / "manifest.json").read_text())
    assert plans.resolve(plans.PLANS["tiny"], cfg).estimate_bytes() == written == manifest["estimate_bytes"]
    assert manifest["bytes"] == written <= manifest["budget"]


def _series(files, stem, name):
    """The point's rows over the prefill and decode files, in position order, and the files' first positions."""
    parts = [
        (int(m["first_pos"]), t[name]) for rel, (t, m) in sorted(files.items()) if rel.endswith(f"{stem}.safetensors")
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
                at = 0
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
    assert _sums(root) == before and refdata.verify(root) == len(FILES) + 2
    assert (root / "model" / "tiny" / "manifest.json").stat().st_ino == old
    assert not (root / "model" / "tiny.tmp").exists()
    monkeypatch.setattr(capture, "capture_set", real)
    assert cli.main([*argv, "--force"]) == 0
    assert refdata.verify(root) == len(FILES) + 2
    assert (root / "model" / "tiny" / "manifest.json").stat().st_ino != old  # the new set's own file
