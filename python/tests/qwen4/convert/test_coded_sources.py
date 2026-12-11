# SPDX-License-Identifier: Apache-2.0
"""A checkpoint with an expert-only shard, as Qwen's real one has 9: the Device Pack never reads it, the Coded Packs
do. The same-model check compares only the shards both entries name (docs/formats.md § Coded Pack, Keys), and
coded-pack-bfp8 takes a shard either entry lists (§ Manifest, Adding the BFP8_b Coded Pack). The mini directory is
built once for the module (hollow headers, nothing reserved, as test_coded_bfp8.py); the refusals edit a copied
manifest in directories of links."""

import json
import re
from pathlib import Path

import pytest

from ttiom.convert import build, coded_bfp8, step, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert.gguf import cs_file
from ttiom.convert.step import BuildError
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import testing

from ...convert import checks, forked
from .test_coded_bfp8 import _cli, _link_model

S = testing.DEFAULT_SHAPE
SHAPE = verify.ModelShape(
    layers=S.layers, experts=S.experts, hidden=S.hidden, intermediate=S.intermediate, ista_tensors=0
)
MANIFEST, PACK, CODED, BFP8 = "manifest.json", "device-pack.gguf", "coded-pack.gguf", "coded-pack-bfp8.gguf"
NONLAYER, MIXED, EXPERTS = (f"model-0000{i}-of-00003.safetensors" for i in (1, 2, 3))

forkserver_workers = forked.forkserver_workers("ttiom.convert.build", "ttiom.qwen4.convert.rules")


@pytest.fixture(scope="module", autouse=True)
def hollow():
    """Headers hollow and nothing reserved, for build and the step alike (test_coded_bfp8.py's)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttgguf, "write_header", write_hollow_header)
        mp.setattr(build, "fallocate", lambda path, size: None)
        mp.setattr(step, "fallocate", lambda path, size: None)
        yield


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen4-expert-shard") / "checkpoint"
    testing.write_mini_checkpoint(d, expert_shard=True)
    testing.write_expert_stats(d.parent / "expert-stats")
    testing.write_mini_profile(d.parent / "usage-profile.shipped")
    return d


# ~2.2 MiB: the directory, hollow, built once for the module (its quick check runs at the end of build).
@pytest.fixture(scope="module")
def base(checkpoint):
    model = checkpoint.parent / "model"
    with testing.pinned(checkpoint):
        build.build(
            checkpoint,
            model,
            2,
            False,
            dirs={"expert-stats": checkpoint.parent / "expert-stats"},
            profile=checkpoint.parent / "usage-profile.shipped",
        )
    return model


# ~0.25 MiB: the step on links of base.
@pytest.fixture(scope="module")
def result(base, checkpoint, tmp_path_factory) -> Path:
    model = _link_model(tmp_path_factory.mktemp("expert-shard-bfp8") / "model", base)
    assert _cli(model, checkpoint, "--jobs", "2") == 0
    return model


def _entry(manifest: dict, name: str) -> dict:
    return next(f for f in manifest["files"] if f["name"] == name)


def _sources(manifest: dict, name: str) -> dict[str, int]:
    return {s["name"]: s["size"] for s in _entry(manifest, name)["sources"]}


def _snapshot(model: Path) -> dict:
    return {p.name: (cs_file(p).hex(), p.stat().st_mtime_ns) for p in sorted(model.iterdir())}


def test_the_checkpoint_has_an_expert_only_shard(checkpoint):
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    p = testing.PREFIX
    assert weight_map[f"{p}embed_tokens.weight"] == NONLAYER
    assert weight_map[f"{p}layers.0.mlp.experts.gate_up_proj"] == MIXED
    assert weight_map["mtp.layers.0.mlp.experts.down_proj"] == MIXED
    assert {n for n, s in weight_map.items() if s == EXPERTS} == {
        f"{p}layers.{la}.mlp.experts.{w}" for la in range(1, S.layers) for w in ("gate_up_proj", "down_proj")
    }


def test_the_coded_pack_reads_a_shard_the_device_pack_does_not(base):
    m = json.loads((base / MANIFEST).read_text())
    assert sorted(_sources(m, PACK)) == [NONLAYER, MIXED]
    assert sorted(_sources(m, CODED)) == [MIXED, EXPERTS]


def test_the_build_passes_the_full_check(base):
    assert (base / MANIFEST).exists()
    verify.full_check(base, shape=SHAPE, threads=2)


def test_coded_pack_bfp8_takes_it_and_passes_the_full_check(result):
    m = json.loads((result / MANIFEST).read_text())
    assert _sources(m, BFP8) == _sources(m, CODED)
    assert verify.full_check(result, shape=SHAPE, threads=2).files == 5


def test_a_shared_source_of_another_size_fails_the_quick_check_naming_both_sizes(base):
    m = json.loads((base / MANIFEST).read_text())
    size = _sources(m, PACK)[MIXED]
    for s in _entry(m, CODED)["sources"]:
        if s["name"] == MIXED:
            s["size"] += 1
    with checks.raised(verify.VerifyError) as e:
        verify.quick_check(base, manifest=m, shape=SHAPE)
    assert e.value.file == CODED
    for part in (MANIFEST, MIXED, f"{size + 1} B", f"{size} B", "another model"):
        assert part in str(e.value), part


def _edited(tmp_path: Path, base: Path, edit) -> Path:
    model = _link_model(tmp_path / "model", base)
    m = json.loads((model / MANIFEST).read_text())
    edit(m)
    (model / MANIFEST).write_text(json.dumps(m))
    return model


def _resize(name: str, shard: str, by: int):
    def edit(m):
        for s in _entry(m, name)["sources"]:
            if s["name"] == shard:
                s["size"] += by

    return edit


def _drop(name: str, shard: str):
    def edit(m):
        e = _entry(m, name)
        e["sources"] = [s for s in e["sources"] if s["name"] != shard]

    return edit


@pytest.mark.parametrize(
    "edit, words",
    [
        (_drop(CODED, EXPERTS), [EXPERTS, "{size} B", "neither", PACK, CODED, MANIFEST]),
        (_resize(CODED, EXPERTS, 1), [EXPERTS, "{size} B", "{size1} B", CODED, MANIFEST]),
        (_resize(PACK, MIXED, 1), [MIXED, "{size} B", "{size1} B", PACK, MANIFEST]),
    ],
    ids=["listed-by-neither", "coded-pack-size", "device-pack-size"],
)
def test_belongs_refuses_a_shard_listed_by_neither_or_at_another_size(base, checkpoint, tmp_path, edit, words):
    model = _edited(tmp_path, base, edit)
    shard = words[0]
    size = (checkpoint / shard).stat().st_size
    before = _snapshot(model)
    with checks.raised(BuildError) as e, testing.pinned(checkpoint):
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    for w in words:
        w = w.format(size=size, size1=size + 1)
        assert re.search(re.escape(w), str(e.value)), (w, str(e.value))
    assert _snapshot(model) == before
