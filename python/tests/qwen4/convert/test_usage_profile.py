# SPDX-License-Identifier: Apache-2.0
"""Qwen's Usage Profile role, required: a mini build includes it and passes verify; verify refuses a directory
without it or with a profile of another shape; ttiom-convert usage-profile adds or replaces it in a finished
directory and leaves the old manifest when its check fails. The headers are hollow and nothing is reserved (as
test_build.py's): the build writes ~2 MiB, and each case links its packs."""

import json
import shutil

import numpy as np
import pytest

from ttiom.convert import build, cli, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert import usage_profile as step
from ttiom.convert.gguf import cs_file
from ttiom.convert.step import BuildError
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import testing

from ...convert import forked

S = testing.DEFAULT_SHAPE
SHAPE = verify.ModelShape(
    layers=S.layers, experts=S.experts, hidden=S.hidden, intermediate=S.intermediate, ista_tensors=0
)
K = testing.text_config(S, 1)["num_experts_per_tok"]  # the mini Model's k
PROFILE, MANIFEST = "usage-profile.shipped", "manifest.json"

forkserver_workers = forked.forkserver_workers("ttiom.convert.build", "ttiom.qwen4.convert.rules")


@pytest.fixture(scope="module", autouse=True)
def hollow():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttgguf, "write_header", write_hollow_header)
        mp.setattr(build, "fallocate", lambda path, size: None)
        yield


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("qwen4-profile")
    checkpoint = root / "checkpoint"
    testing.write_mini_checkpoint(checkpoint)
    stats = testing.write_expert_stats(root / "expert-stats")
    profile = testing.write_mini_profile(root / "profile" / PROFILE)
    with testing.pinned(checkpoint):
        build.build(checkpoint, root / "model", 2, False, dirs={"expert-stats": stats}, profile=profile)
    return root


def _copy(built, tmp_path):
    """The built directory without its journal: the packs symlinked (no case writes them), the manifest and the
    profile copied."""
    model = tmp_path / "model"
    model.mkdir()
    for f in (built / "model").iterdir():
        if f.name in (MANIFEST, PROFILE):
            shutil.copy(f, model / f.name)
        elif f.name != ".ttiom-convert.journal":
            (model / f.name).symlink_to(f)
    return model


def _manifest(model):
    return json.loads((model / MANIFEST).read_text())


def _without_profile(model):
    m = _manifest(model)
    m["files"] = [f for f in m["files"] if f["name"] != PROFILE]
    (model / MANIFEST).write_text(json.dumps(m))
    (model / PROFILE).unlink()


def test_a_mini_build_includes_the_profile_and_passes_verify(built):
    model = built / "model"
    assert (model / PROFILE).read_bytes() == (built / "profile" / PROFILE).read_bytes()
    (entry,) = [f for f in _manifest(model)["files"] if f["name"] == PROFILE]
    assert (entry["role"], entry["covers"]) == ("usage-profile", "file")
    verify.full_check(model, shape=SHAPE, threads=2)


def test_verify_refuses_a_qwen_directory_without_the_profile(built, tmp_path):
    model = _copy(built, tmp_path)
    _without_profile(model)
    with pytest.raises(verify.VerifyError, match=f"no entry for {PROFILE}"):
        verify.quick_check(model, shape=SHAPE)


def test_verify_refuses_a_profile_of_another_shape_naming_it(built, tmp_path):
    model = _copy(built, tmp_path)
    testing.write_mini_profile(model / PROFILE, testing.MiniShape(experts=8))
    m = _manifest(model)
    for f in m["files"]:
        if f["name"] == PROFILE:
            f["size"] = (model / PROFILE).stat().st_size
    (model / MANIFEST).write_text(json.dumps(m))
    with pytest.raises(verify.VerifyError, match=f"{PROFILE}: experts 8, expected 4"):
        verify.quick_check(model, shape=SHAPE)


def test_the_step_adds_the_entry_to_a_directory_without_it(built, tmp_path):
    model = _copy(built, tmp_path)
    _without_profile(model)
    other = testing.write_mini_profile(tmp_path / "new" / PROFILE, seed=5)
    entry = step.install(model, other, shape=SHAPE, k=K)
    assert (model / PROFILE).read_bytes() == other.read_bytes()
    assert _manifest(model)["files"][-1] == entry
    assert entry["checksum"] == cs_file(other).hex() and entry["sources"][0]["name"] == PROFILE
    verify.full_check(model, shape=SHAPE, threads=2)


def test_the_step_replaces_the_entry_in_place(built, tmp_path):
    model = _copy(built, tmp_path)
    before = _manifest(model)
    other = testing.write_mini_profile(tmp_path / "new" / PROFILE, seed=5)
    step.install(model, other, shape=SHAPE, k=K)
    after = _manifest(model)
    assert [f["name"] for f in after["files"]] == [f["name"] for f in before["files"]]
    changed = [a["name"] for a, b in zip(after["files"], before["files"], strict=True) if a != b]
    assert changed == [PROFILE]
    assert {k: v for k, v in after.items() if k != "files"} == {k: v for k, v in before.items() if k != "files"}
    verify.full_check(model, shape=SHAPE, threads=2)


def test_a_profile_of_another_shape_is_refused_before_anything_changes(built, tmp_path):
    model = _copy(built, tmp_path)
    before = {p.name: p.read_bytes() for p in model.iterdir()}
    wrong = testing.write_mini_profile(tmp_path / "wrong" / PROFILE, testing.MiniShape(experts=8))
    with pytest.raises(BuildError, match="Qwen4-35B-A3B's shape: .*8 experts per layer, not 4"):
        step.install(model, wrong, shape=SHAPE, k=K)
    assert {p.name: p.read_bytes() for p in model.iterdir()} == before


def _unchanged_and_verifying(model, before):
    """The directory's files hold their bytes from before, and it passes its quick check."""
    assert {p.name: p.read_bytes() for p in model.iterdir()} == before
    verify.quick_check(model, shape=SHAPE)


def _write_profile(path, counts, k):
    from ttiom.qwen4.convert.rules import MODEL_NAME
    from ttiom.ref import usage_profile

    path.parent.mkdir(parents=True, exist_ok=True)
    tokens = int(counts[0].sum()) // k
    usage_profile.write(path, usage_profile.UsageProfile(counts, k, tokens, "test", MODEL_NAME))
    return path


def test_a_failed_check_leaves_the_directory_as_it_was(built, tmp_path, monkeypatch):
    model = _copy(built, tmp_path)
    before = {p.name: p.read_bytes() for p in model.iterdir()}

    def fail(*args, **kwargs):
        raise verify.VerifyError("engram.gguf", None, "broken")

    with monkeypatch.context() as m:
        m.setattr(verify, "full_check", fail)
        with pytest.raises(BuildError, match="engram.gguf: broken; manifest.json is unchanged"):
            step.install(model, testing.write_mini_profile(tmp_path / "new" / PROFILE, seed=5), shape=SHAPE, k=K)
    _unchanged_and_verifying(model, before)


def test_a_profile_with_rows_beyond_the_models_layers_is_refused_before_anything_changes(built, tmp_path):
    # usage_profile.check passes extra rows (the Drafter's); the Model Directory's profile has exactly its layers
    model = _copy(built, tmp_path)
    before = {p.name: p.read_bytes() for p in model.iterdir()}
    counts = np.full((S.layers + 1, S.experts), K * 10, np.uint64)
    extra = _write_profile(tmp_path / "extra" / PROFILE, counts, K)
    with pytest.raises(BuildError, match=f"{S.layers + 1} layers, not {S.layers}"):
        step.install(model, extra, shape=SHAPE, k=K)
    _unchanged_and_verifying(model, before)


def test_a_profile_whose_k_is_not_the_models_is_refused_before_anything_changes(built, tmp_path):
    model = _copy(built, tmp_path)
    before = {p.name: p.read_bytes() for p in model.iterdir()}
    counts = np.full((S.layers, S.experts), (K + 1) * 10, np.uint64)
    wrong = _write_profile(tmp_path / "k" / PROFILE, counts, K + 1)
    with pytest.raises(BuildError, match=f"k {K + 1}, but Qwen4-35B-A3B routes {K} experts per token"):
        step.install(model, wrong, shape=SHAPE, k=K)
    _unchanged_and_verifying(model, before)


def test_the_real_models_k_is_its_rules(monkeypatch):
    from ttiom.qwen4.convert.rules import RULES

    assert RULES.profile_k == 8


def test_the_cli_refuses_a_directory_without_a_manifest(tmp_path, capsys):
    profile = testing.write_mini_profile(tmp_path / PROFILE)
    assert cli.main(["usage-profile", "--model-dir", str(tmp_path / "none"), "--profile", str(profile)]) == 1
    assert "no manifest.json" in capsys.readouterr().err
