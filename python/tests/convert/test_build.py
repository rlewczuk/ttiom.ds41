# SPDX-License-Identifier: Apache-2.0
"""Tests for the portable MXFP4 GGUF builder, resume/restart, CLI, and standalone usage-profile."""

import gguf
import pytest

from ttiom.convert import build, cli, journal, plan
from ttiom.deepseek.convert import testing
from ttiom.ref import usage_profile as ref_usage_profile


def test_cli_help_exposes_expected_subcommands_only(capsys):
    rc = cli.main(["--help"])
    assert rc == 0
    out = capsys.readouterr().out
    for name in ("build", "verify", "usage-profile", "strata-profile"):
        assert name in out
    assert "host-pack" not in out


def test_cli_build_help_has_no_ista_or_model_dir(capsys):
    rc = cli.main(["build", "--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--checkpoint-dir" in out
    assert "--output" in out
    assert "--split-max-size" in out
    assert "--jobs" in out
    assert "--restart" in out
    assert "--ista-dir" not in out
    assert "--model-dir" not in out


@pytest.fixture(scope="module")
def tiny_checkpoint(cached_dir):
    return cached_dir("tiny_checkpoint", testing.write_tiny_checkpoint)


def test_build_single_file_and_multi_shard(tiny_checkpoint, tmp_path):
    single_out = tmp_path / "single.gguf"
    single_shards = build.build(tiny_checkpoint, single_out, split_max_size=0, jobs=2)
    assert single_shards == [single_out]
    assert not build.journal_path(single_out).exists()
    r = gguf.GGUFReader(single_out)
    assert r.get_field("general.architecture").contents() == "deepseek41"
    assert r.get_field("general.alignment").contents() == 4096
    assert r.get_field("split.count") is None

    multi_out = tmp_path / "multi.gguf"
    multi_shards = build.build(tiny_checkpoint, multi_out, split_max_size=128 << 10, jobs=2)
    assert len(multi_shards) > 1
    assert not build.journal_path(multi_out).exists()
    for i, path in enumerate(multi_shards):
        sr = gguf.GGUFReader(path)
        assert sr.get_field("split.no").contents() == i
        assert sr.get_field("split.count").contents() == len(multi_shards)
        if i > 0:
            assert sr.get_field("general.architecture") is None


def test_build_resume_produces_byte_identical_output_and_restart_rebuilds(tiny_checkpoint, tmp_path):
    fresh_out = tmp_path / "fresh.gguf"
    build.build(tiny_checkpoint, fresh_out, split_max_size=0, jobs=1)
    fresh_bytes = fresh_out.read_bytes()

    # Simulate an interrupted build: copy finished file, write a partial journal with half the tensors + torn tail
    resumed_out = tmp_path / "resumed.gguf"
    p = plan.make_plan(tiny_checkpoint, resumed_out, split_max_size=0)
    resumed_out.write_bytes(fresh_bytes)
    shard = p.shards[0]
    half = len(shard.tensors) // 2
    # Zero out the second half's tensor payloads to prove resume actually rewrites them
    with open(resumed_out, "r+b") as f:
        for t in shard.tensors[half:]:
            f.seek(t.offset)
            f.write(b"\x00" * t.spec.nbytes)

    jpath = build.journal_path(resumed_out)
    lines: list[journal.Line] = [journal.Header(shard.path.name)]
    for t in shard.tensors[:half]:
        lines.append(journal.Tensor(shard.path.name, t.index, t.spec.name, bytes(16)))
    journal.rewrite(jpath, p.plan_hash, lines)
    # Append a torn tail line
    with open(jpath, "ab") as f:
        f.write(b"tensor partial_torn_line")

    build.build(tiny_checkpoint, resumed_out, split_max_size=0, jobs=2)
    assert not jpath.exists()
    assert resumed_out.read_bytes() == fresh_bytes

    # --restart wipes prior outputs (even stale shards) and rebuilds cleanly
    stale_shard = tmp_path / "resumed-00001-of-00009.gguf"
    stale_shard.write_bytes(b"stale")
    build.build(tiny_checkpoint, resumed_out, split_max_size=0, jobs=1, restart=True)
    assert not stale_shard.exists()
    assert resumed_out.read_bytes() == fresh_bytes


def test_cli_usage_profile_standalone(tmp_path):
    src = testing.write_mini_profile(tmp_path / "src.profile")
    dst = tmp_path / "out" / "usage-profile.shipped"
    rc = cli.main(["usage-profile", "--profile", str(src), "--output", str(dst)])
    assert rc == 0
    assert dst.read_bytes() == src.read_bytes()
    ref_usage_profile.check(dst, testing.DEFAULT_SHAPE.layers, testing.DEFAULT_SHAPE.experts)


def test_build_parses_checkpoint_once_per_build(tiny_checkpoint, tmp_path, monkeypatch):
    from ttiom.convert import sources

    init_calls = 0
    orig_init = sources.Checkpoint.__init__

    def counting_init(self, *args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(sources.Checkpoint, "__init__", counting_init)
    out = tmp_path / "once.gguf"
    build.build(tiny_checkpoint, out, split_max_size=0, jobs=1)
    assert init_calls == 1


def test_build_cancels_queued_futures_on_worker_failure(tiny_checkpoint, tmp_path, monkeypatch):
    import concurrent.futures

    shutdown_calls: list[dict] = []
    real_executor = concurrent.futures.ProcessPoolExecutor

    class TrackingExecutor(real_executor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            shutdown_calls.append({"wait": wait, "cancel_futures": cancel_futures})
            return super().shutdown(wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", TrackingExecutor)

    # Copy tiny_checkpoint and corrupt one expert scale byte to 0xFF so a worker raises ValueError.
    bad_ckpt = tmp_path / "bad_ckpt"
    bad_ckpt.mkdir()
    for p in tiny_checkpoint.iterdir():
        if p.is_file():
            (bad_ckpt / p.name).write_bytes(p.read_bytes())
        elif p.is_dir():
            sub = bad_ckpt / p.name
            sub.mkdir()
            for sp in p.iterdir():
                (sub / sp.name).write_bytes(sp.read_bytes())

    from ttiom.convert import sources

    ckpt = sources.Checkpoint(bad_ckpt)
    scale_info = ckpt.tensors["layers.0.ffn.experts.0.w1.scale"]
    with open(bad_ckpt / scale_info.file, "r+b") as f:
        f.seek(scale_info.offset)
        f.write(b"\xff")

    out = tmp_path / "fail.gguf"
    with pytest.raises(ValueError, match="0xFF"):
        build.build(bad_ckpt, out, split_max_size=0, jobs=2)

    assert any(call["cancel_futures"] is True for call in shutdown_calls)
