# SPDX-License-Identifier: Apache-2.0
"""ttiom-ref profile trace, build, compare and all on a Qwen set (calibration.json model qwen4): the Teacher source
through a fake batch command, the in-place full run and its manifest.json, the Qwen checks of build, the refusals."""

import hashlib
import json

import numpy as np
import pytest

from ttiom.ref import cli, usage_profile
from ttiom.ref import traces as traces_mod
from ttiom.ref.profile import build, golden, models, plan, tracing

from .test_profile import FAKE, Control, write_set

QWEN = models.QWEN4
SHAPE = {"k": 8, "experts": 256, "model": "Qwen4-35B-A3B", "writer": "ttiom.ref teacher"}


def qwen_set(root, lengths, **kw):
    write_set(root, lengths, **kw)
    cal = json.loads((root / "calibration.json").read_text()) | {"model": "qwen4"}
    (root / "calibration.json").write_text(json.dumps(cal))
    return root


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The fake command writing Qwen-shaped traces, as the module's Teacher command; locks in tmp_path/locks."""
    locks = tmp_path / "locks"
    locks.mkdir()
    control = Control(tmp_path / "fake.json", lock_dir=str(locks), log=str(tmp_path / "fake.jsonl"), shape=SHAPE)
    control.save()
    monkeypatch.setenv("FAKE_GOLDEN", str(control.path))
    monkeypatch.setenv("TTIOM_LOCK_DIR", str(locks))
    monkeypatch.delenv("TTIOM_LOCKS_HELD", raising=False)
    monkeypatch.setattr(golden, "TEACHER", FAKE)
    return control


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data))
    return data


def _trace(tmp_path, **kw):
    lines = []
    out = tracing.trace(calibration_dir=tmp_path / "cal", kill_after_s=5, log=lines.append, **kw)
    return out, lines


# the Model table


def test_the_table_has_each_models_shape_and_rule():
    assert (QWEN.layers, QWEN.experts, QWEN.k, QWEN.weight_sum) == (40, 256, 8, 1.0)
    assert QWEN.name == "Qwen4-35B-A3B" and QWEN.sources == ("teacher",) and QWEN.max_document_tokens == 32_768
    assert models.of({"model": "qwen4"}) is QWEN and models.of({}) is models.DEEPSEEK
    assert build.default_out(QWEN) == build.CHECKOUT / "data/usage-profile-qwen4"
    with pytest.raises(ValueError, match="'llama'"):
        models.of({"model": "llama"})


def test_a_qwen_plan_takes_the_teacher_source_and_the_qwen_batch_rule(tmp_path):
    root = qwen_set(tmp_path / "cal", [10])
    options = plan.options(json.loads((root / "calibration.json").read_text()))
    assert options["source"] == "teacher" and options["layers"] == 40
    assert options["max_document_tokens"] == 32_768 and "900" in options["batch_rule"]
    assert options["batch_tokens"] == (900 - QWEN.fixed_s) * QWEN.tokens_per_s


# trace


def test_trace_runs_the_teacher_command_per_batch_under_both_locks(tmp_path, fake):
    qwen_set(tmp_path / "cal", [400, 300, 500])
    traces, _ = _trace(tmp_path, layers=4, batch_tokens=700, traces=tmp_path / "t")
    calls = fake.calls()
    assert [c["batch"] for c in calls] == [0, 1] and all(c["locks"] == [True, True] for c in calls)
    assert calls[0]["argv"][:3] == ["trace", "--batch", str(traces / "batches/0000.json")]
    h = traces_mod.read_header(traces / "0000.trace")
    assert (h["experts"], h["model"], h["writer"]) == (256, "Qwen4-35B-A3B", "ttiom.ref teacher")
    assert not (traces / "manifest.json").exists()  # a partial run is never finished


def test_the_batch_timeout_is_the_models(tmp_path, fake, monkeypatch):
    qwen_set(tmp_path / "cal", [10])
    seen = []
    real = golden.batch_command
    monkeypatch.setattr(golden, "batch_command", lambda *a, **kw: seen.append(kw["timeout_s"]) or real(*a, **kw))
    _trace(tmp_path, layers=2, traces=tmp_path / "t")
    assert seen == [QWEN.timeout_s]


@pytest.mark.parametrize("source", ["golden", "ref"])
def test_another_models_source_is_refused(tmp_path, fake, source, capsys):
    qwen_set(tmp_path / "cal", [10])
    with pytest.raises(ValueError, match=f"--source '{source}'.*teacher"):
        _trace(tmp_path, source=source, layers=2, traces=tmp_path / "t")
    argv = ["profile", "trace", "--calibration", str(tmp_path / "cal"), "--source", source, "--traces", "x"]
    assert cli.main(argv) == 2
    assert "usage error" in capsys.readouterr().err
    assert fake.calls() == []


@pytest.mark.parametrize("held", ["ram", "gpu"])
def test_trace_refuses_under_an_outer_lock(tmp_path, fake, monkeypatch, held):
    qwen_set(tmp_path / "cal", [10])
    monkeypatch.setenv("TTIOM_LOCKS_HELD", held)
    with pytest.raises(ValueError, match="--source teacher takes the ram and gpu locks"):
        _trace(tmp_path, layers=2, traces=tmp_path / "t")
    assert not (tmp_path / "t").exists()


def test_a_full_run_writes_in_place_and_its_manifest_last(tmp_path, fake, data_dir):
    qwen_set(tmp_path / "cal", [400, 300, 500])
    traces, _ = _trace(tmp_path, batch_tokens=700)
    assert traces == data_dir / "traces/calibration-qwen4"
    assert all(c["argv"][-2:] == ["--layers", "40"] for c in fake.calls())
    manifest = json.loads((traces / "manifest.json").read_text())
    assert manifest["set"] == "traces/calibration-qwen4" and manifest["model"] == "Qwen4-35B-A3B"
    assert manifest["options"] == plan.read_index(traces)["options"] and manifest["tokens"] == 1200
    for row, n in zip(manifest["batches"], ("0000", "0001"), strict=True):
        assert row == {
            "file": f"{n}.trace",
            "sidecar_sha256": hashlib.sha256((traces / f"{n}.json").read_bytes()).hexdigest(),
        }
    newest = max(traces.iterdir(), key=lambda p: p.stat().st_mtime_ns)
    assert newest.name == "manifest.json"
    _, lines = _trace(tmp_path, batch_tokens=700)
    assert any("finished; nothing to do" in line for line in lines) and len(fake.calls()) == 2


def test_partial_runs_need_traces_outside_the_full_runs_directory(tmp_path, fake, data_dir):
    qwen_set(tmp_path / "cal", [10])
    with pytest.raises(ValueError, match="need --traces"):
        _trace(tmp_path, layers=2)
    with pytest.raises(ValueError, match="only a full run goes there"):
        _trace(tmp_path, layers=2, traces=data_dir / "traces/calibration-qwen4/x")
    with pytest.raises(ValueError, match="takes no --traces"):
        _trace(tmp_path, traces=tmp_path / "t")


# build


def _picks(session, n, layer):
    """Session s picks experts 8 s + 0..7 plus 9 * layer (mod 256), weights 1/8."""
    experts = (np.arange(8) + 8 * session + 9 * layer) % 256
    return np.tile(experts, (n, 1)).astype(np.int16), np.full((n, 8), 0.125, np.float32)


def _traced(tmp_path, lengths=(3, 2, 4), layers=40, edit=None, shape=SHAPE, source="teacher", limit=None):
    """A Qwen set planned into tmp_path/traces and its traces written directly; edit(session, e, g) may change a
    document's [L][T, 8] arrays in place."""
    root = qwen_set(tmp_path / "cal", list(lengths))
    traces = tmp_path / "traces"
    cal = json.loads((root / "calibration.json").read_text())
    opts = plan.options(cal, source=source, layers=layers, batch_tokens=5, limit_tokens=limit)
    from ttiom.ref import calibration

    plan.write_plan(traces, plan.make_plan(calibration.load(root), opts))
    for batch_file in sorted((traces / "batches").glob("*.json")):
        batch = json.loads(batch_file.read_text())
        kw = {k: shape[k] for k in ("writer", "experts", "model")}
        with traces_mod.TraceWriter(traces / f"{batch_file.stem}.trace", layers, **kw) as w:
            for d in batch["documents"]:
                e, g = (
                    list(x) for x in zip(*(_picks(d["session"], len(d["ids"]), x) for x in range(layers)), strict=True)
                )
                if edit:
                    edit(d["session"], e, g)
                w.document(d["session"], e, g, d["decode"])
        (traces / f"{batch_file.stem}.json").write_text("{}")
    return traces


def test_build_writes_a_40_x_256_k_8_profile_with_qwens_name(tmp_path):
    traces = _traced(tmp_path)
    build.build(traces, tmp_path / "out", tmp_path / "cal")
    path = tmp_path / "out/usage-profile.shipped"
    assert path.stat().st_size == 128 + 8 * 40 * 256 == 82_048
    profile = usage_profile.check(path, 40, 256)
    assert (profile.k, profile.tokens, profile.model, profile.source) == (8, 9, "Qwen4-35B-A3B", "test-calibration")
    assert (profile.counts.sum(axis=1) == 8 * 9).all()
    want = np.zeros(256, np.uint64)
    for session, n in enumerate((3, 2, 4)):
        want[(np.arange(8) + 8 * session + 9 * 5) % 256] += n
    assert (profile.counts[5] == want).all()
    assert json.loads((tmp_path / "out/calibration.json").read_text())["profile"]["k"] == 8


def _row(change):
    def edit(session, e, g):
        if session == 2:
            change(e[7][3], g[7][3])

    return edit


@pytest.mark.parametrize(
    ("edit", "what"),
    [
        (_row(lambda e, g: e.__setitem__(0, 256)), "session 2 layer 7 pos 3: experts .* outside 0..255"),
        (_row(lambda e, g: e.__setitem__(5, e[0])), "session 2 layer 7 pos 3: experts .* 7 distinct, not 8"),
        (
            _row(lambda e, g: g.__setitem__(0, g[0] + 2e-3)),
            "session 2 layer 7 pos 3: gate weights sum to 1.0020, not 1.0",
        ),
    ],
)
def test_build_fails_naming_file_session_layer_and_pos(tmp_path, edit, what):
    traces = _traced(tmp_path, edit=edit)
    with pytest.raises(build.BuildError, match=rf"^0001.trace: {what}"):
        build.build(traces, tmp_path / "out", tmp_path / "cal")
    assert not (tmp_path / "out/usage-profile.shipped").exists()


def test_build_fails_on_an_uncovered_position(tmp_path):
    traces = _traced(tmp_path, layers=8)
    # batch 0000 (sessions 0 and 1) rewritten with session 1's last position missing
    batch = json.loads((traces / "batches/0000.json").read_text())
    with traces_mod.TraceWriter(traces / "0000.trace", 8, **{k: SHAPE[k] for k in ("writer", "experts", "model")}) as w:
        for d in batch["documents"]:
            e, g = (list(x) for x in zip(*(_picks(d["session"], len(d["ids"]), x) for x in range(8)), strict=True))
            if d["session"] == 1:
                w.document(1, [x[:1] for x in e], [x[:1] for x in g], [])
            else:
                w.document(d["session"], e, g, d["decode"])
    with pytest.raises(build.BuildError, match="0000.trace: session 1 layer 0 pos 1: missing"):
        build.build(traces, tmp_path / "out", tmp_path / "cal")


def test_build_refuses_traces_of_another_models_header(tmp_path):
    other = {"writer": "ttiom-golden trace", "experts": 384, "model": "DeepSeek-V4.1-Flash-1017"}
    traces = _traced(tmp_path, layers=2, shape=other)
    with pytest.raises(build.BuildError, match="header model 'DeepSeek-V4.1-Flash-1017' with 384 experts"):
        build.build(traces, tmp_path / "out", tmp_path / "cal")


def test_the_default_out_takes_only_a_complete_full_40_layer_teacher_run(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "CHECKOUT", tmp_path)
    shipped = tmp_path / QWEN.profile_out
    traces = _traced(tmp_path)
    with pytest.raises(build.BuildError, match="40 layers of a finished full teacher run"):
        build.build(traces, None, tmp_path / "cal")  # no manifest.json: not finished
    (traces / "manifest.json").write_text("{}")
    build.build(traces, None, tmp_path / "cal")
    assert (shipped / "usage-profile.shipped").is_file()


@pytest.mark.parametrize("kw", [{"layers": 39}, {"limit": 8}])
def test_the_default_out_refuses_a_partial_run(tmp_path, monkeypatch, kw):
    monkeypatch.setattr(build, "CHECKOUT", tmp_path / "checkout")
    traces = _traced(tmp_path, **kw)
    (traces / "manifest.json").write_text("{}")
    with pytest.raises(build.BuildError, match="committed profile"):
        build.build(traces, None, tmp_path / "cal")
    assert not (tmp_path / "checkout").exists()


# compare and all


def test_compare_refuses_a_qwen_set_naming_the_model(tmp_path, capsys):
    traces = _traced(tmp_path, layers=2)
    build.build(traces, tmp_path / "out", tmp_path / "cal")
    argv = ["profile", "compare", "--calibration", str(tmp_path / "cal"), "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 1
    assert "Qwen4-35B-A3B's Calibration Set, which has no reference profile" in capsys.readouterr().err


def test_all_ends_after_build_on_a_qwen_set(tmp_path, fake, data_dir, monkeypatch, capsys):
    from ttiom.ref import calibration

    qwen_set(tmp_path / "cal", [400, 300, 500])
    monkeypatch.setattr(calibration, "check", lambda dir, teacher: calibration.verify.Findings([], 0, 0))
    argv = ["profile", "all", "--calibration", str(tmp_path / "cal"), "--layers", "4", "--batch-tokens", "700"]
    argv += ["--traces", str(tmp_path / "t"), "--out", str(tmp_path / "out")]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    assert "profile: 4 layers, 1200 tokens" in out and "no compare: Qwen4-35B-A3B" in out
    assert usage_profile.check(tmp_path / "out/usage-profile.shipped", 4, 256).k == 8
    assert not (tmp_path / "cal/compare.json").exists()


def test_cli_build_defaults_to_the_qwen_full_runs_traces(tmp_path, fake, data_dir, monkeypatch, capsys):
    qwen_set(tmp_path / "cal", [400, 300])
    _trace(tmp_path, batch_tokens=700)
    monkeypatch.setattr(build, "CHECKOUT", tmp_path / "checkout")
    assert cli.main(["profile", "build", "--calibration", str(tmp_path / "cal")]) == 0
    p = usage_profile.check(tmp_path / "checkout" / QWEN.profile_out / "usage-profile.shipped", 40, 256)
    assert (p.k, p.tokens, p.model) == (8, 700, "Qwen4-35B-A3B")


def test_the_committed_qwen_profile_has_its_shape_and_counts_every_token_k_times():
    out = build.default_out(QWEN)
    path = out / "usage-profile.shipped"
    assert path.stat().st_size == 128 + 40 * 256 * 8
    profile = usage_profile.check(path, layers=40, experts=256)
    assert (profile.k, profile.model, profile.source) == (8, "Qwen4-35B-A3B", "ttiom-calibration-qwen4-1")
    assert (profile.counts.sum(axis=1) == 8 * profile.tokens).all()
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["profile"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert cal["profile"]["tokens"] == profile.tokens
    assert profile.tokens == cal["tokens"]  # the whole set: calibration.json's own count
