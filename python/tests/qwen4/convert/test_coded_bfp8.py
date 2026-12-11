# SPDX-License-Identifier: Apache-2.0
"""ttiom-convert coded-pack-bfp8 on the mini Qwen Model Directory, and the tests' BFP8_b decoder. The mini directory
is built once for the module (synthetic statistics, hollow headers, nothing reserved, as test_build.py); `result` is
the step run once on links of it; the other scenarios work in directories of links, copying only what they write
(test_host.py's helpers and scenarios). Expected pages come from rtn's bfp8 codec and docs/formats.md § BFP8_b page
layout through coded_decode.bfp8_to_values, never from coded or tiles."""

import contextlib
import errno
import inspect
import json
import os
import shutil
import signal
import time
from pathlib import Path

import gguf
import numpy as np
import pytest
from safetensors.torch import load_file

from ttiom.convert import build, cli, coded, coded_bfp8, journal, plan, rtn, step, verify
from ttiom.convert import gguf as ttgguf
from ttiom.convert import testing as testing_c
from ttiom.convert.gguf import cs_file
from ttiom.convert.step import BuildError
from ttiom.convert.testing import write_hollow_header
from ttiom.qwen4.convert import testing

from ...convert import checks, coded_decode, forked
from ...convert.forked import fork_cli, unlink_semaphores


def _page(e: dict, b: dict) -> np.ndarray:
    """One BFP8_b page of zeros but exponent bytes e and element bytes b (page byte -> value)."""
    page = np.zeros(1088, np.uint8)
    for at, v in {**e, **b}.items():
        page[at] = v
    return page


def test_the_decoder_reads_a_hand_built_tile():
    # face 0 row 0: e 133 (scale 1); face 1 row 2: e 254; face 3 row 15: e 7
    exps = {0: 133, 16 + 2: 254, 48 + 15: 7}
    elems = {
        64 + 0: 0x01,  # m 0: +1
        64 + 1: 0x81,  # m 1: -1
        64 + 2: 0x7F,  # m 2: +127
        64 + 3: 0x00,  # m 3: 0
        64 + 256 + 32 + 5: 0xC0,  # face 1, fr 2, fc 5: -64 · 2^121
        64 + 768 + 240 + 0: 0x7F,  # face 3, fr 15, fc 0: 127 · 2^-126
    }
    w = coded_decode.bfp8_to_values(_page(exps, elems), 32, 32)
    want = np.zeros((32, 32), np.float32)
    want[0, 0], want[0, 1], want[0, 2] = 1.0, -1.0, 127.0
    want[2, 16 + 5] = -64 * 2.0**121
    want[16 + 15, 16 + 0] = np.float32(127 * 2.0**-126)
    assert np.array_equal(w.view(np.uint32), want.view(np.uint32))


def test_the_decoder_uses_no_writer_code():
    text = inspect.getsource(coded_decode.bfp8_to_values)
    for name in ("tiles", "rtn", "coded"):
        assert f"{name}." not in text, name


def test_the_layout_example_element_40_50_of_a_gate_matrix():
    w = np.zeros((512, 2048), np.float32)
    w[40, 50] = 1.5  # e 127, q 96: 96 · 2^(127 - 133)
    data = coded.bfp8_pages(w).reshape(-1)
    assert data.size == 512 * 2048 // 1024 * 1088
    assert (data[71_170], data[65 * 1088 + 450]) == (96, 96)
    assert (data[70_744], data[65 * 1088 + 24]) == (127, 127)
    assert np.count_nonzero(data) == 2
    # the exponent byte is face 1, row 8's, which holds W[40, 48…63]
    w[40, 48] = 1.0
    w[40, 63] = 0.75
    data = coded.bfp8_pages(w).reshape(-1)
    assert data[70_744] == 127 and np.count_nonzero(data) == 4
    assert np.array_equal(coded_decode.bfp8_to_values(data, 512, 2048), w)


# --- the step on the mini Model Directory

S = testing.DEFAULT_SHAPE
SHAPE = verify.ModelShape(
    layers=S.layers, experts=S.experts, hidden=S.hidden, intermediate=S.intermediate, ista_tensors=0
)
D = 16_777_216
FILE, MANIFEST, JOURNAL = "coded-pack-bfp8.gguf", "manifest.json", ".ttiom-coded-pack-bfp8.journal"
CODED = "coded-pack.gguf"
N = 3 * S.layers * S.experts  # 48 matrices
INTER = S.intermediate

forkserver_workers = forked.forkserver_workers("ttiom.convert.build", "ttiom.qwen4.convert.rules")


@pytest.fixture(scope="module", autouse=True)
def hollow():
    """Headers hollow (a few KiB instead of D, testing.write_hollow_header) and nothing reserved, for build and the
    step alike; a forked child inherits both."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttgguf, "write_header", write_hollow_header)
        mp.setattr(build, "fallocate", lambda path, size: None)
        mp.setattr(step, "fallocate", lambda path, size: None)
        yield


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen4") / "checkpoint"
    testing.write_mini_checkpoint(d)
    testing.write_expert_stats(d.parent / "expert-stats")
    testing.write_mini_profile(d.parent / "usage-profile.shipped")
    return d


# ~2.2 MiB: the mini Qwen directory, hollow, built once for the module.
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


def _link_model(dst: Path, src: Path, copy=(MANIFEST,), skip=(journal.NAME,)) -> Path:
    """dst with a hard link to each file of src (a symlink across file systems), but the names in `copy` copied
    (writable, mtime kept)."""
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name in skip:
            continue
        if p.name in copy:
            shutil.copy2(p, dst / p.name)
            os.chmod(dst / p.name, 0o644)
        else:
            try:
                os.link(p, dst / p.name)
            except OSError as e:
                if e.errno != errno.EXDEV:
                    raise
                os.symlink(p.resolve(), dst / p.name)
    return dst


def _snapshot(model: Path) -> dict:
    return {p.name: (cs_file(p).hex(), p.stat().st_mtime_ns) for p in sorted(model.iterdir())}


def _cli(model: Path, checkpoint: Path, *extra: str) -> int:
    return cli.main(["coded-pack-bfp8", "--model-dir", str(model), "--checkpoint-dir", str(checkpoint), *extra])


# ~0.25 MiB: the step on links of base, once for the module.
@pytest.fixture(scope="module")
def result_root(base, checkpoint, tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("bfp8-result")
    model = _link_model(root / "model", base)
    (root / "snapshot.json").write_text(json.dumps(_snapshot(model)))
    assert _cli(model, checkpoint, "--jobs", "2") == 0
    return root


@pytest.fixture(scope="module")
def result(result_root) -> Path:
    return result_root / "model"


def test_the_file_is_version_2_of_bfp8_b_with_the_coded_packs_tensors(result):
    assert (result / FILE).stat().st_size == 17_170_432 == D + N * 8192
    with checks.gguf_reader(result / FILE) as r, checks.gguf_reader(result / CODED) as mx:
        a = "ttiom-coded"

        def value(k):
            return r.get_field(f"{a}.{k}").contents()

        assert (value("version_major"), value("version_minor"), value("form"), value("quant")) == (
            2,
            0,
            "bfp8_b",
            "rtn bfp8",
        )
        assert [t.name for t in r.tensors] == [t.name for t in mx.tensors] and len(r.tensors) == N
        assert value("tensor.shape") == mx.get_field(f"{a}.tensor.shape").contents()
        assert {(t.tensor_type, tuple(t.shape.tolist())) for t in r.tensors} == {
            (gguf.GGMLQuantizationType.I8, (1088, 4))
        }


def test_every_matrix_decodes_to_rtn_bfp8_of_the_checkpoint_bitwise(result, checkpoint):
    weights = load_file(checkpoint / "model-00002-of-00002.safetensors")
    with checks.gguf_reader(result / FILE) as r:
        tensors = [(t.name, np.array(t.data)) for t in r.tensors]
    for name, data in tensors:
        _, la, _, _, e, w, _ = name.split(".")
        p = f"{testing.PREFIX}layers.{la}.mlp.experts."
        gate_up, down = weights[p + "gate_up_proj"][int(e)], weights[p + "down_proj"][int(e)]
        W = {"w1": gate_up[:INTER], "w3": gate_up[INTER:], "w2": down}[w]
        want = rtn.decode_bfp8(*rtn.bfp8(W.float())).numpy()  # blocks of 16 along K, the last dimension
        got = coded_decode.bfp8_to_values(data.view(np.uint8), *W.shape)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), name


def test_other_files_are_unchanged_and_the_manifest_gains_exactly_the_entry(result, result_root, base):
    before = json.loads((result_root / "snapshot.json").read_text())
    after = _snapshot(result)
    assert sorted(after) == sorted([*before, FILE, JOURNAL])
    for name, (digest, mtime) in before.items():
        if name != MANIFEST:
            assert list(after[name]) == [digest, mtime], name
    old = json.loads((base / MANIFEST).read_text())
    new = json.loads((result / MANIFEST).read_text())
    *files, entry = new["files"]
    assert {**new, "files": files} == {**old, "version": [1, 3]}
    mx = next(f for f in old["files"] if f["name"] == CODED)
    assert entry == {
        "name": FILE,
        "role": "coded-pack-bfp8",
        "format": "ttiom-coded",
        "version": [2, 0],
        "size": 17_170_432,
        "checksum": cs_file(result / FILE, 0, D).hex(),
        "covers": "header",
        "header_bytes": D,
        "sources": mx["sources"],
    }
    assert verify.full_check(result, shape=SHAPE, threads=2).files == 5
    assert verify.full_check(result, shape=SHAPE, threads=2, files={FILE}).tensors == N  # its tensors are items


# --- verify: the role's quick check, its tensors in the full check, a Replica holding it


def test_a_flipped_payload_byte_fails_the_full_check_naming_file_and_tensor(result, tmp_path):
    model = _link_model(tmp_path / "model", result, skip=(FILE,))
    testing_c.copy_sparse(result / FILE, model / FILE)
    with checks.gguf_reader(model / FILE) as r:
        offset, name = int(r.tensors[7].data_offset), r.tensors[7].name
    with open(model / FILE, "r+b") as f:
        f.seek(offset + 100)
        byte = f.read(1)[0]
        f.seek(offset + 100)
        f.write(bytes([byte ^ 1]))
    with checks.raised(verify.VerifyError) as raised:
        verify.full_check(model, shape=SHAPE, threads=2)
    assert (raised.value.file, raised.value.tensor) == (FILE, name)


def test_a_listed_bfp8_b_pack_holding_mxfp4_fails_the_quick_check_naming_the_key(result, tmp_path):
    model = _link_model(tmp_path / "model", result, skip=(FILE,))
    os.symlink((result / CODED).resolve(), model / FILE)
    m = json.loads((model / MANIFEST).read_text())
    entry = m["files"][-1]
    entry["size"] = (result / CODED).stat().st_size
    entry["checksum"] = cs_file(result / CODED, 0, D).hex()
    (model / MANIFEST).write_text(json.dumps(m))
    with checks.raised(verify.VerifyError, match="ttiom-coded.form: mxfp4, but its role holds bfp8_b") as raised:
        verify.quick_check(model, shape=SHAPE)
    assert raised.value.file == FILE


def test_a_replica_holding_only_the_bfp8_b_pack_passes(result, tmp_path):
    replica = tmp_path / "replica"
    replica.mkdir()
    os.symlink((result / FILE).resolve(), replica / FILE)
    [report] = verify.replica_check(result, [replica], shape=SHAPE, threads=2)
    assert (report.files, report.tensors) == (1, N)


# --- resume, refuse, restart, up to date, failure: on links of base


def _fresh(tmp_path: Path, base: Path, copy=(MANIFEST,)) -> Path:
    return _link_model(tmp_path / "model", base, copy=copy)


def _without_filler(path: Path) -> bytes:
    data = path.read_bytes()
    a, b = testing_c.filler_range(path, "ttiom-coded")
    return data[:a] + data[b:]


def _entry(model: Path) -> dict:
    entry = json.loads((model / MANIFEST).read_text())["files"][-1]
    return {k: v for k, v in entry.items() if k != "checksum"}  # the header checksum covers the filler


def _item_lines(path: Path) -> int:
    try:
        text = path.read_bytes()
    except FileNotFoundError:
        return 0
    return sum(1 for line in text.split(b"\n")[:-1] if line.startswith(b"tensor "))


HOLD = 60.0  # s the killed child waits before its full check: past any kill, bounded for an orphan


# ~0.5 MiB: two hollow runs of the step, one SIGKILLed after some tensor lines. The killed child spawns its 2 workers
# in its own process group (an interpreter start and a torch import each), so the case takes a few seconds.
def test_a_killed_run_resumes_to_the_file_of_an_uninterrupted_run(base, checkpoint, result, tmp_path):
    model = _fresh(tmp_path, base)
    old = (model / MANIFEST).read_bytes()
    full_check = verify.full_check

    def child() -> None:
        def held(*args, **kwargs):
            time.sleep(HOLD)
            return full_check(*args, **kwargs)

        verify.full_check = held

    at = int(np.random.default_rng(20261207).integers(1, N + 1))
    argv = ["coded-pack-bfp8", "--model-dir", str(model), "--checkpoint-dir", str(checkpoint), "--jobs", "2"]
    pid = fork_cli(argv, before=child)
    try:
        deadline = time.monotonic() + 60
        while _item_lines(model / JOURNAL) < at:
            assert os.waitpid(pid, os.WNOHANG) == (0, 0), "the run exited before its kill"
            assert time.monotonic() < deadline
            time.sleep(0.002)
        os.killpg(pid, signal.SIGKILL)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
        unlink_semaphores(pid)
    held = _item_lines(model / JOURNAL)
    assert (model / MANIFEST).read_bytes() == old and held >= at
    summary = coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert (summary.skipped, summary.converted) == (held, N - held)
    assert _without_filler(model / FILE) == _without_filler(result / FILE)
    assert _entry(model) == _entry(result)
    verify.full_check(model, shape=SHAPE, threads=2)


def test_a_second_run_on_a_finished_directory_is_up_to_date_and_writes_nothing(result, checkpoint, tmp_path):
    model = _link_model(tmp_path / "model", result, copy=())
    before = _snapshot(model)
    summary = coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert summary.up_to_date and summary.lines()[0] == "up to date"
    assert _snapshot(model) == before


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_worker_failure_leaves_the_old_manifest(base, checkpoint, tmp_path, monkeypatch):
    model = _fresh(tmp_path, base)
    old = (model / MANIFEST).read_bytes()

    def broken(w, name="matrix"):
        raise ValueError(f"{name}: broken pages")

    monkeypatch.setattr(coded, "bfp8_pages", broken)
    monkeypatch.setattr(step, "START_METHOD", "fork")  # the workers see the patch
    with pytest.raises(ValueError, match="broken pages"):
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert (model / MANIFEST).read_bytes() == old
    assert not (model / step.MANIFEST_TMP).exists()


def _stop(*args):
    raise RuntimeError("stopped")


def test_restart_removes_only_the_file_its_journal_and_its_entry(result, checkpoint, tmp_path, monkeypatch):
    model = _link_model(tmp_path / "model", result, copy=(MANIFEST, JOURNAL))
    before = _snapshot(model)
    old = json.loads((model / MANIFEST).read_text())
    monkeypatch.setattr(plan, "check_room", _stop)  # right after the removals
    with pytest.raises(RuntimeError, match="stopped"):
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2, restart=True)
    after = _snapshot(model)
    assert sorted(before) == sorted([*after, FILE, JOURNAL])
    assert {k: v for k, v in before.items() if k not in (FILE, JOURNAL, MANIFEST)} == {
        k: v for k, v in after.items() if k != MANIFEST
    }
    assert json.loads((model / MANIFEST).read_text()) == {**old, "files": old["files"][:-1]}


def test_build_restart_deletes_the_bfp8_b_pack_and_its_journal(result, checkpoint, tmp_path, monkeypatch):
    model = _link_model(tmp_path / "model", result, copy=(MANIFEST, JOURNAL))
    monkeypatch.setattr(plan, "check_room", _stop)  # right after build's removals
    with pytest.raises(RuntimeError, match="stopped"), testing.pinned(checkpoint):
        build.build(
            checkpoint,
            model,
            2,
            True,
            dirs={"expert-stats": checkpoint.parent / "expert-stats"},
            profile=checkpoint.parent / "usage-profile.shipped",
        )
    assert not (model / FILE).exists() and not (model / JOURNAL).exists()


def test_a_directory_without_manifest_is_refused_naming_it(base, checkpoint, tmp_path):
    model = _fresh(tmp_path, base, copy=())
    (model / MANIFEST).unlink()
    before = _snapshot(model)
    with pytest.raises(BuildError, match="no manifest.json"):
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert _snapshot(model) == before


def test_a_model_without_the_role_is_refused_naming_it(base, checkpoint, tmp_path):
    model = _fresh(tmp_path, base)
    m = json.loads((model / MANIFEST).read_text())
    m["model"] = "DeepSeek-V4.1-Flash-1017"
    (model / MANIFEST).write_text(json.dumps(m))
    before = _snapshot(model)
    with pytest.raises(BuildError, match="DeepSeek-V4.1-Flash-1017 has no optional coded-pack-bfp8 file"):
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert _snapshot(model) == before


def _checkpoint_links(checkpoint: Path, dst: Path, copy=("config.json",)) -> Path:
    return _link_model(dst, checkpoint, copy=copy, skip=())


def test_a_checkpoint_of_another_model_is_refused_naming_both(base, checkpoint, tmp_path):
    model = _fresh(tmp_path, base)
    other = _checkpoint_links(checkpoint, tmp_path / "checkpoint")
    config = json.loads((other / "config.json").read_text())
    (other / "config.json").write_text(json.dumps({**config, "model_type": "deepseek_v41"}))
    before = _snapshot(model)
    with pytest.raises(BuildError, match="'deepseek_v41'.*DeepSeek-V4.1-Flash-1017.*Qwen4-35B-A3B"):
        coded_bfp8.coded_pack_bfp8(model, other, 2)
    assert _snapshot(model) == before


def test_a_checkpoint_of_another_shape_is_refused_naming_the_key(base, tmp_path):
    model = _fresh(tmp_path, base)
    other = tmp_path / "other"
    testing.write_mini_checkpoint(other, testing.MiniShape(experts=8))
    before = _snapshot(model)
    with pytest.raises(BuildError, match="ttiom-coded.config.hf differs"):
        coded_bfp8.coded_pack_bfp8(model, other, 2)
    assert _snapshot(model) == before


def test_a_file_without_its_journal_is_refused_writing_nothing(base, checkpoint, tmp_path):
    model = _fresh(tmp_path, base)
    (model / FILE).write_bytes(b"left over")
    before = _snapshot(model)
    with pytest.raises(BuildError, match=f"{FILE} is there but no journal {JOURNAL}.*--restart"):
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert _snapshot(model) == before


@pytest.mark.parametrize(("listed", "restart"), [(FILE, True), ("engram.gguf", False)])
def test_a_listed_pack_in_a_failing_directory_is_refused_advising_restart_only_for_its_own_failure(
    result, checkpoint, tmp_path, listed, restart
):
    model = _link_model(tmp_path / "model", result)
    m = json.loads((model / MANIFEST).read_text())
    next(f for f in m["files"] if f["name"] == listed)["size"] += 1
    (model / MANIFEST).write_text(json.dumps(m))
    before = _snapshot(model)
    with pytest.raises(BuildError, match=listed) as raised:
        coded_bfp8.coded_pack_bfp8(model, checkpoint, 2)
    assert ("--restart" in str(raised.value)) == restart
    assert _snapshot(model) == before
