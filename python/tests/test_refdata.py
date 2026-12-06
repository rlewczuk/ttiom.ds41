# SPDX-License-Identifier: Apache-2.0
"""ttiom.refdata: write-once sets, single files and SHA256SUMS under a root the caller names."""

import hashlib
import json
import os
import shutil
import stat
import subprocess

import pytest
import torch

from ttiom import refdata
from ttiom.ref import golden


@pytest.fixture
def root(tmp_path):
    return tmp_path / "refdata"  # not tmp_path: the flipped-byte test copies it to tmp_path / "copy"


def _case(seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    tensors = {
        "a": torch.randint(0, 0x7F, (4, 64), generator=gen, dtype=torch.uint8).view(torch.float8_e4m3fn),
        "a_s": torch.randint(120, 130, (4, 2), generator=gen, dtype=torch.uint8).view(torch.float8_e8m0fnu),
        "b": torch.randint(0, 256, (8, 32), generator=gen, dtype=torch.uint8).view(torch.float4_e2m1fn_x2),
        "c": torch.randn(4, 8, generator=gen).bfloat16(),
        "idx": torch.arange(6, dtype=torch.int32),
    }
    metadata = {"set": "demo", "case": f"c{seed}", "kernel": "fp8_gemm", "args": json.dumps({"block_size": 32})}
    return tensors, metadata


def _write_demo(root, rel_dir="kernels/demo", seeds=(0, 1), **kwargs):
    files = {f"c{s}": _case(s) for s in seeds}
    refdata.write_set(rel_dir, files, {"cases": list(files)}, root=root, source="golden", **kwargs)
    return files


def _manifest(root, rel_dir):
    return json.loads((root / rel_dir / "manifest.json").read_text())


def _modes(path):
    return stat.S_IMODE(path.stat().st_mode)


def test_written_set_reads_back_with_its_dtypes_bits_and_metadata(root):
    files = _write_demo(root)

    for name, (tensors, metadata) in files.items():
        got, meta = golden.read(root / "kernels" / "demo" / f"{name}.safetensors")
        assert set(got) == set(tensors)
        for key, t in tensors.items():
            assert got[key].dtype == t.dtype
            assert torch.equal(got[key].view(torch.uint8), t.view(torch.uint8))
        assert meta["source"] == "golden"
        assert {k: meta[k] for k in metadata} == metadata
        assert meta["dtype.a_s"] == "float8_e8m0fnu" and meta["dtype.b"] == "float4_e2m1fn_x2"
        assert "dtype.c" not in meta
    assert _manifest(root, "kernels/demo") == {"cases": ["c0", "c1"]}


def test_written_set_is_read_only_and_leaves_no_tmp(root):
    _write_demo(root)

    set_dir = root / "kernels" / "demo"
    assert _modes(set_dir) == 0o555
    assert {_modes(p) for p in set_dir.iterdir()} == {0o444}
    assert not (root / "kernels" / "demo.tmp").exists()


def test_sha256sums_lists_every_file_sorted_in_sha256sum_format(root):
    _write_demo(root, "kernels/b")
    _write_demo(root, "kernels/a", seeds=(2,))

    lines = (root / "SHA256SUMS").read_text().splitlines()
    names = [line.split("  ", 1)[1] for line in lines]
    assert names == [
        "kernels/a/c2.safetensors",
        "kernels/a/manifest.json",
        "kernels/b/c0.safetensors",
        "kernels/b/c1.safetensors",
        "kernels/b/manifest.json",
    ]
    for line in lines:
        digest, name = line.split("  ", 1)
        assert digest == hashlib.sha256((root / name).read_bytes()).hexdigest()
    if shutil.which("sha256sum"):
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=root, check=True)


def test_an_existing_set_is_kept_unless_forced(root):
    _write_demo(root)

    with pytest.raises(FileExistsError):
        _write_demo(root, seeds=(5,))
    _write_demo(root, seeds=(5,), force=True)

    set_dir = root / "kernels" / "demo"
    assert sorted(p.name for p in set_dir.iterdir()) == ["c5.safetensors", "manifest.json"]
    assert "c0.safetensors" not in (root / "SHA256SUMS").read_text()
    refdata.verify(root)


def test_a_leftover_tmp_from_a_crash_is_replaced(root):
    (root / "kernels" / "demo.tmp").mkdir(parents=True)
    (root / "kernels" / "demo.tmp" / "half.safetensors").write_bytes(b"x")

    _write_demo(root)

    assert not (root / "kernels" / "demo.tmp").exists()
    refdata.verify(root)


def test_verify_names_the_file_with_a_flipped_byte_in_a_copy(root, tmp_path):
    _write_demo(root)
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    target = copy / "kernels" / "demo" / "c1.safetensors"
    os.chmod(target, 0o644)
    data = bytearray(target.read_bytes())
    data[len(data) // 2] ^= 0x01
    target.write_bytes(bytes(data))
    os.chmod(target, 0o444)

    with pytest.raises(refdata.IntegrityError, match="kernels/demo/c1.safetensors"):
        refdata.verify(copy)


def test_verify_fails_on_an_unlisted_file(root):
    _write_demo(root)
    (root / "kernels" / "stray.safetensors").write_bytes(b"x")

    with pytest.raises(refdata.IntegrityError, match="kernels/stray.safetensors"):
        refdata.verify(root)


def test_verify_fails_on_a_missing_file(root):
    _write_demo(root)
    set_dir = root / "kernels" / "demo"
    os.chmod(set_dir, 0o755)
    (set_dir / "c0.safetensors").unlink()

    with pytest.raises(refdata.IntegrityError, match="kernels/demo/c0.safetensors"):
        refdata.verify(root)


def test_verify_fails_on_a_writable_set_file(root):
    _write_demo(root)
    os.chmod(root / "kernels" / "demo" / "manifest.json", 0o644)

    with pytest.raises(refdata.IntegrityError, match="kernels/demo/manifest.json"):
        refdata.verify(root)


def test_a_written_file_reads_back_read_only_and_verifies(root):
    refdata.write_file("model/prompts.json", b'{"a": 1}\n', root=root)

    assert refdata.read_file("model/prompts.json", root=root) == b'{"a": 1}\n'
    assert _modes(root / "model" / "prompts.json") == 0o444
    assert _modes(root / "model") & 0o200  # GOLDEN-MODEL adds sets next to it
    assert not (root / "model" / "prompts.json.tmp").exists()
    refdata.verify(root)


def test_an_existing_file_is_kept_unless_forced(root):
    refdata.write_file("model/prompts.json", b"one\n", root=root)

    with pytest.raises(FileExistsError):
        refdata.write_file("model/prompts.json", b"two\n", root=root)
    assert refdata.read_file("model/prompts.json", root=root) == b"one\n"

    refdata.write_file("model/prompts.json", b"two\n", force=True, root=root)
    assert refdata.read_file("model/prompts.json", root=root) == b"two\n"
    lines = [line for line in (root / "SHA256SUMS").read_text().splitlines() if "prompts.json" in line]
    assert lines == [f"{hashlib.sha256(b'two\n').hexdigest()}  model/prompts.json"]
    refdata.verify(root)


def test_read_file_refuses_a_changed_or_unlisted_file(root):
    refdata.write_file("model/prompts.json", b"one\n", root=root)
    target = root / "model" / "prompts.json"
    os.chmod(target, 0o644)
    target.write_bytes(b"onf\n")

    with pytest.raises(refdata.IntegrityError, match="model/prompts.json"):
        refdata.read_file("model/prompts.json", root=root)
    (root / "model" / "other.json").write_bytes(b"x")
    with pytest.raises(refdata.IntegrityError, match="model/other.json"):
        refdata.read_file("model/other.json", root=root)


def test_a_set_writer_writes_nested_files_read_only_with_sums(root):
    writer = refdata.SetWriter("model/real/p", root=root, source="golden")
    tensors, metadata = _case(0)
    writer.add("prefill/L00.safetensors", tensors, metadata)
    writer.add("decode/00/top.safetensors", *_case(1))
    writer.add_json("ids.json", {"prompt": [1, 2], "decode": [3]})
    assert not (root / "model" / "real" / "p").exists()  # nothing final before finish
    writer.finish({"prompt": "p"})

    set_dir = root / "model" / "real" / "p"
    got, meta = golden.read(set_dir / "prefill" / "L00.safetensors")
    assert torch.equal(got["b"].view(torch.uint8), tensors["b"].view(torch.uint8)) and meta["source"] == "golden"
    assert json.loads((set_dir / "ids.json").read_text()) == {"prompt": [1, 2], "decode": [3]}
    assert _manifest(root, "model/real/p") == {"prompt": "p"}
    for p in [set_dir, *set_dir.rglob("*")]:
        assert _modes(p) == (0o555 if p.is_dir() else 0o444), p
    names = [line.split("  ", 1)[1] for line in (root / "SHA256SUMS").read_text().splitlines()]
    assert names == [
        "model/real/p/decode/00/top.safetensors",
        "model/real/p/ids.json",
        "model/real/p/manifest.json",
        "model/real/p/prefill/L00.safetensors",
    ]
    assert not (root / "model" / "real" / "p.tmp").exists()
    assert refdata.verify(root) == 4


def test_a_set_writer_refuses_an_existing_set_unless_forced_and_keeps_it_until_finish(root):
    first = refdata.SetWriter("model/real/p", root=root, source="golden")
    first.add_json("a.json", 1)
    first.finish({})

    with pytest.raises(FileExistsError):
        refdata.SetWriter("model/real/p", root=root, source="golden")
    second = refdata.SetWriter("model/real/p", root=root, source="golden", force=True)
    second.add_json("b.json", 2)
    assert (root / "model" / "real" / "p" / "a.json").exists()
    second.finish({})

    assert sorted(p.name for p in (root / "model" / "real" / "p").iterdir()) == ["b.json", "manifest.json"]
    assert "a.json" not in (root / "SHA256SUMS").read_text()
    refdata.verify(root)


def test_a_set_writer_replaces_a_leftover_tmp_and_abort_removes_its_own(root):
    leftover = root / "model" / "real" / "p.tmp" / "prefill"
    leftover.mkdir(parents=True)
    (leftover / "half.safetensors").write_bytes(b"x")
    os.chmod(leftover, 0o555)

    writer = refdata.SetWriter("model/real/p", root=root, source="golden")
    assert not leftover.exists()
    writer.add("prefill/L00.safetensors", *_case(0))
    writer.abort()

    assert not (root / "model" / "real" / "p.tmp").exists() and not (root / "model" / "real" / "p").exists()


def test_write_set_still_writes_flat_sets_through_the_set_writer(root):
    _write_demo(root, "kernels/demo")

    assert sorted(p.name for p in (root / "kernels" / "demo").iterdir()) == [
        "c0.safetensors",
        "c1.safetensors",
        "manifest.json",
    ]
    refdata.verify(root)


def test_verify_catches_a_writable_nested_file(root):
    writer = refdata.SetWriter("model/real/p", root=root, source="golden")
    writer.add("prefill/L00.safetensors", *_case(0))
    writer.finish({})
    os.chmod(root / "model" / "real" / "p" / "prefill", 0o755)

    with pytest.raises(refdata.IntegrityError, match="model/real/p/prefill: writable"):
        refdata.verify(root)


def test_source_is_written_as_given(root):
    writer = refdata.SetWriter("teacher/p", root=root, source="teacher")
    writer.add("a.safetensors", *_case(0))
    writer.finish({})

    _, meta = golden.read(root / "teacher" / "p" / "a.safetensors")
    assert meta["source"] == "teacher"


def test_list_file_replaces_its_line_and_keeps_the_mode(root):
    root.mkdir()
    path = root / "README.md"
    path.write_text("one\n")
    os.chmod(path, 0o644)
    refdata.list_file("README.md", root=root)
    path.write_text("two\n")
    refdata.list_file("README.md", root=root)

    lines = (root / "SHA256SUMS").read_text().splitlines()
    assert lines == [f"{hashlib.sha256(b'two\n').hexdigest()}  README.md"]
    assert _modes(path) == 0o644
    assert refdata.verify(root) == 1


def test_adopt_makes_a_read_only_set_and_an_interrupted_one_resumes(root, tmp_path, monkeypatch):
    rel = "traces/t"
    src = tmp_path / "stage"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "a.bin").write_bytes(b"a")
    (src / "manifest.json").write_text(json.dumps({"set": rel}))
    root.mkdir()
    assert not refdata.interrupted_adopt(rel, root=root)

    write_sums = refdata._write_sums

    def fail_once(*args):
        monkeypatch.setattr(refdata, "_write_sums", write_sums)
        raise OSError("interrupted")

    monkeypatch.setattr(refdata, "_write_sums", fail_once)
    with pytest.raises(OSError, match="interrupted"):
        refdata.adopt(src, rel, root=root)
    assert not src.exists() and refdata.interrupted_adopt(rel, root=root)

    refdata.adopt(src, rel, root=root)

    final = root / rel
    assert not refdata.interrupted_adopt(rel, root=root)
    assert _modes(final) == 0o555 and _modes(final / "sub") == 0o555
    assert _modes(final / "sub" / "a.bin") == 0o444 and _modes(final / "manifest.json") == 0o444
    assert refdata.verify(root) == 2
    assert not (root / "README.md").exists()
    with pytest.raises(FileNotFoundError):
        refdata.adopt(src, "traces/other", root=root)
