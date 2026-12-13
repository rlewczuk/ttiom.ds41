# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "test" / "models" / "qwen4" / "free_mxfp4_ref.py"


def _load_module(monkeypatch):
    teacher_pkg = types.ModuleType("ttiom_qwen4_teacher")
    golden_mod = types.ModuleType("ttiom_qwen4_teacher.golden")
    precision_mod = types.ModuleType("ttiom_qwen4_teacher.precision")
    teacher_mod = types.ModuleType("ttiom_qwen4_teacher.teacher")

    class _FakeTeacher:
        load_info = {"seconds": 0}

        def configure(self, **kwargs):
            pass

        @staticmethod
        def load(checkpoint, device):
            return _FakeTeacher()

    class _FakePrecision:
        @staticmethod
        def parse(text):
            return text

    class _FakeCalls:
        def __init__(self, teacher, resolved):
            self.call = None

        def remove(self):
            pass

    class _FakeComparer:
        def __init__(self, teacher, resolved, set_dir, calls, mode):
            pass

        def after_call(self, teacher, hidden, cache):
            pass

        def remove(self):
            pass

        def logits_summary(self):
            return {}

    golden_mod.capture = types.SimpleNamespace(run_calls=lambda teacher, resolved, decode: [])
    golden_mod.ceiling = types.SimpleNamespace(
        _Calls=_FakeCalls,
        Comparer=_FakeComparer,
        _wrap_gates=lambda *args: [],
        _unwrap=lambda gates: None,
    )
    golden_mod.plans = types.SimpleNamespace(
        PLANS={"s1": "plan"},
        text_config=lambda path: {},
        resolve=lambda plan, config: {},
    )
    precision_mod.Precision = _FakePrecision
    teacher_mod.Teacher = _FakeTeacher
    teacher_pkg.golden = golden_mod
    teacher_pkg.precision = precision_mod
    teacher_pkg.teacher = teacher_mod

    for name, mod in (
        ("ttiom_qwen4_teacher", teacher_pkg),
        ("ttiom_qwen4_teacher.golden", golden_mod),
        ("ttiom_qwen4_teacher.precision", precision_mod),
        ("ttiom_qwen4_teacher.teacher", teacher_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location("free_mxfp4_ref_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_main(mod, monkeypatch, tmp_path, out_name):
    data_dir = tmp_path / "data"
    set_dir = data_dir / "refdata-qwen4" / "model" / "s1"
    set_dir.mkdir(parents=True, exist_ok=True)
    (set_dir / "ids.json").write_text(json.dumps({"decode": []}))
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    (ckpt / "config.json").write_text("{}")
    out_path = tmp_path / out_name
    monkeypatch.setenv("TTIOM_DATA_DIR", str(data_dir))
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), "--checkpoint", str(ckpt), "--sets", "s1", "--out", str(out_path)],
    )
    mod.main()
    return json.loads(out_path.read_text())


def _git_commit_file(directory: Path, name: str, text: str) -> str:
    git = ["git", "-C", str(directory), "-c", "user.name=t", "-c", "user.email=t@t"]
    (directory / name).write_text(text)
    for args in (["init", "-q"], ["add", name], ["commit", "-qm", name]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def test_main_records_checkout_commit_or_unknown_without_enclosing_git_hijack(monkeypatch, tmp_path):
    mod = _load_module(monkeypatch)
    live = _run_main(mod, monkeypatch, tmp_path, "live.json")
    if (REPO / ".git").exists():
        assert re.fullmatch(r"[0-9a-f]{40}", live["commit"])
    else:
        assert live["commit"] == "unknown"

    # An enclosing git repo at tmp_path and cwd inside it must never hijack a git-less Mirror.
    _git_commit_file(tmp_path, "outer.txt", "outer\n")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    monkeypatch.chdir(mirror)
    monkeypatch.setattr(mod, "_REPO", mirror)
    assert _run_main(mod, monkeypatch, tmp_path, "mirror.json")["commit"] == "unknown"

    # With _REPO set to a real checkout, cwd inside mirror still resolves _REPO's HEAD.
    repo = tmp_path / "repo"
    repo.mkdir()
    repo_head = _git_commit_file(repo, "inner.txt", "inner\n")
    monkeypatch.setattr(mod, "_REPO", repo)
    assert _run_main(mod, monkeypatch, tmp_path, "repo.json")["commit"] == repo_head
