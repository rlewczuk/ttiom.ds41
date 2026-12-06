# SPDX-License-Identifier: Apache-2.0
"""The tiny checkpoint (`ttiom_qwen4_teacher.tiny`), its quantization-friendly variant and two broken variants. Made
once per session in the test temp dir (< 1 MiB each)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

import ttiom_qwen4_teacher  # noqa: F401  (python/src on sys.path, fla hidden)
from ttiom_qwen4_teacher import tiny as tiny_builder

from ttiom import paths  # isort: skip  (python/src: ttiom_qwen4_teacher puts it on sys.path)

TEXT, VOCAB = tiny_builder.TEXT, tiny_builder.VOCAB


def pytest_configure(config):
    # Before any tmp_path: pytest picks its base temp directory lazily, from tempfile.gettempdir().
    paths.apply_tmp_dir()


@pytest.fixture(scope="session")
def text() -> dict:
    """The tiny checkpoint's text config, as the builder sets it."""
    return dict(TEXT)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory) -> Path:
    return tiny_builder.build(tmp_path_factory.mktemp("tiny-qwen4"))


# tiny_q: every quantized last dim a multiple of 32 (the rtn blocks): K/V, index keys and n-gram rows of 32
TEXT_Q = TEXT | dict(
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    hc_lowrank=32,
    head_dim=32,
    indexer_head_dim=32,
    ple_embed_dim=128,
    rope_parameters=TEXT["rope_parameters"] | {"mrope_section": [2, 2, 0]},  # the rotary half of 32 · 0.25 is 4
)


@pytest.fixture(scope="session")
def tiny_q(tmp_path_factory) -> Path:
    return tiny_builder.build(tmp_path_factory.mktemp("tiny-qwen4-q"), TEXT_Q, extra={})


@pytest.fixture(scope="session")
def teacher_q(tiny_q):
    """One CPU Teacher of tiny_q for the session; each test configures it as it needs."""
    from ttiom_qwen4_teacher import Teacher

    return Teacher.load(tiny_q, device="cpu")


def _variant(tiny: Path, out: Path) -> Path:
    shutil.copytree(tiny, out)
    return out


@pytest.fixture(scope="session")
def tiny_missing_key(tiny, tmp_path_factory) -> tuple[Path, str]:
    """The tiny checkpoint without one text key."""
    out = _variant(tiny, tmp_path_factory.mktemp("tiny-missing") / "ck")
    key = "model.language_model.layers.3.self_attn.o_proj.weight"
    index = json.loads((out / "model.safetensors.index.json").read_text())
    file = out / index["weight_map"].pop(key)
    tensors = load_file(file)
    del tensors[key]
    save_file(tensors, file, metadata={"format": "pt"})
    (out / "model.safetensors.index.json").write_text(json.dumps(index))
    return out, key


@pytest.fixture(scope="session")
def tiny_tied(tiny, tmp_path_factory) -> Path:
    """The tiny checkpoint with tie_word_embeddings set: lm_head becomes embed_tokens."""
    out = _variant(tiny, tmp_path_factory.mktemp("tiny-tied") / "ck")
    config = json.loads((out / "config.json").read_text())
    config["tie_word_embeddings"] = True
    config["text_config"]["tie_word_embeddings"] = True
    (out / "config.json").write_text(json.dumps(config))
    return out


@pytest.fixture(scope="session")
def teacher(tiny):
    """One CPU Teacher for the session; each test configures it as it needs."""
    from ttiom_qwen4_teacher import Teacher

    return Teacher.load(tiny, device="cpu")


def _ids(n: int, seed: int = 0) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 290, (n,), generator=g).tolist()  # below the tiny eos 300


@pytest.fixture(scope="session")
def make_ids():
    """make_ids(n, seed=0): n random tiny-vocabulary ids."""
    return _ids


# The opt-in tests' text: the repository at this fixed revision (main, 2026-12-05), so later commits never move the
# agreement bounds' input; docs/REFDATA.md § Qwen Teacher records it with the numbers.
TEXT_REVISION = "6319a689f300e2975f188d9943858b15510b1393"


def _text_at(revision: str, dirs: list[str]) -> str:
    """The tracked files under `dirs` at `revision`, sorted by path, concatenated (UTF-8, errors replaced)."""
    from ttiom_qwen4_teacher import REPO

    def git(*args, **kw):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, check=True, **kw).stdout

    names = sorted(git("ls-tree", "-r", "--name-only", revision, "--", *dirs).decode().split("\n")[:-1])
    out = git("cat-file", "--batch", input="".join(f"{revision}:{n}\n" for n in names).encode())
    parts, at = [], 0
    for _ in names:
        header_end = out.index(b"\n", at)
        size = int(out[at:header_end].split()[2])
        parts.append(out[header_end + 1 : header_end + 1 + size].decode(errors="replace"))
        at = header_end + 1 + size + 1
    return "".join(parts)


@pytest.fixture(scope="session")
def repo_ids():
    """repo_ids(n): the first n ids of the repository's tracked docs/ and src/ files at TEXT_REVISION (sorted,
    concatenated; python/ and test/ added when short), tokenized with the checkpoint's
    tokenizer-compat/tokenizer.json. Test input for the opt-in `model` tests only: the tool itself never tokenizes."""
    from tokenizers import Tokenizer

    from ttiom_qwen4_teacher import load

    tok = Tokenizer.from_file(str(load.checkpoint_dir(None) / "tokenizer-compat" / "tokenizer.json"))
    cache: dict[str, list[int]] = {}

    def make(n: int) -> list[int]:
        ids: list[int] = []
        for dirs in (["docs", "src"], ["python", "test"]):
            if len(ids) >= n:
                break
            key = ",".join(dirs)
            if key not in cache:
                cache[key] = tok.encode(_text_at(TEXT_REVISION, dirs), add_special_tokens=False).ids
            ids += cache[key]
        if len(ids) < n:
            raise ValueError(f"the repository's texts at {TEXT_REVISION} give {len(ids)} ids, < {n}")
        return ids[:n]

    return make


@pytest.fixture(scope="session")
def opt_in_text() -> str:
    """The opt-in tests' docs/ and src/ text, for the default test that it stays fixed."""
    return _text_at(TEXT_REVISION, ["docs", "src"])
