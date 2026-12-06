# SPDX-License-Identifier: Apache-2.0
"""The tiny checkpoint: a random-config Qwen4MoeForConditionalGeneration with every layer kind (GDN, QSA, the Engram
layer), hc 4, an n-gram table in shards, indexer budget 16 with compress ratio 4 (selection sparse past 19
positions), a tiny vision tower and an `mtp.*` tensor, in the real checkpoint's key layout; plus two broken variants.
Made once per session in the test temp dir (< 1 MiB each)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

import ttiom_qwen4_teacher  # noqa: F401  (python/src on sys.path, fla hidden)

from ttiom import paths  # isort: skip  (python/src: ttiom_qwen4_teacher puts it on sys.path)

VOCAB = 320
TEXT = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    moe_intermediate_size=16,
    shared_expert_intermediate_size=16,
    num_experts_per_tok=2,
    num_experts=4,
    hc_count=4,
    hc_lowrank=8,
    ple_layer_ids=[2],
    ple_embed_dim=32,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=50,
    make_ngram_vocab_size_divisible_by=8,
    split_ngram_parts=2,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=16,
    indexer_compress_ratio=4,
    output_gate_type="sigmoid",
    eos_token_id=300,
    bos_token_id=300,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    rope_parameters={
        "mrope_interleaved": True,
        "mrope_section": [1, 1, 0],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000,
        "rope_type": "default",
    },
    max_position_embeddings=4096,
    tie_word_embeddings=False,
)
VISION = dict(
    depth=1,
    hidden_size=16,
    intermediate_size=16,
    num_heads=2,
    out_hidden_size=64,
    patch_size=2,
    spatial_merge_size=1,
    temporal_patch_size=1,
    num_position_embeddings=16,
    deepstack_visual_indexes=[],
)


def pytest_configure(config):
    # Before any tmp_path: pytest picks its base temp directory lazily, from tempfile.gettempdir().
    paths.apply_tmp_dir()


def _scale_up(model) -> None:
    """Random weights big enough that the parts' rounding shows in the logits and the router's choices differ."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or name.endswith(("A_log", "dt_bias")):
                continue
            p.copy_((torch.randn(p.shape, generator=g) * (0.5 / max(1, p.shape[-1]) ** 0.5) * 4).to(p.dtype))


def _write(model, out: Path, extra: dict[str, torch.Tensor]) -> None:
    """save_pretrained (it writes the real layout: model.language_model.*, n-gram shard_<i>), then the extra tensors
    added to the file, sharded with an index as the real checkpoint."""
    model.save_pretrained(out, max_shard_size="200KB")
    index = json.loads((out / "model.safetensors.index.json").read_text())
    last = sorted(set(index["weight_map"].values()))[-1]
    tensors = load_file(out / last)
    tensors.update(extra)
    save_file(tensors, out / last, metadata={"format": "pt"})
    index["weight_map"].update({k: last for k in extra})
    (out / "model.safetensors.index.json").write_text(json.dumps(index))


@pytest.fixture(scope="session")
def text() -> dict:
    """The tiny checkpoint's text config as conftest sets it (the tests' own copy of its dims)."""
    return dict(TEXT)


@pytest.fixture(scope="session")
def tiny(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("tiny-qwen4")
    torch.manual_seed(0)
    model = Qwen4MoeForConditionalGeneration(
        Qwen4MoeConfig(text_config=TEXT, vision_config=VISION, tie_word_embeddings=False)
    )
    _scale_up(model)
    _write(model.to(torch.bfloat16), out, {"mtp.fc_hidden.weight": torch.ones(4, 4, dtype=torch.bfloat16)})
    return out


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
    out = tmp_path_factory.mktemp("tiny-qwen4-q")
    torch.manual_seed(0)
    model = Qwen4MoeForConditionalGeneration(
        Qwen4MoeConfig(text_config=TEXT_Q, vision_config=VISION, tie_word_embeddings=False)
    )
    _scale_up(model)
    _write(model.to(torch.bfloat16), out, {})
    return out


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
