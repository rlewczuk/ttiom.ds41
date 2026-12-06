# SPDX-License-Identifier: Apache-2.0
"""The tiny checkpoint: a random-config Qwen4MoeForConditionalGeneration with every layer kind (GDN, QSA, the Engram
layer), hc 4, an n-gram table in shards, indexer budget 16 with compress ratio 4 (selection sparse past 19
positions), a tiny vision tower and an `mtp.*` tensor, in the real checkpoint's key layout (< 1 MiB). Seeded, so
every build writes the same bytes: the tests' `tiny` fixture and test/data/qwen4/golden-tiny/ are made from it
(docs/REFDATA.md § Qwen golden data).

  python -m ttiom_qwen4_teacher.tiny DIR     writes the checkpoint into DIR
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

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


def build(out: Path | str, text: dict = TEXT, extra: dict[str, torch.Tensor] | None = None) -> Path:
    """The checkpoint of the text config `text` in `out` (created if needed); `extra` tensors are added to its
    last shard (None: one `mtp.*` tensor, as the real checkpoint has). Returns `out`."""
    out = Path(out)
    if extra is None:
        extra = {"mtp.fc_hidden.weight": torch.ones(4, 4, dtype=torch.bfloat16)}
    torch.manual_seed(0)
    model = Qwen4MoeForConditionalGeneration(
        Qwen4MoeConfig(text_config=text, vision_config=VISION, tie_word_embeddings=False)
    )
    _scale_up(model)
    _write(model.to(torch.bfloat16), out, extra)
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: python -m ttiom_qwen4_teacher.tiny DIR", file=sys.stderr)
        return 2
    print(build(args[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
