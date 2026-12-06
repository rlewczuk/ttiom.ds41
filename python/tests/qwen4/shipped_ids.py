# SPDX-License-Identifier: Apache-2.0
"""The shipped Qwen4Tokenizer's ids (transformers' AutoTokenizer, trust_remote_code), run in the Teacher venv by
test_shipped.py: JSON in on stdin, {"checkpoint", "texts": {name: text}, "seg_tokens", "chat": {"messages",
"tools", "reasoning_effort"}}; JSON out on stdout, {"texts": {name: ids}, "chat": ids}. Writes only
transformers' copy of the remote code (HF_MODULES_CACHE)."""

import json
import sys
import types

request = json.load(sys.stdin)
from transformers import AutoTokenizer  # noqa: E402

# tokenization_qwen4.py imports xgrammar inside init_xgrammar only (SGLang's hook), but transformers checks every
# import of the file first: a stub stands in for it.
sys.modules.setdefault("xgrammar", types.ModuleType("xgrammar"))
tok = AutoTokenizer.from_pretrained(request["checkpoint"], trust_remote_code=True)
n = request["seg_tokens"]
out = {"texts": {name: tok.tokenize_segment(text, allow_special=True)[:n] for name, text in request["texts"].items()}}
chat = request["chat"]
ids = tok.apply_chat_template(
    chat["messages"],
    tools=chat["tools"],
    add_generation_prompt=False,
    tokenize=True,
    reasoning_effort=chat["reasoning_effort"],
    preserve_thinking=True,
)
if isinstance(ids, dict) or hasattr(ids, "keys"):
    ids = ids["input_ids"]
out["chat"] = [int(i) for i in ids]
json.dump(out, sys.stdout)
