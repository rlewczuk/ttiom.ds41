# SPDX-License-Identifier: Apache-2.0
"""Simulated agentic coding sessions from Open-SWE-Traces (Qwen3.8-Flash-Next rollouts on SWE-rebench-V2 tasks),
rendered with Qwen's shipped chat encoder: one trajectory as a Sample (CALIB), and the long sample, trajectories of
one repository chained (the Qwen Teacher's long text, data/teacher/qwen4-long.json).

Ids always come from the encoder's segments, each tokenized with its own allow_special: tokenizing the joined text
in one pass gives other ids (a tool result ending in "\\n" merges with the encoder's "\\n")."""

import dataclasses
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ttiom.quality.ids import TEXTS_DIR
from ttiom.qwen4 import encoder as qwen4_encoder
from ttiom.qwen4.encoder import PIN as ENCODER_PIN
from ttiom.qwen4.tokenizer import PINS as TOKENIZER_PINS
from ttiom.ref.calibration.adapters import FILTER, Sample
from ttiom.ref.calibration.sample import visit_order

ALLOWED_LICENSES = ("MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause")
FILTERS = {"resolved": 1, "licenses": list(ALLOWED_LICENSES)}
# Token categories by the encoder's segment tags.
CATEGORIES = ("system", "user", "tool_result", "reasoning", "content", "tool_call", "frame")
TAIL = 2048  # the positions the eval scores: the manifest records their composition
MANIFEST = TEXTS_DIR / "qwen4-long.json"  # the long sample's recipe and result
_COLUMNS = ("repo", "license", "resolved", "trajectory_id")


def category(tag: str) -> str:
    if tag.startswith(("sys/", "tools/")):
        return "system"
    if tag.startswith("tc/"):
        return "tool_call"
    return {
        "user/content": "user",
        "tool/content": "tool_result",
        "asst/think": "reasoning",
        "asst/content": "content",
    }.get(tag, "frame")  # role frames: <|im_start|>role, <|im_end|>


def _tool(spec: dict) -> dict:
    """A tool in OpenAI form; Anthropic's {name, description, input_schema} (the claudecode files) converted."""
    if spec.get("type") == "function" and "function" in spec:
        return spec
    function = {"name": spec["name"], "description": spec.get("description", "")}
    function["parameters"] = spec.get("input_schema", spec.get("parameters", {"type": "object", "properties": {}}))
    return {"type": "function", "function": function}


def _passes(row: dict, filters: dict) -> bool:
    return row["resolved"] == filters["resolved"] and row["license"] in filters["licenses"]


def trajectory(row: dict, filters: dict) -> Sample | str:
    """One Open-SWE-Traces row -> a Sample of OpenAI-form messages ending at the last assistant message, or FILTER
    unless `resolved` and the repository's `license` pass `filters`. The tools ride on the system message, as the
    Toucan adapter's do; tool messages (no ids in the source) get the ids of the preceding assistant's calls in
    order."""
    if not _passes(row, filters):
        return FILTER
    tools = [_tool(json.loads(s)) for s in row.get("tools") or []]
    out: list[dict] = []
    pending: list[str] = []
    for m in row["messages"]:
        role = m["role"]
        if role == "assistant":
            calls = [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]},
                }
                for c in m.get("tool_calls") or []
            ]
            message = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                message["reasoning_content"] = m["reasoning_content"]
            if calls:
                message["tool_calls"] = calls
            pending = [c["id"] for c in calls]
            out.append(message)
        elif role == "tool":
            message = {"role": "tool", "content": m.get("content") or ""}
            if pending:
                message["tool_call_id"] = pending.pop(0)
            out.append(message)
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    if tools:
        if out and out[0]["role"] == "system":
            out[0]["tools"] = tools
        else:
            out.insert(0, {"role": "system", "content": "", "tools": tools})
    last = max((i for i, m in enumerate(out) if m["role"] == "assistant"), default=-1)
    return Sample(messages=out[: last + 1]) if last >= 0 else FILTER


@dataclasses.dataclass(frozen=True)
class Rendered:
    ids: list[int]
    text: str
    tags: list[str]  # the segment tag of each id


def encoder_inputs(messages: list[dict]) -> tuple[list[dict], list[dict] | None]:
    """The encoder's (messages, tools): the system messages' `tools` taken off them, a system message left empty
    dropped."""
    tools: list[dict] = []
    plain: list[dict] = []
    for m in messages:
        if m["role"] == "system":
            tools += m.get("tools") or []
            m = {k: v for k, v in m.items() if k != "tools"}
            if not m.get("content"):
                continue
        plain.append(m)
    return plain, tools or None


def render_tagged(messages: list[dict], reasoning_effort: str, *, encoder=None) -> Rendered:
    """`render` with the segment tag of every id."""
    enc = encoder or qwen4_encoder()
    plain, tools = encoder_inputs(messages)
    segments = enc.encode(plain, tools, reasoning_effort=reasoning_effort, preserve_thinking=True)
    ids: list[int] = []
    tags: list[str] = []
    for s in segments:
        t = enc.tok.tokenize_segment(s.text, allow_special=s.allow_special)
        ids += t
        tags += [s.tag] * len(t)
    return Rendered(ids, "".join(s.text for s in segments), tags)


def render(messages: list[dict], reasoning_effort: str, *, encoder=None) -> tuple[list[int], str]:
    """Messages (a system message's `tools` go to the encoder's tools; a system message left empty is dropped) ->
    (ids, text) by the shipped encoder, thinking preserved, no generation prompt. `encoder`: default
    ttiom.qwen4.encoder()."""
    r = render_tagged(messages, reasoning_effort, encoder=encoder)
    return r.ids, r.text


def shares(tags: list[str]) -> dict[str, float]:
    """The share of each category among the ids of `tags`, in CATEGORIES order."""
    counts = Counter(category(t) for t in tags)
    return {c: counts[c] / len(tags) for c in CATEGORIES}


def composition_ok(s: dict[str, float]) -> bool:
    """ "Tool calls, not prose": tool results the largest category and >= 40 %, tool results plus calls >= 50 %."""
    results = s["tool_result"]
    return results >= max(s.values()) and results >= 0.40 and results + s["tool_call"] >= 0.50


@dataclasses.dataclass(frozen=True)
class LongSample:
    repository: str
    trajectory_ids: list[str]  # those used, in order
    messages: list[dict]
    ids: list[int]
    text: str
    tags: list[str]


def _chain(samples: list[Sample]) -> tuple[list[dict], list[int]]:
    """The first trajectory whole, each later one from its first user message; and where each one starts."""
    messages, starts = [], []
    for n, sample in enumerate(samples):
        m = sample.messages
        first = 0 if n == 0 else next(i for i, x in enumerate(m) if x["role"] == "user")
        starts.append(len(messages))
        messages += m[first:]
    return messages, starts


def _cut(messages: list[dict], target: int, effort: str, enc) -> tuple[int, Rendered] | None:
    """The number of messages up to the first assistant message at which the render reaches `target` ids, and that
    render; None when the whole does not reach it."""
    ends = [i + 1 for i, m in enumerate(messages) if m["role"] == "assistant"]
    best = render_tagged(messages[: ends[-1]], effort, encoder=enc)
    if len(best.ids) < target:
        return None
    lo, hi = 0, len(ends) - 1  # best is the render up to ends[hi]
    while lo < hi:
        mid = (lo + hi) // 2
        r = render_tagged(messages[: ends[mid]], effort, encoder=enc)
        if len(r.ids) >= target:
            hi, best = mid, r
        else:
            lo = mid + 1
    return ends[lo], best


def long_sample(parquet: Path, seed: str, target: int, effort: str, filters: dict, *, encoder=None) -> LongSample:
    """The long sample of an Open-SWE-Traces parquet file: repositories in visit_order(seed, "repo", ...), their kept
    trajectories in visit_order(seed, repo, ...); the first repository whose chained session, cut after the first
    assistant message reaching `target` ids, passes composition_ok. ValueError when none does."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    enc = encoder or qwen4_encoder()
    table = pq.read_table(parquet, columns=[*_COLUMNS, "messages", "tools"])
    keys = table.select(list(_COLUMNS)).to_pylist()
    kept: dict[str, list[str]] = {}
    for k in keys:
        if _passes(k, filters):
            kept.setdefault(k["repo"], []).append(k["trajectory_id"])
    repos = sorted(kept)
    for r in visit_order(seed, "repo", repos):
        repo = repos[r]
        tids = kept[repo]
        order = [tids[i] for i in visit_order(seed, repo, tids)]
        rows = {x["trajectory_id"]: x for x in table.filter(pc.field("repo") == repo).to_pylist()}
        samples = [trajectory(rows[t], filters) for t in order]
        pairs = [(t, s) for t, s in zip(order, samples, strict=True) if s is not FILTER]
        messages, starts = _chain([s for _, s in pairs])
        cut = _cut(messages, target, effort, enc)
        if cut is None or not composition_ok(shares(cut[1].tags)):
            continue
        n, rendered = cut
        used = [t for (t, _), start in zip(pairs, starts, strict=True) if start < n]
        return LongSample(repo, used, messages[:n], rendered.ids, rendered.text, rendered.tags)
    raise ValueError(f"{parquet}: no repository reaches {target} tokens with tool results dominating")


def _share_table(tags: list[str]) -> dict:
    tag_counts = Counter(tags)
    return {
        "categories": {c: round(v, 6) for c, v in shares(tags).items()},
        "tags": {t: round(tag_counts[t] / len(tags), 6) for t in sorted(tag_counts)},
    }


def ids_bytes(ids: list[int]) -> bytes:
    """The ids as u32 little-endian, the form the manifest's ids sha256 is of."""
    return np.asarray(ids, dtype="<u4").tobytes()


def manifest_result(sample: LongSample) -> dict:
    """The manifest's `result`: what the build made, with the sha256 of long.txt (UTF-8) and of the ids."""
    return {
        "repository": sample.repository,
        "trajectory_ids": sample.trajectory_ids,
        "messages": len(sample.messages),
        "tokens": len(sample.ids),
        "shares": {"whole": _share_table(sample.tags), f"last_{TAIL}": _share_table(sample.tags[-TAIL:])},
        "sha256": {
            "long.txt": hashlib.sha256(sample.text.encode()).hexdigest(),
            "ids_u32le": hashlib.sha256(ids_bytes(sample.ids)).hexdigest(),
        },
        "pins": {
            "tiktoken.model": TOKENIZER_PINS["tiktoken.model"],
            "tokenizer_config.json": TOKENIZER_PINS["tokenizer_config.json"],
            "encoding_qwen4.py": ENCODER_PIN,
            "tokenization_qwen4.py": TOKENIZER_PINS["tokenization_qwen4.py"],
        },
    }
