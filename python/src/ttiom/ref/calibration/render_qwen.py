# SPDX-License-Identifier: Apache-2.0
"""Qwen's renderer: a Sample -> its Qwen ids and decode spans through the shipped chat encoder (TEXTS's
`sessions` rendering), cut at a line boundary; and the span rules of each category. The same interface as
render.Renderer, so that fetch and check run one pipeline for both Models.

The encoder tokenizes data with allow_special=False, so no source text becomes a control id and nothing is dropped
as `special token`; raw text is tokenized the same way, without BOS (Qwen has none)."""

import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ttiom.ref.calibration.adapters import FILTER, Sample
from ttiom.ref.calibration.render import NO_LINE, Rendered
from ttiom.ref.calibration.sources import CODING_SESSION, QWEN4

CONVERSATIONS = frozenset({"chat", "agent", "math", CODING_SESSION})
TOOLS = frozenset({"agent", CODING_SESSION})  # a tool call inside a span, a tool turn outside
EFFORT = {"chat": "off", "thinking": "xhigh"}  # thinking_mode -> reasoning effort (xhigh: the rollouts' effort)


def production() -> "QwenRenderer":
    """The checkpoint's tokenizer and the vendored encoder, both verified against their pins."""
    from ttiom import paths, qwen4

    return QwenRenderer(qwen4.encoder(), paths.require("TTIOM_QWEN4_CHECKPOINT_DIR"))


def _find(ids: np.ndarray, run: list[int]) -> np.ndarray:
    """The start indices of `run` in ids."""
    n = len(ids) - len(run) + 1
    if n <= 0:
        return np.zeros(0, np.int64)
    hit = np.ones(n, dtype=bool)
    for j, x in enumerate(run):
        hit &= ids[j : j + n] == x
    return np.flatnonzero(hit)


class QwenRenderer:
    """`encoder`: a Qwen4ChatEncoder (ttiom.qwen4.encoder()); `checkpoint_dir`: where its tiktoken.model is."""

    bos = None
    model = QWEN4

    def __init__(self, encoder, checkpoint_dir: Path | str):
        self.encoder, self.tokenizer = encoder, encoder.tok
        self.checkpoint_dir = Path(checkpoint_dir)
        tok, special = self.tokenizer, self.tokenizer.special_tokens
        self.im_start, self.im_end = special["<|im_start|>"], special["<|im_end|>"]
        self.think, self.tool_call = special["<think>"], special["<tool_call>"]
        self.first_special = min(special.values())
        self.header = [self.im_start, *tok.tokenize_segment("assistant\n", allow_special=False), self.think]
        self.tool_turn = [self.im_start, *tok.tokenize_segment("tool\n", allow_special=False)]
        encoding = tok.encoding
        self._newline = np.array(
            [encoding.decode_single_token_bytes(i).endswith(b"\n") for i in range(encoding.n_vocab)], dtype=bool
        )

    def teacher_ids(self, text: str) -> np.ndarray:
        """A Teacher text's ids as qwen4.ids.json has them: its special texts matched."""
        return np.array(self.tokenizer.tokenize_segment(text, allow_special=True), dtype=np.uint32)

    def provenance(self) -> dict:
        from ttiom.qwen4.encoder import PIN

        tiktoken_model = (self.checkpoint_dir / "tiktoken.model").read_bytes()
        return {
            "model": QWEN4,
            "tokenizer_sha256": hashlib.sha256(tiktoken_model).hexdigest(),
            "tiktoken_version": version("tiktoken"),
            "encoder_sha256": PIN,
        }

    def _conversation(self, messages: list[dict], effort: str, limit: int | None) -> tuple[list[int], bool]:
        """sessions.render's ids, segment by segment, stopping once past `limit` ids (the first ids do not depend on
        later segments); and whether the render is whole."""
        from ttiom.quality.sessions import encoder_inputs

        plain, tools = encoder_inputs(messages)
        segments = self.encoder.encode(plain, tools, reasoning_effort=effort, preserve_thinking=True)
        ids: list[int] = []
        for s in segments:
            ids += self.tokenizer.tokenize_segment(s.text, allow_special=s.allow_special)
            if limit is not None and len(ids) > limit:
                return ids, False
        return ids, True

    def spans(self, ids: np.ndarray) -> list[tuple[int, int]]:
        """Each <|im_start|>assistant\\n<think> opens a span after it; the next <|im_end|>, or the end, closes it."""
        ends = np.flatnonzero(ids == self.im_end)
        out = []
        for h in _find(ids, self.header):
            s = int(h) + len(self.header)
            k = np.searchsorted(ends, s)
            out.append((s, int(ends[k]) if k < len(ends) else len(ids)))
        return out

    def render(self, sample: Sample, thinking_mode: str | None, max_tokens: int | None = None) -> Rendered | str:
        """The document of sample, or the reason it is dropped: FILTER when the encoder refuses it (ValueError, e.g.
        unparseable tool arguments), NO_LINE when it needs a cut and has no line boundary."""
        if sample.text is not None:
            ids = np.array(self.tokenizer.tokenize_segment(sample.text, allow_special=False), dtype=np.uint32)
            spans = []
        else:
            try:
                raw, whole = self._conversation(sample.messages, EFFORT[thinking_mode], max_tokens)
            except ValueError:
                return FILTER
            ids = np.array(raw, dtype=np.uint32)
            spans = self.spans(ids)
            turns = sum(m["role"] == "assistant" for m in sample.messages)
            if whole and len(spans) != turns:
                raise RuntimeError(f"{len(spans)} decode spans for {turns} assistant messages")
        if max_tokens is not None and len(ids) > max_tokens:
            lines = np.flatnonzero(self._newline[ids[:max_tokens]])
            if not len(lines):
                return NO_LINE
            cut = int(lines[-1]) + 1
            ids = ids[:cut]
            spans = [(s, min(e, cut)) for s, e in spans if s < cut]
        return Rendered(ids, spans)

    def violations(self, category: str, ids: np.ndarray, spans: list[tuple[int, int]]) -> list[str]:
        """What breaks the category's span rules: raw text has no span and no control id; a conversation has >= 1
        span, each after <|im_start|>assistant\\n<think> and ending at <|im_end|> or the end; an agent or
        coding-session document has a <tool_call> inside a span and a tool turn outside every span."""
        if category not in CONVERSATIONS:
            out = [f"{len(spans)} decode spans in a {category} document"] if spans else []
            control = np.flatnonzero(ids >= self.first_special)
            if len(control):
                out.append(f"control id {int(ids[control[0]])} at {int(control[0])} in a {category} document")
            return out
        if not spans:
            return ["no decode span"]
        out, end, h = [], 0, len(self.header)
        for s, e in spans:
            if not (end <= s - h and s < e <= len(ids)):
                out.append(f"span [{s}, {e}) is out of order or out of range")
                continue
            if ids[s - h : s].tolist() != self.header:
                out.append(f"span [{s}, {e}) does not follow a generation header")
            if e < len(ids) and ids[e] != self.im_end:
                out.append(f"span [{s}, {e}) does not end at <|im_end|>")
            end = e
        if category in TOOLS:
            if not any((ids[s:e] == self.tool_call).any() for s, e in spans):
                out.append("no <tool_call> inside a span")
            inside = np.zeros(len(ids), dtype=bool)
            for s, e in spans:
                inside[s:e] = True
            if not any(not inside[t] for t in _find(ids, self.tool_turn)):
                out.append("no tool turn outside the spans")
        return out
