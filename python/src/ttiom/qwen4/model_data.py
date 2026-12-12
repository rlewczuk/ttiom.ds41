# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's ModelData (ttiom.models): its served name and its chat encoder, rendering with the vendored
encoder (no tokenizer) as protocol parts and parsing a reply with the vendored tool-call detector."""

from collections.abc import Sequence
from pathlib import Path

from ttiom.models import ROOT, ModelData

THINK_END = "</think>"
CALL_OPEN, CALL_CLOSE = "<tool_call>", "</tool_call>"
ENDS = ("<|im_end|>", "<|endoftext|>")


class _Encoder:
    ends = ENDS

    def __init__(self):
        import ttiom.qwen4

        self._qwen4 = ttiom.qwen4
        self._encoder = ttiom.qwen4.encoding().Qwen4ChatEncoder(None)  # encode never calls the tokenizer
        self._detector = ttiom.qwen4.detector()

    def prompt(self, messages: list[dict], *, thinking: bool, effort: int | str | None = None) -> dict:
        segments = self._encoder.encode(
            messages,
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort=effort,
            preserve_thinking=True,
        )
        return {"parts": self._qwen4.segment_parts(segments)}

    def parse(self, tokens: Sequence, *, thinking: bool) -> dict | None:
        """Markers come from special tokens only: a special token's text ends with its marker, and the text before
        it (ByteCodec's U+FFFD flush) belongs to the text before. Text between or after calls is dropped."""
        reasoning, content, calls = [], [], []
        state = "reasoning" if thinking else "content"  # then "call" (its body in `body`), "after_call"
        body: list[str] = []
        texts = {"reasoning": reasoning, "content": content, "call": body}
        for token in tokens:
            marker = None
            text = token.text
            if token.special:
                marker = max((s for s in self._qwen4.SPECIALS if text.endswith(s)), key=len, default=None)
                if marker is None:
                    return None
                text = text[: -len(marker)]
            if state in texts:
                texts[state].append(text)
            if marker is None:
                continue
            if marker in ENDS:
                if state not in ("content", "after_call"):
                    return None
                return {
                    "role": "assistant",
                    "content": "".join(content),
                    "reasoning_content": "".join(reasoning),
                    "tool_calls": calls,
                }
            if marker == THINK_END and state == "reasoning":
                state = "content"
            elif marker == CALL_OPEN and state in ("content", "after_call"):
                state, body[:] = "call", []
            elif marker == CALL_CLOSE and state == "call":
                call = self._call("".join(body))
                if call is None:
                    return None
                calls.append(call)
                state = "after_call"
            else:
                return None
        return None  # no end

    def _call(self, body: str) -> dict | None:
        """One <tool_call> block's body as an OpenAI tool call (arguments as JSON text, values decoded without a
        schema); None unless the block gives exactly one call."""
        result = self._detector.detect_and_parse(CALL_OPEN + body + CALL_CLOSE, [])
        if len(result.calls) != 1:
            return None
        [call] = result.calls
        return {"type": "function", "function": {"name": call.name, "arguments": call.parameters}}


MODEL_DATA = ModelData(
    id="qwen4",
    served_name="qwen4-35b-a3b",
    encoder=_Encoder,
    ids=ROOT / "data" / "teacher" / "qwen4.ids.json",
    teacher_rows={"set": Path("teacher-qwen4/set"), "long": Path("teacher-qwen4/long")},
    speed_prompts=ROOT / "python" / "src" / "ttiom" / "eval" / "data" / "qwen4",
    think_end=THINK_END,
    call_markers=(CALL_OPEN,),
    bos=None,
    eos=248046,
    generation_prompt=(248045, 74455, 198, 248068),  # <|im_start|>assistant\n<think>
)
