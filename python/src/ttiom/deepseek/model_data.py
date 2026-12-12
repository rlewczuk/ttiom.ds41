# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's ModelData (ttiom.models): its served name and its chat encoder, over ttiom.client.encoding
(imported when an encoder is built)."""

from collections.abc import Sequence
from pathlib import Path

from ttiom.models import ROOT, ModelData

EFFORT_NAMES = ("low", "high", "max")  # the encoding's names; otherwise an integer 1-100


class _Encoder:
    def __init__(self):
        from ttiom.client import encoding

        self._encoding = encoding
        self.ends = (encoding.eos_token,)

    def prompt(self, messages: list[dict], *, thinking: bool, effort: int | str | None = None) -> dict:
        mode = "thinking" if thinking else "chat"
        return {"text": self._encoding.encode_messages(messages, thinking_mode=mode, reasoning_effort=_effort(effort))}

    def parse(self, tokens: Sequence, *, thinking: bool) -> dict | None:
        text = "".join(t.text for t in tokens)
        try:
            return self._encoding.parse_message_from_completion_text(text, "thinking" if thinking else "chat")
        except (AssertionError, ValueError):  # the parser's asserts, and its tool-call parsing
            return None


def _effort(effort: int | str | None) -> int | str | None:
    """`effort` as the encoding takes it (an integer string made an int); ValueError naming it otherwise."""
    if effort is None or effort in EFFORT_NAMES:
        return effort
    value = int(effort) if isinstance(effort, str) and effort.isdecimal() else effort
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 100:
        return value
    raise ValueError(f"reasoning effort {effort}: an integer 1-100 or one of {', '.join(EFFORT_NAMES)}")


MODEL_DATA = ModelData(
    id="deepseek",
    served_name="deepseek-v4.1-flash",
    encoder=_Encoder,
    ids=ROOT / "data" / "teacher" / "set.ids.json",
    teacher_rows={"set": Path("teacher")},
    speed_prompts=ROOT / "python" / "src" / "ttiom" / "eval" / "data" / "deepseek",
    think_end="</think>",
    call_markers=("｜DSML｜",),
    bos=0,
    eos=1,
    generation_prompt=None,
)
