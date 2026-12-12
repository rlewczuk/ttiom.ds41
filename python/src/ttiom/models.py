# SPDX-License-Identifier: Apache-2.0
"""The Models the Python side knows, keyed by their served name (the engine's ready.model): each Model's ModelData,
defined in ttiom.<model>.model_data and imported on lookup. This module names Model ids only; the served names live
in the per-Model modules. It imports neither ttiom.client nor ttiom.eval, so both can import it."""

import importlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from ttiom.client import Token

__all__ = ["MODELS", "ROOT", "ChatEncoder", "ModelData", "by_id", "model_data"]

# The Model ids: ttiom.<id>.model_data's MODEL_DATA is the Model's ModelData.
MODELS = ("deepseek", "qwen4")
# The checkout (the editable install keeps the package inside it): ModelData's checkout paths start here.
ROOT = Path(__file__).resolve().parents[3]


class ChatEncoder(Protocol):
    """A Model's chat format on the client side: renders a conversation as a prompt and parses a reply."""

    ends: tuple[str, ...]  # the end-token texts, the primary first

    def prompt(self, messages: list[dict], *, thinking: bool, effort: int | str | None = None) -> dict:
        """The keyword arguments of Engine.generate for `messages` with the generation prompt: {"text": str} or
        {"parts": [str | {"special": str}]}. `effort` in the Model's own names. ValueError: the Model refuses."""
        ...

    def parse(self, tokens: "Sequence[Token]", *, thinking: bool) -> dict | None:
        """The reply's tokens (its end included) as {"role": "assistant", "content", "reasoning_content",
        "tool_calls"} (tool_calls in the OpenAI form); None when they do not parse."""
        ...


@dataclass(frozen=True)
class ModelData:
    id: str  # MODELS' id: ttiom.<id>, fake.model
    served_name: str  # ready.model
    encoder: Callable[[], ChatEncoder]  # builds a new encoder; no tokenizer, no checkpoint
    # ttiom-eval's (docs/MODELS.md § 6.14)
    ids: Path  # the Teacher set's ids file, in the checkout
    teacher_rows: Mapping[str, Path]  # Teacher set name -> its rows dir, relative to $TTIOM_DATA_DIR
    speed_prompts: Path  # the speed prompts' dir, in the checkout
    think_end: str  # the special token that ends reasoning
    call_markers: tuple[str, ...]  # special tokens (Qwen) or their substrings (DeepSeek) that mark a tool call
    bos: int | None  # a speed prompt's lead id; None: none
    eos: int  # the end id of quality rows (rows.write_rows' eos)
    # The ids an assistant turn's prompt ends with (drift's turn boundaries); None: not verified for the Model
    generation_prompt: tuple[int, ...] | None


def by_id(model_id: str) -> ModelData:
    """The ModelData of the Model with this MODELS id; KeyError naming it for none."""
    if model_id not in MODELS:
        raise KeyError(f"{model_id!r}: no Model has this id; known: {', '.join(MODELS)}")
    return importlib.import_module(f"ttiom.{model_id}.model_data").MODEL_DATA


def model_data(served_name: str) -> ModelData:
    """The ModelData of the Model served under `served_name`; KeyError naming it for none."""
    known = []
    for model in MODELS:
        data = by_id(model)
        if data.served_name == served_name:
            return data
        known.append(data.served_name)
    raise KeyError(f"{served_name!r}: no Model is served under this name; known: {', '.join(known)}")
