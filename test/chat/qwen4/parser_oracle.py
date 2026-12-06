# SPDX-License-Identifier: Apache-2.0
"""The oracle of ttiom_chat's Qwen output parser: Qwen's own encoder and SGLang detector (both vendored) over the
cases below.

    uv run --project python python test/chat/qwen4/parser_oracle.py --write   rewrite its cases (OUT)
    uv run --project python python test/chat/qwen4/parser_oracle.py --check   fail unless it is current

Each line is {"name", "start": {"kind": "reasoning"|"content"|"calls"|"invoke", "tool"?}, "tools", "completion",
"expected": {"reasoning", "content", "tool_calls": [{"name", "arguments"}]}}. `completion` is the text the encoder
renders for an assistant turn after the generation prompt of a short chat (reasoning: effort high; content: off;
calls and invoke: off plus the forced-call trailer, "<tool_call>\n" and, for invoke, "<function=TOOL>\n"), ending at
<|im_end|> (its "\n" cut). `expected`: with the end text (<|im_end|> or <|endoftext|>) cut, `reasoning` is the text
before </think> for a reasoning start ("" otherwise); `content` and the calls are Qwen4Detector.detect_and_parse of
the rest (prefixed with the trailer text for calls and invoke), each call's `arguments` its `parameters` text.
Edited cases are str.replace edits of a rendered case's completion. No client text (`tools`, `expected`) holds a
special text (ttiom.qwen4.SPECIALS).

Cases:
- each start: reasoning_plain, content_plain, calls_one, invoke_one; with calls: reasoning_one_call,
  reasoning_content_and_call, content_one_call, content_text_and_call, calls_parallel, invoke_then_another,
  no_arguments; multi-line content: multiline_content; non-ASCII: non_ascii.
- values: schema-typed: value_types; typed values the detector keeps raw: mistyped for the schema:
  mistyped_values; no schema: no_schema_values; NaN and Infinity: nan_infinity; big integers: big_integers;
  -0.0: negative_zero; string values holding markup: markup_in_values; or newlines: newlines_in_values.
- edited: an <|endoftext|> end: endoftext_end; text between and after calls: text_between_and_after_calls; a
  malformed last block: malformed_last_block; a call cut by the end: call_cut_by_end.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import ttiom.qwen4

OUT = Path(__file__).resolve().parents[3] / "test" / "data" / "chat" / "qwen4" / "parser_cases.jsonl"
IM_END, ENDOFTEXT = "<|im_end|>", "<|endoftext|>"
THINK_C, TOOL_CALL_O = "</think>", "<tool_call>"


def tool(name, properties=None):
    return {
        "type": "function",
        "function": {"name": name, "description": "", "parameters": {"type": "object", "properties": properties or {}}},
    }


def call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


def assistant(content, reasoning=None, calls=None):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if calls:
        m["tool_calls"] = calls
    return m


WEATHER = tool("get_weather", {"city": {"type": "string"}, "days": {"type": "integer"}})
TIME = tool("get_time", {"zone": {"type": "string"}})
PING = tool("ping")
TYPED = tool(
    "typed",
    {
        "s": {"type": "string"},
        "i": {"type": "integer"},
        "f": {"type": "number"},
        "b": {"type": "boolean"},
        "n": {"type": "null"},
        "a": {"type": "array"},
        "o": {"type": "object"},
        "e": {"enum": ["C", "F"]},
        "u": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    },
)
TEXT = tool("text", {"body": {"type": "string"}, "note": {"type": "string"}})
PARIS = call("get_weather", {"city": "Paris"})
ROME = call("get_weather", {"city": "Rome", "days": 3})
OSLO_TIME = call("get_time", {"zone": "Europe/Oslo"})

REASONING = {"kind": "reasoning"}
CONTENT = {"kind": "content"}
CALLS = {"kind": "calls"}


def invoke(name):
    return {"kind": "invoke", "tool": name}


# name → (start, tools, assistant turn)
CASES = {
    "reasoning_plain": (REASONING, [], assistant("The answer is 4.", "2 + 2 = 4.")),
    "content_plain": (CONTENT, [], assistant("Hello! How can I help?")),
    "calls_one": (CALLS, [WEATHER], assistant("", calls=[PARIS])),
    "invoke_one": (invoke("get_weather"), [WEATHER, TIME], assistant("", calls=[ROME])),
    "reasoning_one_call": (REASONING, [WEATHER], assistant("", "Need the weather.", [PARIS])),
    "reasoning_content_and_call": (REASONING, [WEATHER], assistant("Checking.", "Call it.", [ROME])),
    "content_one_call": (CONTENT, [WEATHER], assistant("", calls=[PARIS])),
    "content_text_and_call": (CONTENT, [WEATHER, TIME], assistant("Let me check.", calls=[OSLO_TIME])),
    "calls_parallel": (CALLS, [WEATHER, TIME], assistant("", calls=[PARIS, ROME, OSLO_TIME])),
    "invoke_then_another": (invoke("get_time"), [WEATHER, TIME], assistant("", calls=[OSLO_TIME, PARIS])),
    "no_arguments": (REASONING, [PING], assistant("", "Ping.", [call("ping", {})])),
    "multiline_content": (CONTENT, [], assistant("Line one.\n\nLine two:\n- a\n- b")),
    "non_ascii": (
        REASONING,
        [tool("天气", {"城市": {"type": "string"}})],
        assistant("北京今天晴 ☀️", "用户问天气 🤔", [call("天气", {"城市": "北京 🏙"})]),
    ),
    "value_types": (
        CALLS,
        [TYPED],
        assistant(
            "",
            calls=[
                call(
                    "typed",
                    {
                        "s": "text",
                        "i": 42,
                        "f": 2.5,
                        "b": True,
                        "n": None,
                        "a": [1, "x", {"k": 0.1}],
                        "o": {"z": 1, "a": "b"},
                        "e": "C",
                        "u": 7,
                    },
                )
            ],
        ),
    ),
    "mistyped_values": (
        CALLS,
        [TYPED],
        assistant(
            "",
            calls=[
                call(
                    "typed",
                    {"i": "abc", "f": "fast", "b": "yes", "n": 0, "a": {"x": 1}, "o": [1, 2], "s": 42, "u": 3.5},
                ),
                call("typed", {"i": 3.0, "f": True}),
            ],
        ),
    ),
    "no_schema_values": (
        CALLS,
        [TYPED],
        assistant(
            "",
            calls=[
                call("typed", {"extra": 5, "words": "not json", "list": [1, 2]}),
                call("undeclared", {"x": 1.5, "y": "z", "flag": False}),
            ],
        ),
    ),
    "nan_infinity": (
        CALLS,
        [TYPED],
        assistant("", calls=[call("typed", {"f": float("nan"), "i": float("inf"), "x": float("-inf")})]),
    ),
    "big_integers": (
        CALLS,
        [TYPED],
        assistant("", calls=[call("typed", {"i": 2**64 + 1, "f": -(2**70), "x": 123456789012345678901234567890})]),
    ),
    "negative_zero": (CALLS, [TYPED], assistant("", calls=[call("typed", {"f": -0.0, "i": -0.0, "x": -0.0})])),
    "markup_in_values": (
        CALLS,
        [TEXT],
        assistant(
            "",
            calls=[call("text", {"body": "<b>bold</b> and a < b, x</function> y", "note": "<parameter=k> -> >"})],
        ),
    ),
    "newlines_in_values": (
        REASONING,
        [TEXT],
        assistant(
            "Writing.",
            "Write it.",
            [call("text", {"body": "def f(x):\n    return x < 3\n\n", "note": "\nleading and trailing\n"})],
        ),
    ),
}

# name → (rendered case, (old, new) edits of its completion)
EDITED = {
    "endoftext_end": ("reasoning_content_and_call", [(IM_END, ENDOFTEXT)]),
    "text_between_and_after_calls": (
        "calls_parallel",
        [
            ("</tool_call><tool_call>", "</tool_call>Between.<tool_call>"),
            ("</tool_call>" + IM_END, "</tool_call>Done." + IM_END),
        ],
    ),
    "malformed_last_block": (
        "calls_parallel",
        [("</parameter>\n</function>\n</tool_call>" + IM_END, "</parameter>\n</func>\n</tool_call>" + IM_END)],
    ),
    "call_cut_by_end": ("content_text_and_call", [("\n</parameter>\n</function>\n</tool_call>" + IM_END, "")]),
}

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


def trailer(start) -> str:
    if start["kind"] == "calls":
        return "<tool_call>\n"
    if start["kind"] == "invoke":
        return f"<tool_call>\n<function={start['tool']}>\n"
    return ""


def completion(start, tools, turn) -> str:
    encoder = ttiom.qwen4.encoding().Qwen4ChatEncoder(None)
    effort = "high" if start["kind"] == "reasoning" else "off"
    messages = [SYSTEM, {"role": "user", "content": "Hi"}]
    prompt = encoder.render_string(messages, tools, add_generation_prompt=True, reasoning_effort=effort)
    prompt += trailer(start)
    full = encoder.render_string(messages + [copy.deepcopy(turn)], tools, reasoning_effort=effort)
    assert full.startswith(prompt) and full.endswith(IM_END + "\n"), "the assistant turn changed the prompt"
    return full[len(prompt) : -1]


def expected(start, tools, text) -> dict:
    for end in (IM_END, ENDOFTEXT):
        if text.endswith(end):
            text = text[: -len(end)]
            break
    reasoning = ""
    if start["kind"] == "reasoning":
        reasoning, sep, text = text.partition(THINK_C)
        assert sep, "no </think>"
    result = ttiom.qwen4.detector().detect_and_parse(trailer(start) + text, tools)
    calls = [{"name": c.name, "arguments": c.parameters} for c in result.calls]
    return {"reasoning": reasoning, "content": result.normal_text, "tool_calls": calls}


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def records() -> list[dict]:
    assert len(CASES) + len(EDITED) >= 20
    rendered = {}
    for name, (start, tools, turn) in CASES.items():
        rendered[name] = (start, tools, completion(start, tools, turn))
    for name, (base, edits) in EDITED.items():
        start, tools, text = rendered[base]
        for old, new in edits:
            assert old in text, (name, old)
            text = text.replace(old, new)
        rendered[name] = (start, tools, text)
    out = []
    for name, (start, tools, text) in rendered.items():
        record = {
            "name": name,
            "start": start,
            "tools": tools,
            "completion": text,
            "expected": expected(start, tools, text),
        }
        for s in strings([record["tools"], record["expected"]]):
            assert not any(special in s for special in ttiom.qwen4.SPECIALS), (name, s)
        out.append(record)
    return out


def lines() -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    text = lines()
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text, encoding="utf-8")
        return 0
    if OUT.read_text(encoding="utf-8") != text:
        print(f"{OUT} is not current: run {Path(__file__).name} --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
