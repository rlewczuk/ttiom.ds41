# SPDX-License-Identifier: Apache-2.0
"""The oracle of ttiom_chat's Qwen output grammar: assistant turns rendered by Qwen's own encoder (the vendored
encoding_qwen4.py).

    uv run --project python python test/chat/qwen4/grammar_oracle.py --write   rewrite its cases (OUT)
    uv run --project python python test/chat/qwen4/grammar_oracle.py --check   fail unless it is current

Each line is {"name", "constraint", "output", "accept"}. `output` is the text the encoder adds for the final
assistant turn after the generation prompt (reasoning: effort high, the prompt ending in <think>; otherwise off,
ending in <think></think>), without its "<|im_end|>\n"; `constraint` is ttiom::chat::OutputConstraint as JSON
(reasoning, json, calls none|optional|required, tools [{name, parameters}] from each OpenAI function, first_tool,
single_invoke). The accepted cases come from the encoder; the refused ones (accept false) are str.replace edits of
an accepted output or another constraint on it. A string-typed property (the detector's _schema_type) takes any
text without "\n</parameter>" not ending in "\r", except a string enum, which takes only its literals; other
properties their JSON value. Declared parameters come in the order of `properties`, each at most once, the
`required` ones present.
No client text (`constraint`) holds a special text (ttiom.qwen4.SPECIALS).

Cases:
- the call form: chat_content_and_call, thinking_content_and_call, chat_empty_content_and_call; refused:
  undeclared_tool, undeclared_parameter, missing_newline_after_function_name, call_with_calls_none,
  content_with_calls_required.
- keys: refused: required_parameter_missing, parameters_out_of_order, repeated_parameter.
- adjacency: three_calls; refused: newline_between_calls, text_after_calls, space_after_calls.
- single_invoke: single_invoke; refused: second_call_with_single_invoke.
- first_tool: first_tool; refused: other_call_than_first_tool_first.
- each value type: argument_values (string, integer, number, boolean, null, array, object, integer enum, string
  enum), string_values_markup, zero_parameter_call, optional_parameter_omitted; refused: integer_value_as_text,
  mistyped_json_value, malformed_json_value, enum_value_outside, string_enum_value_outside,
  string_value_ending_in_cr.
- required calls: chat_required, thinking_required; content only: chat_content_only, thinking_content_only;
  refused: special_in_reasoning.
- JSON content: json_chat, json_thinking, json_indented, json_and_call, json_object; refused: mistyped_json_content,
  malformed_json_content, json_content_missing_required, empty_output_with_json.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import ttiom.qwen4

OUT = Path(__file__).resolve().parents[3] / "test" / "data" / "chat" / "qwen4" / "grammar_cases.jsonl"
END = "<|im_end|>\n"


def tool(name, properties=None, required=None):
    parameters = {"type": "object", "properties": properties or {}}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": name, "description": "", "parameters": parameters}}


def call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}


WEATHER = tool(
    "get_weather",
    {"city": {"type": "string"}, "days": {"type": "integer"}, "units": {"enum": ["C", "F"]}},
    required=["city"],
)
SEARCH = tool("search", {"q": {"type": "string"}})
NOOP = tool("noop")
RECORD = tool(
    "record",
    {
        "s": {"type": "string"},
        "i": {"type": "integer"},
        "f": {"type": "number"},
        "b": {"type": "boolean"},
        "n": {"type": "null"},
        "a": {"type": "array", "items": {"type": "integer"}},
        "o": {"type": "object", "properties": {"z": {"type": "integer"}, "a": {"type": "string"}}},
        "level": {"enum": [1, 2, 3]},
        "units": {"enum": ["C", "F"]},
    },
)
ANSWER = {
    "type": "object",
    "properties": {"answer": {"type": "string"}, "confidence": {"type": "number"}, "tags": {"type": "array"}},
    "required": ["answer"],
}

PARIS = call("get_weather", {"city": "Paris"})
ROME = call("get_weather", {"city": "Rome", "days": 3, "units": "C"})
QUERY = call("search", {"q": "ttiom"})
VALUES = {
    "s": "text",
    "i": 42,
    "f": 2.5,
    "b": True,
    "n": None,
    "a": [1, 2],
    "o": {"z": 1, "a": "b"},
    "level": 2,
    "units": "F",
}


def assistant(content, reasoning=None, tool_calls=None):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if tool_calls:
        m["tool_calls"] = tool_calls
    return m


# name → (thinking, tools, assistant turn, constraint fields beyond reasoning and tools)
ACCEPTED = {
    "chat_content_only": (False, [], assistant("Hello! <b>How</b> can I help?\n\nAsk away."), {}),
    "thinking_content_only": (True, [], assistant("Hi.", "The user greets; a < b,\nreply 中文 😀."), {}),
    "chat_content_and_call": (False, [WEATHER], assistant("Checking.", tool_calls=[PARIS]), {"calls": "optional"}),
    "thinking_content_and_call": (
        True,
        [WEATHER],
        assistant("Let me check.", "Need the weather.", [ROME]),
        {"calls": "optional"},
    ),
    "chat_empty_content_and_call": (False, [WEATHER], assistant("", tool_calls=[PARIS]), {"calls": "optional"}),
    "chat_required": (False, [WEATHER], assistant("", tool_calls=[PARIS]), {"calls": "required"}),
    "thinking_required": (True, [WEATHER], assistant("", "Call it.", [ROME]), {"calls": "required"}),
    "three_calls": (
        False,
        [WEATHER, SEARCH],
        assistant("Three.", tool_calls=[PARIS, QUERY, ROME]),
        {"calls": "optional"},
    ),
    "zero_parameter_call": (
        True,
        [WEATHER, NOOP],
        assistant("", "Nothing to pass.", [call("noop", {}), PARIS]),
        {"calls": "optional"},
    ),
    "optional_parameter_omitted": (
        False,
        [WEATHER],
        assistant("", tool_calls=[call("get_weather", {"city": "Rome", "units": "F"})]),
        {"calls": "required"},
    ),
    "argument_values": (
        False,
        [RECORD],
        assistant("Recording.", tool_calls=[call("record", VALUES)]),
        {"calls": "optional"},
    ),
    "string_values_markup": (
        False,
        [RECORD],
        assistant("", tool_calls=[call("record", {"s": " C\t<b>x</b> a < b\n</param>\nline two\n\n", "units": "F"})]),
        {"calls": "required"},
    ),
    "first_tool": (
        False,
        [WEATHER, SEARCH],
        assistant("", tool_calls=[QUERY, PARIS]),
        {"calls": "required", "first_tool": "search"},
    ),
    "single_invoke": (
        False,
        [WEATHER],
        assistant("One.", tool_calls=[PARIS]),
        {"calls": "optional", "single_invoke": True},
    ),
    "json_chat": (False, [], assistant('{"answer": "4", "confidence": 0.9}'), {"json": ANSWER}),
    "json_thinking": (True, [], assistant('{"answer": "4", "tags": ["math"]}', "2+2 is 4."), {"json": ANSWER}),
    "json_indented": (False, [], assistant(json.dumps({"answer": "4", "tags": ["a", 1]}, indent=2)), {"json": ANSWER}),
    "json_and_call": (
        True,
        [WEATHER],
        assistant('{"answer": "checking"}', "Answer and call.", [PARIS]),
        {"json": ANSWER, "calls": "optional"},
    ),
    "json_object": (False, [], assistant('{"a": {"b": [1, null]}, "c": "d"}'), {"json": {"type": "object"}}),
}

# name → (accepted case, constraint changes, (old, new) edits of its output)
REFUSED = {
    "undeclared_tool": ("chat_content_and_call", {}, [("<function=get_weather>", "<function=get_time>")]),
    "undeclared_parameter": ("chat_content_and_call", {}, [("<parameter=city>", "<parameter=town>")]),
    "missing_newline_after_function_name": (
        "chat_content_and_call",
        {},
        [("<function=get_weather>\n", "<function=get_weather>")],
    ),
    "call_with_calls_none": ("chat_content_and_call", {"calls": "none"}, []),
    "content_with_calls_required": ("chat_content_and_call", {"calls": "required"}, []),
    "newline_between_calls": ("three_calls", {}, [("</tool_call><tool_call>", "</tool_call>\n<tool_call>")]),
    "text_after_calls": (
        "three_calls",
        {},
        [("C\n</parameter>\n</function>\n</tool_call>", "C\n</parameter>\n</function>\n</tool_call>Done.")],
    ),
    "space_after_calls": ("thinking_content_and_call", {}, [("</tool_call>", "</tool_call> ")]),
    "second_call_with_single_invoke": ("three_calls", {"single_invoke": True}, []),
    "other_call_than_first_tool_first": ("three_calls", {"calls": "required", "first_tool": "search"}, []),
    "integer_value_as_text": (
        "thinking_content_and_call",
        {},
        [("<parameter=days>\n3\n", "<parameter=days>\nthree\n")],
    ),
    "mistyped_json_value": ("argument_values", {}, [("<parameter=b>\ntrue\n", '<parameter=b>\n"true"\n')]),
    "malformed_json_value": ("argument_values", {}, [("[1, 2]", "[1, 2")]),
    "enum_value_outside": ("argument_values", {}, [("<parameter=level>\n2\n", "<parameter=level>\n5\n")]),
    "string_enum_value_outside": (
        "argument_values",
        {},
        [("<parameter=units>\nF\n", "<parameter=units>\nK\n")],
    ),
    "required_parameter_missing": ("thinking_content_and_call", {}, [("<parameter=city>\nRome\n</parameter>\n", "")]),
    "parameters_out_of_order": (
        "thinking_required",
        {},
        [
            (
                "<parameter=days>\n3\n</parameter>\n<parameter=units>\nC\n</parameter>\n",
                "<parameter=units>\nC\n</parameter>\n<parameter=days>\n3\n</parameter>\n",
            )
        ],
    ),
    "repeated_parameter": (
        "chat_content_and_call",
        {},
        [("<parameter=city>\nParis\n</parameter>\n", "<parameter=city>\nParis\n</parameter>\n" * 2)],
    ),
    "string_value_ending_in_cr": ("chat_content_and_call", {}, [("Paris\n</parameter>", "Paris\r\n</parameter>")]),
    "special_in_reasoning": ("thinking_content_only", {}, [("reply", "<think>reply")]),
    "mistyped_json_content": ("json_chat", {}, [('"confidence": 0.9', '"confidence": "high"')]),
    "malformed_json_content": ("json_chat", {}, [("0.9}", "0.9")]),
    "json_content_missing_required": ("json_thinking", {}, [('"answer": "4", ', "")]),
    "empty_output_with_json": ("json_object", {}, [('{"a": {"b": [1, null]}, "c": "d"}', "")]),
}

SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


def render(thinking, tools, turn):
    encoder = ttiom.qwen4.encoding().Qwen4ChatEncoder(None)
    effort = "high" if thinking else "off"
    messages = [SYSTEM, {"role": "user", "content": "Go."}]
    prompt = encoder.render_string(messages, tools, add_generation_prompt=True, reasoning_effort=effort)
    full = encoder.render_string(messages + [copy.deepcopy(turn)], tools, reasoning_effort=effort)
    assert full.startswith(prompt) and full.endswith(END)
    return full[len(prompt) : -len(END)]


def constraint(thinking, tools, fields):
    c = {
        "reasoning": thinking,
        "json": None,
        "calls": "none",
        "tools": [{"name": t["function"]["name"], "parameters": t["function"].get("parameters")} for t in tools],
        "first_tool": None,
        "single_invoke": False,
    }
    c.update(fields)
    return copy.deepcopy(c)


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


def cases():
    out = []
    accepted = {}
    for name, (thinking, tools, turn, fields) in ACCEPTED.items():
        accepted[name] = (constraint(thinking, tools, fields), render(thinking, tools, turn))
        out.append({"name": name, "constraint": accepted[name][0], "output": accepted[name][1], "accept": True})
    for name, (base, changes, edits) in REFUSED.items():
        c, output = copy.deepcopy(accepted[base][0]), accepted[base][1]
        c.update(changes)
        for old, new in edits:
            assert old in output, (name, old)
            output = output.replace(old, new, 1)
        out.append({"name": name, "constraint": c, "output": output, "accept": False})
    for case in out:
        for s in strings(case["constraint"]):
            assert not any(special in s for special in ttiom.qwen4.SPECIALS), (case["name"], s)
    return out


def lines() -> str:
    assert len(ACCEPTED) >= 16 and len(REFUSED) >= 15
    return "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases())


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
