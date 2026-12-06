# SPDX-License-Identifier: Apache-2.0
"""The oracle of ttiom_chat's Qwen render: Qwen's own encoder (the vendored encoding_qwen4.py) over the cases below.

    uv run --project python python test/chat/qwen4/encoding_oracle.py --write   rewrite its cases (OUT)
    uv run --project python python test/chat/qwen4/encoding_oracle.py --check   fail unless it is current

--write needs TTIOM_QWEN4_CHECKPOINT_DIR (for `ids`); --check without it compares the lines with `ids` removed.

A rendered line is {"name", "case", "parts", "segments", "ids"}; a refused one {"name", "case", "error"}.
`case` is Chat-level: {"mode": "chat"|"thinking", "effort"?: Effort wire name, "drop_thinking"?, "tools"?,
"tool_choice"?: "none"|"required"|{"name"}, "response_format"?, "messages": OpenAI messages, arguments as JSON
text}. It renders as encode(messages, tools, add_generation_prompt=True, reasoning_effort=E, preserve_thinking=True)
with E: chat mode → off; thinking: none, minimal → off; low → low; medium → high; high (and none named) → xhigh;
xhigh, max, ultra → xhigh. drop_thinking, tool_choice none and response_format change nothing; tool_choice required
or named (chat mode) appends the forced-call trailer: the special "<tool_call>\n", then "<function=NAME>\n" as data
when named, segments tagged `forced`.
`parts` are ttiom.qwen4.segment_parts of the segments. `segments` are every encoder segment in order: {"tag",
"special" (allow_special), "begin", "end" (its range of parts; an emptied segment has begin = end), "message" (the
index in case.messages of the message it renders; -1 for inserted turns, `gen` and `forced`)}. `ids` are
encoder().to_tokens of the segments, and equal the parts tokenized item by item. `error` is the encoder's ValueError.
No client text holds a special text (ttiom.qwen4.SPECIALS).

Cases, by the list they cover:
- each Effort without tools: effort_none, effort_minimal, effort_low, effort_medium, effort_high, effort_xhigh,
  effort_max, effort_ultra; none named: effort_default; chat mode: chat_mode.
- with tools, chat mode and the encoder's low, high, xhigh: tools_chat, tools_low, tools_high, tools_xhigh.
- system and developer: system_message, developer_message.
- multi-turn, reasoning preserved: multi_turn_preserved; empty and missing reasoning (and content):
  empty_and_missing_reasoning; drop_thinking false: drop_thinking_false.
- every argument type: argument_types; list-of-objects arguments: arguments_list_of_objects; empty arguments:
  empty_arguments.
- parallel calls: parallel_calls; tool results out of call order: tool_results_reordered; with an unknown id:
  tool_result_unknown_id.
- outer whitespace in content and reasoning: outer_whitespace; whitespace-only first content part:
  whitespace_first_part.
- non-ASCII: non_ascii; list content: list_content.
- forced trailers: forced_required, forced_named; tool_choice none: tool_choice_none; response_format:
  response_format_json_schema, response_format_json_object.
- refused: latest_reminder_role, arguments_not_json, arguments_json_scalar, arguments_list_with_non_object,
  arguments_double_encoded.
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import ttiom.qwen4

OUT = Path(__file__).resolve().parents[3] / "test" / "data" / "chat" / "qwen4" / "encoding_cases.jsonl"
CHECKPOINT = "TTIOM_QWEN4_CHECKPOINT_DIR"

# The Effort wire names as the encoder's reasoning_effort (in thinking mode).
ENCODER_EFFORT = {
    "none": "off",
    "minimal": "off",
    "low": "low",
    "medium": "high",
    "high": "xhigh",
    "xhigh": "xhigh",
    "max": "xhigh",
    "ultra": "xhigh",
}
DEFAULT_EFFORT = "high"  # Chat's default


def tool(name, description="", properties=None, required=None):
    parameters = {"type": "object", "properties": properties or {}}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


def call(name, arguments, id=None):
    c = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if id is not None:
        c["id"] = id
    return c


def user(content):
    return {"role": "user", "content": content}


def assistant(content, reasoning=None, tool_calls=None):
    m = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if tool_calls:
        m["tool_calls"] = tool_calls
    return m


def tool_result(content, call_id=None):
    m = {"role": "tool", "content": content}
    if call_id is not None:
        m["tool_call_id"] = call_id
    return m


WEATHER = tool("get_weather", "Get the weather", {"city": {"type": "string"}}, ["city"])
TIME = tool("get_time", "Get the time", {"zone": {"type": "string"}})
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}
HI = [user("Hi")]
TYPES = tool(
    "record",
    "Record typed values",
    {
        "s": {"type": "string"},
        "i": {"type": "integer"},
        "f": {"type": "number"},
        "big": {"type": "number"},
        "neg_zero": {"type": "number"},
        "b": {"type": "boolean"},
        "n": {"type": "null"},
        "a": {"type": "array"},
        "o": {"type": "object"},
        "e": {"enum": ["C", "F"]},
    },
)
TYPED_ARGUMENTS = (
    '{"s": "text", "i": 42, "f": 2.5, "big": 1e16, "neg_zero": -0.0, "b": true, "n": null,'
    ' "a": [1, "x", {"k": 0.1}], "o": {"z": 1, "a": "b"}, "e": "C"}'
)
PARIS = call("get_weather", '{"city": "Paris"}', id="c1")
WEATHER_TURN = [user("Weather in Paris?"), assistant("", tool_calls=[PARIS]), tool_result("Paris: 12C", "c1")]


def thinking(messages, **fields):
    return {"mode": "thinking", **fields, "messages": messages}


def chat(messages, **fields):
    return {"mode": "chat", **fields, "messages": messages}


CASES = {
    **{f"effort_{e}": thinking(HI, effort=e) for e in ENCODER_EFFORT},
    "effort_default": thinking(HI),
    "chat_mode": chat([SYSTEM, user("Hello"), assistant("Hi!"), user("How are you?")]),
    "tools_chat": chat(WEATHER_TURN, tools=[WEATHER]),
    "tools_low": thinking(WEATHER_TURN, effort="low", tools=[WEATHER, TIME]),
    "tools_high": thinking(WEATHER_TURN, effort="medium", tools=[WEATHER]),
    "tools_xhigh": thinking([SYSTEM, *WEATHER_TURN], effort="high", tools=[WEATHER, TIME]),
    "system_message": thinking([SYSTEM, user("Hi")]),
    "developer_message": thinking([{"role": "developer", "content": "Answer tersely."}, user("Hi")], tools=[TIME]),
    "multi_turn_preserved": thinking(
        [user("Q1"), assistant("A1", "R1"), user("Q2"), assistant("A2", "R2"), user("Q3")], effort="low"
    ),
    "empty_and_missing_reasoning": thinking(
        [
            user("Q1"),
            assistant("A1", ""),
            user("Q2"),
            assistant("A2"),
            user("Q3"),
            {"role": "assistant"},
            user("Q4"),
            assistant(None, tool_calls=[PARIS]),
            tool_result("", "c1"),
        ],
        tools=[WEATHER],
    ),
    "drop_thinking_false": thinking(
        [user("Q1"), assistant("A1", "R1"), user("Q2"), assistant("A2", "R2"), user("Q3")], drop_thinking=False
    ),
    "argument_types": chat(
        [user("Record it."), assistant("Recording.", tool_calls=[call("record", TYPED_ARGUMENTS, id="t1")])],
        tools=[TYPES],
    ),
    "arguments_list_of_objects": chat(
        [user("Record it."), assistant("", tool_calls=[call("record", '[{"s": "a", "i": 1}, {"b": false}]')])],
        tools=[TYPES],
    ),
    "empty_arguments": thinking(
        [
            user("Tick twice."),
            assistant("", "Tick.", [call("get_time", ""), call("get_time", "{}"), call("get_time", "  ")]),
        ],
        tools=[TIME],
    ),
    "parallel_calls": thinking(
        [
            user("Weather and time in Oslo?"),
            assistant(
                "",
                "Two calls.",
                [call("get_weather", '{"city": "Oslo"}', id="a"), call("get_time", '{"zone": "Europe/Oslo"}', id="b")],
            ),
            tool_result("Oslo: 2C", "a"),
            tool_result("14:05", "b"),
        ],
        tools=[WEATHER, TIME],
    ),
    "tool_results_reordered": thinking(
        [
            user("Weather in three cities?"),
            assistant(
                "",
                "Call three.",
                [
                    call("get_weather", '{"city": "Paris"}', id="c1"),
                    call("get_weather", '{"city": "Rome"}', id="c2"),
                    call("get_weather", '{"city": "Oslo"}', id="c3"),
                ],
            ),
            tool_result("Oslo: 2C", "c3"),
            tool_result("Paris: 12C", "c1"),
            tool_result("Rome: 18C", "c2"),
            user("Thanks."),
        ],
        tools=[WEATHER],
    ),
    "tool_result_unknown_id": thinking(
        [
            user("Weather in two cities?"),
            assistant(
                "",
                "Call two.",
                [call("get_weather", '{"city": "Paris"}', id="c1"), call("get_weather", '{"city": "Rome"}', id="c2")],
            ),
            tool_result("Rome: 18C", "c2"),
            tool_result("Paris: 12C", "zz"),
        ],
        tools=[WEATHER],
    ),
    "outer_whitespace": thinking(
        [user("  Hi  "), assistant("\n  Hello there.  \n\n", "  \nGreet back.\n  "), user("Again\n")]
    ),
    "whitespace_first_part": thinking(
        [
            user("Hi"),
            assistant([{"type": "text", "text": " \n "}, {"type": "text", "text": "  Second part. "}], "R"),
            user("Ok"),
        ]
    ),
    "non_ascii": thinking(
        [
            {"role": "system", "content": "系统提示。"},
            user("你好 👋, ça va? Ünïcödé"),
            assistant("北京今天晴 ☀️", "用户问天气 🤔", [call("天气", '{"城市": "北京 🏙", "备注": "晴到多云"}')]),
        ],
        tools=[tool("天气", '查询天气 🌦 tab\there, quote " and backslash \\', {"城市": {"type": "string"}})],
    ),
    "list_content": thinking(
        [
            {"role": "system", "content": [{"type": "text", "text": "Sys one."}, {"type": "text", "text": "Sys two."}]},
            user([{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]),
            assistant("", tool_calls=[PARIS]),
            tool_result([{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}], "c1"),
        ],
        tools=[WEATHER],
    ),
    "forced_required": chat([user("Weather in Paris?")], tools=[WEATHER, TIME], tool_choice="required"),
    "forced_named": chat([user("Weather in Paris?")], tools=[WEATHER, TIME], tool_choice={"name": "get_weather"}),
    "tool_choice_none": chat(WEATHER_TURN, tools=[WEATHER], tool_choice="none"),
    "response_format_json_schema": thinking(
        [SYSTEM, user("2+2?")],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
            },
        },
    ),
    "response_format_json_object": chat([user("2+2 as JSON?")], response_format={"type": "json_object"}),
}

REFUSED = {
    "latest_reminder_role": thinking([{"role": "latest_reminder", "content": "2026-11-20, Warsaw"}, user("Day?")]),
    "arguments_not_json": chat(
        [user("Go."), assistant("", tool_calls=[call("get_weather", "not json at all")])], tools=[WEATHER]
    ),
    "arguments_json_scalar": chat(
        [user("Go."), assistant("", tool_calls=[call("get_weather", "42")])], tools=[WEATHER]
    ),
    "arguments_list_with_non_object": chat(
        [user("Go."), assistant("", tool_calls=[call("get_weather", '[{"city": "Rome"}, 2]')])], tools=[WEATHER]
    ),
    "arguments_double_encoded": chat(
        [user("Go."), assistant("", tool_calls=[call("get_weather", json.dumps(json.dumps({"city": "Paris"})))])],
        tools=[WEATHER],
    ),
}

MESSAGE = "_ttiom_message"  # the private key that labels each input message with its index


def labelling_encoder(encoding):
    """A Qwen4ChatEncoder that records the `message` of every segment each _render_* call adds."""

    class Labelling(encoding.Qwen4ChatEncoder):
        def __init__(self):
            super().__init__(None)
            self.labels = []

        def _labelled(self, render, segs, m, *args, **kwargs):
            n = len(segs)
            render(segs, m, *args, **kwargs)
            self.labels += [m.get(MESSAGE, -1)] * (len(segs) - n)

        def _render_system(self, segs, m, tools_norm):
            self._labelled(super()._render_system, segs, m, tools_norm)

        def _render_user(self, segs, m):
            self._labelled(super()._render_user, segs, m)

        def _render_tool(self, segs, m):
            self._labelled(super()._render_tool, segs, m)

        def _render_assistant(self, segs, m, **kwargs):
            self._labelled(super()._render_assistant, segs, m, **kwargs)

    return Labelling()


def encoder_effort(case: dict) -> str:
    if case["mode"] == "chat":
        return "off"
    return ENCODER_EFFORT[case.get("effort", DEFAULT_EFFORT)]


def encode(case: dict):
    """The encoder's segments of `case` and each one's `message`."""
    encoding = ttiom.qwen4.encoding()
    encoder = labelling_encoder(encoding)
    messages = copy.deepcopy(case["messages"])
    for i, m in enumerate(messages):
        m[MESSAGE] = i
    segments = encoder.encode(
        messages,
        case.get("tools"),
        add_generation_prompt=True,
        reasoning_effort=encoder_effort(case),
        preserve_thinking=True,
    )
    choice = case.get("tool_choice")
    if case["mode"] == "chat" and (choice == "required" or isinstance(choice, dict)):
        segments.append(encoding.EncodeSegment(f"{encoding.TOOL_CALL_O}\n", True, tag="forced"))
        if isinstance(choice, dict):
            segments.append(encoding.EncodeSegment(f"<function={choice['name']}>\n", False, tag="forced"))
    labels = encoder.labels + [-1] * (len(segments) - len(encoder.labels))
    return segments, labels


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


def assert_plain(name, value):
    for s in strings(value):
        assert not any(special in s for special in ttiom.qwen4.SPECIALS), (name, s)


def tokenized_parts(parts, tok) -> list[int]:
    ids = []
    for part in parts:
        if isinstance(part, dict):
            ids.append(tok.special_tokens[part["special"]])
        else:
            ids += tok.tokenize_segment(part, allow_special=False)
    return ids


def records(with_ids: bool) -> list[dict]:
    assert len(CASES) >= 30 and len(REFUSED) >= 4
    out = []
    for name, case in CASES.items():
        assert_plain(name, case)
        segments, labels = encode(case)
        parts, described = [], []
        for segment, message in zip(segments, labels, strict=True):
            begin = len(parts)
            parts += ttiom.qwen4.segment_parts([segment])
            described.append(
                {
                    "tag": segment.tag,
                    "special": segment.allow_special,
                    "begin": begin,
                    "end": len(parts),
                    "message": message,
                }
            )
        record = {"name": name, "case": case, "parts": parts, "segments": described}
        if with_ids:
            encoder = ttiom.qwen4.encoder()
            record["ids"] = encoder.to_tokens(segments)
            assert record["ids"] == tokenized_parts(parts, encoder.tok), name
        out.append(record)
    for name, case in REFUSED.items():
        assert_plain(name, case)
        try:
            encode(case)
        except ValueError as e:
            out.append({"name": name, "case": case, "error": str(e)})
        else:
            raise AssertionError(f"{name}: the encoder rendered it")
    return out


def line(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    with_ids = bool(os.environ.get(CHECKPOINT))
    if args.write:
        if not with_ids:
            print(f"--write needs {CHECKPOINT} (the ids)", file=sys.stderr)
            return 2
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("".join(line(r) for r in records(True)), encoding="utf-8")
        return 0
    expected = records(with_ids)
    text = OUT.read_text(encoding="utf-8")
    if with_ids:
        current = text == "".join(line(r) for r in expected)
    else:
        committed = [json.loads(t) for t in text.splitlines()]
        for record in committed:
            record.pop("ids", None)
        current = committed == expected
    if not current:
        print(f"{OUT} is not current: run {Path(__file__).name} --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
