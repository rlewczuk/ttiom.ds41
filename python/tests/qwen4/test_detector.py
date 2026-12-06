# SPDX-License-Identifier: Apache-2.0
"""ttiom.qwen4.detector(): the vendored SGLang detector of Qwen's tool calls, checked against its pin, loaded on
stand-ins for SGLang's base types when SGLang is absent."""

import dataclasses
import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path

import pytest

import ttiom.qwen4

module = importlib.import_module("ttiom.qwen4.detector")  # ttiom.qwen4.detector is the function

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "code": {"type": "string"}},
            },
        },
    },
    {"type": "function", "function": {"name": "flags", "parameters": {"properties": {"on": {"type": "boolean"}}}}},
]
TWO_CALLS = (
    "Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n<parameter=code>\n42\n</parameter>\n</function>\n</tool_call>"
    "<tool_call>\n<function=flags>\n<parameter=on>\ntrue\n</parameter>\n</function>\n</tool_call>"
)
EXPECTED = [
    ("get_weather", {"city": "Paris", "days": 3, "code": "42"}),
    ("flags", {"on": True}),
]


@pytest.fixture(autouse=True)
def fresh_module():
    module._module.cache_clear()
    yield
    module._module.cache_clear()


def calls(result):
    return [(c.name, json.loads(c.parameters)) for c in result.calls]


def test_the_vendored_body_has_the_pin():
    assert hashlib.sha256(module.body(module.PATH)).hexdigest() == module.PIN
    assert module.PIN == "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05"


def test_a_changed_byte_in_the_vendored_copy_fails_naming_it(tmp_path, monkeypatch):
    copy = tmp_path / "qwen4_detector.py"
    data = bytearray(module.PATH.read_bytes())
    data[-2] ^= 1
    copy.write_bytes(bytes(data))
    monkeypatch.setattr(module, "PATH", copy)
    with pytest.raises(ValueError, match=r"qwen4_detector\.py"):
        ttiom.qwen4.detector()


@pytest.mark.needs("TTIOM_QWEN4_CHECKPOINT_DIR")
def test_the_checkpoint_copy_equals_the_vendored_body():
    shipped = (Path(os.environ["TTIOM_QWEN4_CHECKPOINT_DIR"]) / "qwen4_detector.py").read_bytes()
    assert hashlib.sha256(shipped).hexdigest() == module.PIN
    assert shipped == module.body(module.PATH)


def test_a_new_detector_per_call():
    first, second = ttiom.qwen4.detector(), ttiom.qwen4.detector()
    assert first is not second
    assert type(first) is type(second)


def test_parses_two_calls_with_schema_typed_parameters():
    result = ttiom.qwen4.detector().detect_and_parse(TWO_CALLS, TOOLS)
    assert result.normal_text == "Checking."
    assert calls(result) == EXPECTED
    assert [c.tool_index for c in result.calls] == [0, 1]


def test_streaming_and_finish_give_the_same_calls():
    detector = ttiom.qwen4.detector()
    text, streamed = "", []
    for start in range(0, len(TWO_CALLS), 7):
        result = detector.parse_streaming_increment(TWO_CALLS[start : start + 7], TOOLS)
        text += result.normal_text
        streamed += calls(result)
    result = detector.finish(TOOLS)
    text += result.normal_text
    streamed += calls(result)
    assert text == "Checking."
    assert streamed == EXPECTED


def test_leaves_no_sglang_module_behind():
    ttiom.qwen4.detector()
    assert not [name for name in sys.modules if name == "sglang" or name.startswith("sglang.")]


def test_uses_sglang_modules_when_importable(monkeypatch):
    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    @dataclasses.dataclass
    class StreamingParseResult:
        normal_text: str = ""
        calls: list = dataclasses.field(default_factory=list)

    @dataclasses.dataclass
    class ToolCallItem:
        tool_index: int
        name: str
        parameters: str

    base = types.ModuleType("sglang.srt.function_call.base_format_detector")
    base.BaseFormatDetector = BaseFormatDetector
    core = types.ModuleType("sglang.srt.function_call.core_types")
    core.StreamingParseResult, core.ToolCallItem = StreamingParseResult, ToolCallItem
    for name in ("sglang", "sglang.srt", "sglang.srt.function_call"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, core.__name__, core)
    detector = ttiom.qwen4.detector()
    assert isinstance(detector, BaseFormatDetector)
    result = detector.detect_and_parse(TWO_CALLS, TOOLS)
    assert isinstance(result, StreamingParseResult)
    assert all(isinstance(c, ToolCallItem) for c in result.calls)
