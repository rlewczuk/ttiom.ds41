# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B's shipped SGLang tool-call detector (`qwen4_detector.Qwen4Detector`, vendored next to this file).
The vendored copy runs only after the bytes below its header match PIN. It imports SGLang's detector base and result
types; when SGLang is not installed, minimal stand-ins take their place while the copy executes, and only then."""

import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path

from ttiom.qwen4.encoder import body

PATH = Path(__file__).resolve().parent / "qwen4_detector.py"
# sha256 of the checkpoint's qwen4_detector.py: the vendored copy's bytes after its leading `#` lines.
PIN = "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05"

_BASE = "sglang.srt.function_call.base_format_detector"
_CORE = "sglang.srt.function_call.core_types"


class BaseFormatDetector:
    """The state of SGLang's BaseFormatDetector that Qwen4Detector uses."""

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
    name: str | None = None
    parameters: str = ""


def _stand_ins() -> dict[str, types.ModuleType]:
    """sglang's two modules (with their parent packages), when it is not importable."""
    try:
        importlib.import_module(_BASE)
        importlib.import_module(_CORE)
        return {}
    except ModuleNotFoundError:
        pass
    modules = {name: types.ModuleType(name) for name in ("sglang", "sglang.srt", "sglang.srt.function_call")}
    modules[_BASE] = types.ModuleType(_BASE)
    modules[_BASE].BaseFormatDetector = BaseFormatDetector
    modules[_CORE] = types.ModuleType(_CORE)
    modules[_CORE].StreamingParseResult = StreamingParseResult
    modules[_CORE].ToolCallItem = ToolCallItem
    return modules


@functools.cache
def _module(path: Path):
    digest = hashlib.sha256(body(path)).hexdigest()
    if digest != PIN:
        raise ValueError(f"{path}: qwen4_detector.py's body has sha256 {digest}, expected {PIN}")
    name = "ttiom.qwen4.qwen4_detector"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    stand_ins = _stand_ins()
    saved = {key: sys.modules.get(key) for key in stand_ins}
    sys.modules.update(stand_ins)
    try:
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return module


def detector():
    """A new Qwen4Detector (it keeps a streaming state); ValueError naming qwen4_detector.py when the vendored copy
    does not match PIN."""
    return _module(PATH).Qwen4Detector()
