"""A small, inspectable stand-in for the parts of the Binary Ninja API Tenet Trace Explorer uses.

Derived from the suite's plugin-devkit template.  Names, signatures and enum values
follow the real ``binaryninja`` module (``tests/test_api_conformance.py`` checks them
against the real Python sources when an installation is present).  Everything records
what happened (registered commands, settings, log messages, prompts, reports, navigation,
highlights) so tests can assert on it, and :func:`reset` forgets all of it.

Script the answers of interactive prompts with :func:`queue_answers`; a queued exception
is raised instead of returned.  ``get_form_input`` takes one queued answer per form.
"""

from __future__ import annotations

import enum
import itertools
import json
import re
import sys
from typing import Any, Callable, Optional

FAKE = True
DEFAULT_CORE_VERSION = "6.0.10601"


# ---------------------------------------------------------------------- enums


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class PluginCommandType(enum.IntEnum):
    DefaultPluginCommand = 0
    AddressPluginCommand = 1
    RangePluginCommand = 2
    FunctionPluginCommand = 3


class UIPluginInHeadlessError(Exception):
    """Raised by ``import binaryninjaui`` when Binary Ninja runs without a UI."""


# -------------------------------------------------------------------- logging

log_messages: list = []
"""``(level, logger name, text)`` for every message logged."""


def _log(level: str, text: Any, logger: str = "") -> None:
    log_messages.append((level, str(logger), str(text)))


def log_debug(text: Any, logger: str = "") -> None:
    _log("debug", text, logger)


def log_info(text: Any, logger: str = "") -> None:
    _log("info", text, logger)


def log_warn(text: Any, logger: str = "") -> None:
    _log("warn", text, logger)


def log_error(text: Any, logger: str = "") -> None:
    _log("error", text, logger)


def log_alert(text: Any, logger: str = "") -> None:
    _log("alert", text, logger)


def logged(level: Optional[str] = None, contains: str = "") -> list:
    """Texts of the logged messages, filtered by level and substring."""
    return [text for lvl, _, text in log_messages if (level is None or lvl == level) and contains in text]


# ------------------------------------------------------- versions, paths, UI

_state: dict = {"version": DEFAULT_CORE_VERSION, "user_directory": "", "ui": True, "main_thread": True}


def core_version() -> str:
    return str(_state["version"])


def set_user_directory(path: str) -> None:
    """Test hook: what ``user_directory()`` returns."""
    _state["user_directory"] = str(path)


def user_directory() -> Optional[str]:
    return str(_state["user_directory"]) or None


def set_ui_enabled(value: bool) -> None:
    """Test hook: what ``core_ui_enabled()`` returns."""
    _state["ui"] = bool(value)


def core_ui_enabled() -> bool:
    return bool(_state["ui"])


main_thread_calls: list = []
"""Every function handed to ``execute_on_main_thread`` (``_and_wait``), in order."""


def set_main_thread(value: bool) -> None:
    """Test hook: what ``is_main_thread()`` returns outside of ``execute_on_main_thread`` calls."""
    _state["main_thread"] = bool(value)


def _run_on_main_thread(func: Callable[[], Any]) -> None:
    """Run ``func`` at once, with ``is_main_thread()`` true while it runs (as the real main thread would)."""
    main_thread_calls.append(func)
    previous = _state["main_thread"]
    _state["main_thread"] = True
    try:
        func()
    finally:
        _state["main_thread"] = previous


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    _run_on_main_thread(func)


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    _run_on_main_thread(func)


def is_main_thread() -> bool:
    return bool(_state["main_thread"])


# ------------------------------------------------------------- PluginCommand


class PluginCommand:
    """Records every registration in ``PluginCommand.registered``."""

    registered: list = []

    @classmethod
    def _record(cls, kind: str, command_type: PluginCommandType, name: str, description: str,
                action: Callable[..., Any], is_valid: Any) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("name must be a non-empty str")
        if not isinstance(description, str):
            raise TypeError("description must be a str")
        if not callable(action):
            raise TypeError("action must be callable")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable or None")
        cls.registered.append({"kind": kind, "type": command_type, "name": name, "description": description,
                               "action": action, "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable[..., Any], is_valid: Any = None) -> None:
        cls._record("view", PluginCommandType.DefaultPluginCommand, name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable[..., Any], is_valid: Any = None) -> None:
        cls._record("address", PluginCommandType.AddressPluginCommand, name, description, action, is_valid)

    @classmethod
    def names(cls) -> list:
        return [entry["name"] for entry in cls.registered]

    @classmethod
    def find(cls, name: str) -> dict:
        for entry in cls.registered:
            if entry["name"] == name:
                return entry
        raise KeyError(name)

    @classmethod
    def is_valid_for(cls, name: str, *context: Any) -> bool:
        entry = cls.find(name)
        return True if entry["is_valid"] is None else bool(entry["is_valid"](*context))

    @classmethod
    def invoke(cls, name: str, *context: Any) -> bool:
        """Run a command the way the UI does: only when ``is_valid`` accepts the context."""
        if not cls.is_valid_for(name, *context):
            return False
        cls.find(name)["action"](*context)
        return True


# ------------------------------------------------------------------ Settings


class Settings:
    """Dict-backed settings shared by every instance, like the default schema."""

    groups: dict = {}
    schema: dict = {}
    values: dict = {}
    _TYPES = ("array", "boolean", "number", "string", "object")

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    def register_group(self, group: str, title: str) -> bool:
        if not isinstance(group, str) or not group or not isinstance(title, str):
            return False
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if not isinstance(key, str) or "." not in key or key in Settings.schema:
            return False
        if key.split(".", 1)[0] not in Settings.groups:
            return False
        try:
            parsed = json.loads(properties)
        except (TypeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
        if not all(isinstance(parsed.get(field), str) for field in ("title", "type", "description")):
            return False
        if parsed["type"] not in self._TYPES:
            return False
        enum_values = parsed.get("enum")
        default = parsed.get("default")
        if enum_values is not None and (not isinstance(enum_values, list) or default not in enum_values):
            return False
        if parsed["type"] == "boolean" and "default" in parsed and type(default) is not bool:
            return False
        if parsed["type"] == "string" and "default" in parsed and not isinstance(default, str):
            return False
        Settings.schema[key] = parsed
        return True

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str, fallback: Any) -> Any:
        if key in Settings.values:
            return Settings.values[key]
        if key in Settings.schema:
            return Settings.schema[key].get("default", fallback)
        return fallback

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, False))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, ""))

    def set_bool(self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        if key not in Settings.schema or Settings.schema[key]["type"] != "boolean":
            return False
        Settings.values[key] = bool(value)
        return True

    def set_string(self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope) -> bool:
        if key not in Settings.schema or Settings.schema[key]["type"] != "string":
            return False
        Settings.values[key] = str(value)
        return True

    @classmethod
    def _clear(cls) -> None:
        cls.groups.clear()
        cls.schema.clear()
        cls.values.clear()


# ----------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress = initial_progress_text
        self.progress_history = [initial_progress_text]
        self.can_cancel = can_cancel
        self._cancelled = False
        self.finished = False

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)
        self.progress_history.append(self._progress)

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        self._cancelled = bool(value)

    def cancel(self) -> None:
        self._cancelled = True

    def finish(self) -> None:
        self.finished = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests stay deterministic."""

    started: list = []

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        self.run()

    def join(self) -> None:
        pass


# --------------------------------------------------------------- interaction

_answers: dict = {}
interaction_calls: list = []
reports: list = []
message_boxes: list = []
forms: list = []


def queue_answers(function_name: str, *values: Any) -> None:
    """Script the next return values of an interaction function."""
    _answers.setdefault(function_name, []).extend(values)


def _answer(function_name: str, default: Any = None) -> Any:
    queue = _answers.get(function_name)
    value = queue.pop(0) if queue else default
    if isinstance(value, BaseException):
        raise value
    return value


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    interaction_calls.append(("get_text_line_input", (prompt, title)))
    value = _answer("get_text_line_input")
    return value.encode("utf-8") if isinstance(value, str) else value


def get_int_input(prompt: str, title: str) -> Optional[int]:
    interaction_calls.append(("get_int_input", (prompt, title)))
    return _answer("get_int_input")


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    interaction_calls.append(("get_open_filename_input", (prompt, ext)))
    return _answer("get_open_filename_input")


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    message_boxes.append({"title": title, "text": text, "buttons": buttons, "icon": icon})
    return _answer("show_message_box", MessageBoxButtonResult.OKButton)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext})


class _InputField:
    def __init__(self, prompt: str, default: Any = None) -> None:
        self.prompt = prompt
        self.default = default
        self.result: Any = None

    def _accept(self, value: Any) -> Any:
        return value

    def _default_result(self) -> Any:
        return self.default


class TextLineField(_InputField):
    def _accept(self, value: Any) -> Any:
        if not isinstance(value, (str, bytes)):
            raise TypeError("TextLineField answers must be str")
        return value


class IntegerField(_InputField):
    def _accept(self, value: Any) -> Any:
        if type(value) is not int:
            raise TypeError("IntegerField answers must be int")
        return value


class ChoiceField(_InputField):
    def __init__(self, prompt: str, choices: list, default: Optional[int] = None) -> None:
        _InputField.__init__(self, prompt, default)
        self.choices = list(choices)

    def _accept(self, value: Any) -> Any:
        if type(value) is not int or not 0 <= value < len(self.choices):
            raise ValueError("ChoiceField answers must be a valid index")
        return value


def get_form_input(fields: list, title: str) -> bool:
    """Answer with ``True`` (defaults), ``False``/``None`` (cancel), a list (one value per field, ``...`` keeps
    the default) or a dict mapping prompts to values."""
    inputs = [field for field in fields if isinstance(field, _InputField)]
    interaction_calls.append(("get_form_input", (title, [getattr(field, "prompt", field) for field in fields])))
    answer = _answer("get_form_input", False)
    forms.append({"title": title, "fields": list(fields)})
    if answer is False or answer is None:
        return False
    if answer is True:
        values = [...] * len(inputs)
    elif isinstance(answer, dict):
        values = [answer.get(field.prompt, ...) for field in inputs]
    else:
        values = list(answer)
        if len(values) != len(inputs):
            raise ValueError("one answer per input field")
    for field, value in zip(inputs, values):
        field.result = field._default_result() if value is ... else field._accept(value)
    return True


# -------------------------------------------------------------- binary views


class FakeArchitecture:
    def __init__(self, name: str, address_size: int) -> None:
        self.name = name
        self.address_size = address_size

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"

    def get_associated_arch_by_address(self, addr: int) -> tuple:
        if self.name == "armv7" and addr & 1:
            return ARCHITECTURES["thumb2"], addr & ~1
        return self, addr


ARCHITECTURES = {name: FakeArchitecture(name, size) for name, size in
                 (("x86", 4), ("x86_64", 8), ("armv7", 4), ("thumb2", 4), ("aarch64", 8), ("mips32", 4))}


class FakeSegment:
    def __init__(self, start: int, length: int, flags: int = SegmentFlag.SegmentReadable) -> None:
        self.start = start
        self.length = length
        self.end = start + length
        self.flags = int(flags)

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)


_sessions = itertools.count(1)


class FakeFileMetadata:
    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self.session_id = next(_sessions)


class FakeFunction:
    def __init__(self, view: "FakeBinaryView", start: int, size: int, name: str = "") -> None:
        self.view = view
        self.start = start
        self.size = size
        self.name = name or f"sub_{start:x}"
        self.arch = view.arch
        self.auto_highlights: dict = {}
        self.highlight_calls: list = []

    def set_auto_instr_highlight(self, addr: int, color: Any, arch: Any = None) -> None:
        self.highlight_calls.append((addr, color))
        if color == HighlightStandardColor.NoHighlightColor:
            self.auto_highlights.pop(addr, None)
        else:
            self.auto_highlights[addr] = color

    def get_instr_highlight(self, addr: int, arch: Any = None) -> Any:
        return self.auto_highlights.get(addr, HighlightStandardColor.NoHighlightColor)


class FakeSymbol:
    """What ``get_symbols_by_name`` returns: a name and an address."""

    def __init__(self, name: str, address: int) -> None:
        self.name = name
        self.address = address

    def __repr__(self) -> str:
        return f"<Symbol: {self.name!r} @ {self.address:#x}>"


class FakeBinaryView:
    """A view with segments, functions, instruction lengths, symbols and metadata (no bytes)."""

    def __init__(self, start: int = 0x400000, length: int = 0x10000, arch: Optional[str] = "x86_64",
                 segments: Optional[list] = None, filename: str = "sample.bin",
                 instruction_lengths: Optional[dict] = None, symbols: Optional[dict] = None) -> None:
        self.start = start
        self.end = start + length
        self.arch = ARCHITECTURES[arch] if arch is not None else None
        self._segments = list(segments) if segments is not None else [
            FakeSegment(start, length, SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable)]
        self.file = FakeFileMetadata(filename)
        self.view = "Graph:ELF"
        self.view_type = "ELF"
        self.functions: list = []
        self.metadata: dict = {}
        self.navigations: list = []
        self.instruction_lengths = dict(instruction_lengths or {})
        self.symbols_by_name = dict(symbols or {})
        self.navigable = True

    @property
    def segments(self) -> list:
        return list(self._segments)

    def add_function(self, start: int, size: int = 0x40, name: str = "", arch: Optional[str] = None) -> FakeFunction:
        function = FakeFunction(self, start, size, name)
        if arch is not None:
            function.arch = ARCHITECTURES[arch]
        self.functions.append(function)
        return function

    def get_functions_containing(self, addr: int, plat: Any = None) -> list:
        return [function for function in self.functions if function.start <= addr < function.start + function.size]

    def get_instruction_length(self, addr: int, arch: Any = None) -> int:
        """``instruction_lengths`` maps an address to a length, or to {architecture name: length}."""
        length = self.instruction_lengths.get(addr, 0)
        if isinstance(length, dict):
            length = length.get((arch or self.arch).name, 0)
        return int(length)

    def navigate(self, view_name: str, offset: int) -> bool:
        if not self.navigable:
            return False
        self.navigations.append((view_name, offset))
        return True

    def get_symbols_by_name(self, name: str, namespace: Any = None, ordered_filter: Any = None) -> list:
        """The symbols called exactly ``name`` (from the ``symbols`` the view was made with)."""
        if name not in self.symbols_by_name:
            return []
        return [FakeSymbol(name, self.symbols_by_name[name])]

    def parse_expression(self, expression: str, here: int = 0) -> int:
        text = expression.strip()
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_.]*)\s*(?:([+-])\s*(?:0x)?([0-9a-fA-F]+))?", text)
        if match is None or match.group(1) not in self.symbols_by_name:
            raise ValueError(f"Invalid expression: {expression}")
        value = self.symbols_by_name[match.group(1)]
        if match.group(2):
            offset = int(match.group(3), 16)
            value = value + offset if match.group(2) == "+" else value - offset
        return value

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Optional[bool] = None) -> None:
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        json.dumps(md)
        self.metadata[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata:
            raise KeyError(key)
        return self.metadata[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata.pop(key, None)


BinaryView = FakeBinaryView
Symbol = FakeSymbol
Function = FakeFunction
Segment = FakeSegment
FileMetadata = FakeFileMetadata


def reset() -> None:
    """Forget every registration, setting, answer, report and log message."""
    PluginCommand.registered.clear()
    Settings._clear()
    BackgroundTaskThread.started.clear()
    _answers.clear()
    interaction_calls.clear()
    reports.clear()
    message_boxes.clear()
    log_messages.clear()
    main_thread_calls.clear()
    forms.clear()
    _state.update(version=DEFAULT_CORE_VERSION, user_directory="", ui=True, main_thread=True)
    # binaryninjaui decides at import time whether it may load (see UIPluginInHeadlessError),
    # so forget the fake module: the next import sees the current UI state.
    sys.modules.pop("binaryninjaui", None)
