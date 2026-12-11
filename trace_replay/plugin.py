"""Binary Ninja registration for Tenet Trace Explorer: settings, commands and the sidebar.

**Load Trace...** reads a Tenet trace in a background task (reusing its cache when the
trace has not changed), maps it onto the open binary (inferring the load slide, or
using the one saved in the database) and opens it in the Tenet Trace sidebar.  The
navigation commands work on the loaded trace from the command palette or a key
binding, and the sidebar offers the same actions with a timeline, the registers and a
memory view.  Expected failures are shown in a message box; unexpected ones are logged
with a traceback.  No exception escapes into Binary Ninja.
"""

from __future__ import annotations

import functools
import json
import os
import traceback
from typing import Any, Callable, Optional

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import Cancelled, TraceReplayError
from .core.indexer import IndexOptions
from .core.loader import load_trace
from .core.parser import READ, READ_WRITE, WRITE
from .core.rebase import AddressMap
from .core.session import TraceSession
from .core.source import basename
from .core.textfmt import format_address, format_count, plural

__all__ = ["COMMANDS", "SETTINGS", "register"]

TITLE = "Tenet Trace Explorer"
MENU = "Tenet Trace Explorer\\"
SETTINGS_GROUP = "trace_replay"
SETTING_CACHE = "trace_replay.cacheLocation"
SETTING_ARCH = "trace_replay.architecture"
SETTING_FOLLOW = "trace_replay.followView"
SETTING_HIGHLIGHT = "trace_replay.highlightInstruction"
SETTING_REBASE = "trace_replay.autoRebase"
ARCH_AUTO = "Automatic"
ARCH_CHOICES = (ARCH_AUTO, "x86", "x86_64", "arm", "aarch64")
CACHE_CHOICES = (adapter.CACHE_NEXT_TO_TRACE, adapter.CACHE_IN_USER_FOLDER, adapter.CACHE_OFF)
TRACE_FILTER = "Tenet traces (*.log *.txt *.trace *.tenet *.gz);;All Files (*)"
KIND_CHOICES = ("Read or write", "Write", "Read")
KIND_VALUES = (READ_WRITE, WRITE, READ)
_IGNORED_SCOPES = ["SettingsProjectScope", "SettingsResourceScope"]

SETTINGS: tuple = (
    (
        SETTING_CACHE,
        {
            "title": "Trace Cache Location",
            "type": "string",
            "default": adapter.CACHE_NEXT_TO_TRACE,
            "enum": list(CACHE_CHOICES),
            "description": "Where the index of a trace is kept so that loading the same trace again is fast: next to "
            "the trace (as <trace>.trcache), in the Binary Ninja user folder, or nowhere (the trace is indexed again "
            "every time it is loaded).",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_ARCH,
        {
            "title": "Trace Architecture",
            "type": "string",
            "default": ARCH_AUTO,
            "enum": list(ARCH_CHOICES),
            "description": "The register set of the traces: detected from the register names (Automatic), or "
            "forced to x86, x86_64, arm or aarch64.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_FOLLOW,
        {
            "title": "Follow the Current Instruction",
            "type": "boolean",
            "default": True,
            "description": "Move the view to the current instruction of the trace whenever the trace position "
            "changes.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_HIGHLIGHT,
        {
            "title": "Highlight the Current Instruction",
            "type": "boolean",
            "default": True,
            "description": "Highlight the instruction at the current trace position (an automatic highlight, not "
            "saved as a user change).",
            "ignore": _IGNORED_SCOPES,
        },
    ),
    (
        SETTING_REBASE,
        {
            "title": "Infer the Load Address",
            "type": "boolean",
            "default": True,
            "description": "When a trace is loaded for the first time, work out how far the program was moved from "
            "the binary's addresses (address space layout randomisation) by matching the executed code with the "
            "binary's instructions. Turn this off to start with trace addresses equal to the binary's.",
            "ignore": _IGNORED_SCOPES,
        },
    ),
)

_REGISTERED = False
_SIDEBAR = False


# --------------------------------------------------------------------- helpers


def _ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def _setting_bool(key: str, default: bool) -> bool:
    try:
        return bool(bn.Settings().get_bool(key))
    except Exception:
        return default


def _setting_string(key: str, default: str) -> str:
    try:
        value = bn.Settings().get_string(key)
    except Exception:
        return default
    return value if isinstance(value, str) and value else default


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return "" if value is None else str(value)


def _message_box(title: str, text: str, icon: Any = None) -> None:
    if not _ui_enabled():
        return
    try:
        bn.show_message_box(
            f"{TITLE}: {title}",
            text,
            bn.MessageBoxButtonSet.OKButtonSet,
            icon if icon is not None else bn.MessageBoxIcon.ErrorIcon,
        )
    except Exception:
        adapter.log_error(f"could not show a message box:\n{traceback.format_exc()}")


class _Dismissed(Exception):
    """The user closed a prompt: the command ends silently."""


class ActionError(TraceReplayError):
    """A command cannot run (no trace loaded, nothing found); the message says why."""


def _guarded(title: str, func: Callable[..., Any], *args: Any) -> Any:
    try:
        return func(*args)
    except (_Dismissed, Cancelled):
        return None
    except (TraceReplayError, OSError, ValueError) as exc:
        adapter.log_warn(f"{title}: {exc}")
        _message_box(title, str(exc))
    except Exception as exc:
        adapter.log_error(f"{title} failed unexpectedly:\n{traceback.format_exc()}")
        _message_box(title, f"{title} failed unexpectedly: {exc}")
    return None


def _command(title: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any) -> Any:
            return _guarded(title, func, *args)

        return wrapper

    return decorate


def _guard(predicate: Callable[..., bool]) -> Callable[..., bool]:
    """``is_valid`` callbacks never raise."""

    @functools.wraps(predicate)
    def wrapper(*args: Any) -> bool:
        try:
            return bool(predicate(*args))
        except Exception:
            return False

    return wrapper


def _session(bv: Any) -> TraceSession:
    session = adapter.CONTROLLER.session(bv)
    if session is None:
        raise ActionError("no trace is loaded for this binary; use Load Trace... first")
    return session


def _report(text: str) -> None:
    adapter.log_info(text)


def _index_options() -> IndexOptions:
    choice = _setting_string(SETTING_ARCH, ARCH_AUTO)
    return IndexOptions(architecture=None if choice not in ARCH_CHOICES[1:] else choice)


# ----------------------------------------------------------------- loading


class LoadTask(bn.BackgroundTaskThread):
    """Index (or reopen) a trace in the background, then attach it to the view on the main thread."""

    def __init__(self, bv: Any, trace_path: str, cache_path: Optional[str], options: IndexOptions,
                 rebase: bool) -> None:
        super().__init__(f"{TITLE}: loading {basename(trace_path)}", True)
        self.bv = bv
        self.trace_path = trace_path
        self.cache_path = cache_path
        self.options = options
        self.rebase = rebase
        self.session: Optional[TraceSession] = None

    def _on_progress(self, done: int, total: int, steps: int) -> None:
        share = f"{done * 100 // total}%, " if total else ""
        self.progress = f"{TITLE}: indexing {basename(self.trace_path)} ({share}{format_count(steps)} steps)"

    def _is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            _guarded("Load Trace", self._load)
        finally:
            self.finish()

    def _open(self) -> tuple:
        """Open the trace through its cache; index into a temporary file when the cache cannot be written."""
        try:
            return load_trace(self.trace_path, self.cache_path, self.options, self._on_progress, self._is_cancelled)
        except OSError as exc:
            if self.cache_path is None or not os.path.isfile(self.trace_path):
                raise
            adapter.log_warn(f"the trace cache cannot be written at {self.cache_path} ({exc}); "
                             "indexing without a cache file")
            self.cache_path = None
            return load_trace(self.trace_path, None, self.options, self._on_progress, self._is_cancelled)

    def _load(self) -> None:
        db, reused = self._open()
        try:
            session = TraceSession(db, AddressMap(0, adapter.code_ranges(self.bv)), self.trace_path, self.cache_path)
            notes = [f"{plural(db.step_count, 'step')}, {db.arch.title}"]
            if reused:
                notes.append("from the cache")
            if adapter.restore_into(self.bv, session):
                notes.append(session.address_map.describe() + " (saved)")
            elif self.rebase:
                mapping, guess = adapter.guess_mapping(self.bv, session)
                if guess.confident:
                    session.set_address_map(mapping)
                    notes.append(f"{mapping.describe()} ({guess.describe()})")
                else:
                    notes.append("load address not inferred: use Set Trace Base... if the addresses differ")
            if db.stats.problems:
                notes.append(f"{format_count(db.stats.problems)} input problems skipped (see Trace Summary)")
        except BaseException:
            db.close()
            raise
        self.session = session
        message = f"loaded {basename(self.trace_path)}: " + "; ".join(notes)

        def attach() -> None:
            adapter.CONTROLLER.attach(self.bv, session)
            adapter.remember_trace(self.bv, session)
            _report(message)

        bn.execute_on_main_thread(attach)


def start_loading(bv: Any, trace_path: str) -> LoadTask:
    """Start loading ``trace_path`` for ``bv`` in the background."""
    cache_path = adapter.cache_path_for(trace_path, _setting_string(SETTING_CACHE, adapter.CACHE_NEXT_TO_TRACE))
    task = LoadTask(bv, trace_path, cache_path, _index_options(), _setting_bool(SETTING_REBASE, True))
    task.start()
    return task


# ---------------------------------------------------------------- commands


@_command("Load Trace")
def load_trace_command(bv: Any) -> None:
    path = bn.get_open_filename_input("Tenet trace to load", TRACE_FILTER)
    path = _text(path)
    if not path:
        raise _Dismissed()
    start_loading(bv, path)


@_command("Reload Last Trace")
def reload_trace_command(bv: Any) -> None:
    path = adapter.last_trace_path(bv)
    if path is None:
        raise ActionError("this database has no trace to reload")
    start_loading(bv, path)


@_command("Close Trace")
def close_trace_command(bv: Any) -> None:
    session = _session(bv)
    adapter.CONTROLLER.detach(bv)
    _report(f"closed {basename(session.trace_path) or 'the trace'}")


@_command("Trace Summary")
def summary_command(bv: Any) -> None:
    session = _session(bv)
    text = session.summary_markdown()
    if _ui_enabled():
        bn.show_markdown_report(f"{TITLE}: Summary", text, text)
    else:
        adapter.log_info(text)


@_command("Go to Step")
def go_to_step_command(bv: Any) -> None:
    session = _session(bv)
    value = bn.get_int_input(f"Step (0 to {format_count(session.step_count - 1)})", f"{TITLE}: Go to Step")
    if value is None:
        raise _Dismissed()
    session.seek(int(value))


def _stepper(title: str, move: Callable[[TraceSession], Any]) -> Callable[[Any], None]:
    @_command(title)
    def run(bv: Any) -> None:
        move(_session(bv))

    run.__name__ = title.lower().replace(" ", "_")
    return run


step_forward_command = _stepper("Step Forward", lambda session: session.step_forward())
step_backward_command = _stepper("Step Backward", lambda session: session.step_backward())
step_over_forward_command = _stepper("Step Over", lambda session: session.step_over_forward())
step_over_backward_command = _stepper("Step Over Backward", lambda session: session.step_over_backward())


@_command("Skip to Binary Code")
def skip_to_binary_command(bv: Any) -> None:
    if _session(bv).next_mapped(True) is None:
        raise ActionError("the trace does not return to code of this binary after this step")


def _execution(forward: bool) -> Callable[[Any, int], None]:
    title = "Next Execution" if forward else "Previous Execution"

    @_command(title)
    def run(bv: Any, address: int) -> None:
        session = _session(bv)
        session.set_focus(address)
        if session.go_to_execution(address, forward) is None:
            where = "after" if forward else "before"
            raise ActionError(f"the instruction at {format_address(address)} does not run {where} this step")

    return run


next_execution_command = _execution(True)
prev_execution_command = _execution(False)


def _access(forward: bool) -> Callable[[Any, int], None]:
    title = "Next Access" if forward else "Previous Access"

    @_command(title)
    def run(bv: Any, address: int) -> None:
        session = _session(bv)
        default = session.watch[0] if session.watch else session.to_trace(address)
        address_field = bn.TextLineField("Trace address (an expression or a number):", format_address(default))
        length_field = bn.IntegerField("Bytes:", session.watch[1] if session.watch else 1)
        kind_field = bn.ChoiceField("Access:", list(KIND_CHOICES), 0)
        if not bn.get_form_input([address_field, length_field, kind_field], f"{TITLE}: {title}"):
            raise _Dismissed()
        target = adapter.parse_address(bv, _text(address_field.result), address, session)
        length = max(1, min(int(length_field.result or 1), 1 << 20))
        kind = KIND_VALUES[kind_field.result if kind_field.result in (0, 1, 2) else 0]
        session.set_watch(target, length)
        if session.go_to_access(target, forward, kind, length) is None:
            where = "after" if forward else "before"
            raise ActionError(f"no {KIND_CHOICES[KIND_VALUES.index(kind)].lower()} of {format_address(target)} {where} this step")

    return run


next_access_command = _access(True)
prev_access_command = _access(False)


@_command("Set Trace Base")
def set_base_command(bv: Any) -> None:
    session = _session(bv)
    current = session.to_trace(bv.start)
    field = bn.TextLineField(
        f"Address of the binary's start ({format_address(bv.start)}) in the trace:", format_address(current)
    )
    if not bn.get_form_input([field], f"{TITLE}: Set Trace Base"):
        raise _Dismissed()
    base = adapter.parse_address(bv, _text(field.result), current)
    session.set_address_map(session.address_map.with_slide(bv.start - base))
    _report(session.address_map.describe())


@_command("Infer Trace Base")
def infer_base_command(bv: Any) -> None:
    session = _session(bv)
    mapping, guess = adapter.guess_mapping(bv, session)
    if not guess.confident:
        raise ActionError(f"no load address fits the binary well enough ({guess.describe()}); use Set Trace Base...")
    session.set_address_map(mapping)
    _report(f"{mapping.describe()} ({guess.describe()})")


@_command("Toggle Bookmark")
def toggle_bookmark_command(bv: Any) -> None:
    session = _session(bv)
    marked = session.toggle_bookmark()
    _report(f"step {format_count(session.step)} {'bookmarked' if marked else 'bookmark removed'}")


def _bookmark(forward: bool) -> Callable[[Any], None]:
    title = "Next Bookmark" if forward else "Previous Bookmark"

    @_command(title)
    def run(bv: Any) -> None:
        if _session(bv).go_to_bookmark(forward) is None:
            raise ActionError(f"no bookmark {'after' if forward else 'before'} this step")

    return run


next_bookmark_command = _bookmark(True)
prev_bookmark_command = _bookmark(False)


# --------------------------------------------------------------------- validity


@_guard
def _has_view(bv: Any) -> bool:
    return bv is not None


@_guard
def _has_trace(bv: Any, *_context: Any) -> bool:
    return adapter.CONTROLLER.session(bv) is not None


@_guard
def _has_saved_trace(bv: Any) -> bool:
    return adapter.last_trace_path(bv) is not None


# ----------------------------------------------------------------- registration

COMMANDS: tuple = (
    ("view", MENU + "Load Trace...", "Load a Tenet trace (Pin, QEMU, wtf, Frinet, PANDA...) for this binary",
     load_trace_command, _has_view),
    ("view", MENU + "Reload Last Trace", "Load the trace this database used last time again",
     reload_trace_command, _has_saved_trace),
    ("view", MENU + "Close Trace", "Close the trace of this binary", close_trace_command, _has_trace),
    ("view", MENU + "Trace Summary", "Show what the trace holds, how it maps onto the binary and any input problems",
     summary_command, _has_trace),
    ("view", MENU + "Go to Step...", "Move the trace to a step number", go_to_step_command, _has_trace),
    ("view", MENU + "Step Forward", "Move the trace one instruction forward", step_forward_command, _has_trace),
    ("view", MENU + "Step Backward", "Move the trace one instruction back", step_backward_command, _has_trace),
    ("view", MENU + "Step Over", "Move forward over a call (to where it returns)", step_over_forward_command,
     _has_trace),
    ("view", MENU + "Step Over Backward", "Move back over a return (to the call it returns from)",
     step_over_backward_command, _has_trace),
    ("view", MENU + "Skip to Binary Code", "Move forward to the next instruction that belongs to this binary "
     "(skipping library code)", skip_to_binary_command, _has_trace),
    ("address", MENU + "Next Execution Here", "Move the trace to the next time the instruction at the cursor runs",
     next_execution_command, _has_trace),
    ("address", MENU + "Previous Execution Here",
     "Move the trace to the previous time the instruction at the cursor ran", prev_execution_command, _has_trace),
    ("address", MENU + "Next Access to Address...", "Move the trace to the next read or write of an address",
     next_access_command, _has_trace),
    ("address", MENU + "Previous Access to Address...", "Move the trace to the previous read or write of an address",
     prev_access_command, _has_trace),
    ("view", MENU + "Set Trace Base...", "Say where the binary was loaded in the traced process",
     set_base_command, _has_trace),
    ("view", MENU + "Infer Trace Base", "Work out where the binary was loaded by matching the executed code",
     infer_base_command, _has_trace),
    ("view", MENU + "Toggle Bookmark", "Bookmark the current trace step (or remove its bookmark)",
     toggle_bookmark_command, _has_trace),
    ("view", MENU + "Next Bookmark", "Move the trace to the next bookmark", next_bookmark_command, _has_trace),
    ("view", MENU + "Previous Bookmark", "Move the trace to the previous bookmark", prev_bookmark_command, _has_trace),
)

_REGISTRARS = {"view": "register", "address": "register_for_address"}


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        if not settings.register_setting(key, json.dumps(properties)):
            adapter.log_warn(f"could not register the setting {key}")


def _install_sidebar() -> bool:
    """Add the Tenet Trace sidebar when Binary Ninja runs with its user interface."""
    global _SIDEBAR
    if _SIDEBAR or not _ui_enabled():
        return False
    try:
        from . import sidebar
    except Exception:
        adapter.log_warn(f"the Tenet Trace sidebar is not available:\n{traceback.format_exc()}")
        return False
    _SIDEBAR = sidebar.install(adapter.CONTROLLER, load_trace_command)
    return _SIDEBAR


def register() -> bool:
    """Register the settings, commands and sidebar once; later calls do nothing and return False."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    adapter.CONTROLLER.follow = lambda: _setting_bool(SETTING_FOLLOW, True)
    adapter.CONTROLLER.highlight = lambda: _setting_bool(SETTING_HIGHLIGHT, True)
    _register_settings()
    for kind, name, description, action, is_valid in COMMANDS:
        getattr(bn.PluginCommand, _REGISTRARS[kind])(name, description, action, is_valid)
    _install_sidebar()
    return True
