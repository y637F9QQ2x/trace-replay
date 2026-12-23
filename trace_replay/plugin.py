"""Binary Ninja registration for Tenet Trace Explorer: settings, commands and the sidebar.

**Load Trace...** reads a Tenet trace in a background task (reusing its cache when the
trace has not changed), maps it onto the open binary (inferring the load slide, or
using the one saved in the database) and opens it in the Tenet Trace sidebar.  The
navigation commands work on the loaded trace from the command palette or a key
binding, and the sidebar offers the same actions with a timeline, the registers and a
memory view.  Searches that may decode many segments (next/previous execution or
access, step over, inferring the base) run in cancellable background tasks, and the
trace moves to their result on the main thread.  Expected failures are shown in a
message box; unexpected ones are logged with a traceback.  No exception escapes into
Binary Ninja.
"""

from __future__ import annotations

import functools
import json
import os
import re
import traceback
from typing import Any, Callable, Optional

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import Cancelled, TraceReplayError
from .core.indexer import IndexOptions
from .core.parser import READ, READ_WRITE, WRITE
from .core.rebase import AddressMap
from .core.session import MAX_SKIP_SEGMENTS, TraceSession
from .core.source import basename
from .core.textfmt import format_address, format_count, plural
from .core.tracedb import MAX_MEMORY_WINDOW
from .files import load_trace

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


def _on_main_thread(func: Callable[..., Any], *args: Any) -> Any:
    """``func(*args)`` on Binary Ninja's main thread, waiting for its result.

    Commands run on a worker thread, but moving the trace (or changing its mapping, focus,
    watched memory or bookmarks) redraws the sidebar, whose widgets may only be touched
    from the main thread.  Prompts stay in the command's thread; headless, without a user
    interface, the call runs where it is.
    """
    if not _ui_enabled():
        return func(*args)
    return adapter.run_on_main_thread(func, *args)


_DRIVE_PATH = re.compile(r"[A-Za-z]:[\\/]")


def is_local_path(path: Any, windows: bool = os.name == "nt") -> bool:
    """Whether ``path`` is a local absolute path: ``C:\\...`` on Windows, ``/...`` elsewhere.

    A path saved in a database may come from someone else.  Network paths (``\\\\host\\share``,
    ``//host/share``), Win32 device paths (``\\\\?\\``, ``\\\\.\\``) and NT object paths
    (``\\??\\UNC\\host\\share``, ``\\??\\PIPE\\name``), in any letter case and with either kind
    of slash, make Windows contact another host with the user's credentials, so only a
    drive path (or, elsewhere, a path from the root) is accepted, never a relative one.
    """
    if not isinstance(path, str) or not path or "\0" in path:
        return False
    flipped = path.replace("/", "\\")
    if flipped.startswith("\\\\") or flipped[:4] == "\\??\\":
        return False
    if windows:
        return _DRIVE_PATH.match(path) is not None
    return path.startswith("/")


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
            _, slide_restored = adapter.restore_saved(self.bv, session)  # bookmarks are restored either way
            if slide_restored:
                notes.append(session.address_map.describe() + " (saved)")
            elif self.rebase:
                mapping, guess = adapter.guess_mapping(self.bv, session, self._is_cancelled)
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
            # Runs on the main thread, possibly after the file was closed: the trace is then
            # dropped (closing its cache file) instead of keeping the closed view alive.
            try:
                if adapter.CONTROLLER.is_closed(self.bv):
                    session.close()
                    return
                adapter.CONTROLLER.attach(self.bv, session)
                adapter.remember_trace(self.bv, session)
                _report(message)
            except Exception:
                adapter.log_error(f"attaching the trace failed:\n{traceback.format_exc()}")
                if adapter.CONTROLLER.session(self.bv) is not session:
                    try:
                        session.close()
                    except Exception:
                        adapter.log_error(f"closing the trace failed:\n{traceback.format_exc()}")

        bn.execute_on_main_thread(attach)


def start_loading(bv: Any, trace_path: str) -> LoadTask:
    """Start loading ``trace_path`` for ``bv`` in the background."""
    cache_path = adapter.cache_path_for(trace_path, _setting_string(SETTING_CACHE, adapter.CACHE_NEXT_TO_TRACE))
    task = LoadTask(bv, trace_path, cache_path, _index_options(), _setting_bool(SETTING_REBASE, True))
    task.start()
    return task


# ---------------------------------------------------------------- searches


class SearchTask(bn.BackgroundTaskThread):
    """A navigation search (next/previous execution or access, step over) in a cancellable background task.

    ``find(cancelled)`` runs in the worker and returns a step or None.  The trace moves to
    the result on the main thread, and only while the trace is still the view's, still
    at the step the search started from and still under the same mapping (otherwise the
    result is stale and dropped).  A
    miss is reported with ``miss``: through ``report(text)`` on the main thread when
    given (the sidebar's status line), else in a message box.  A cancelled search ends
    silently.
    """

    def __init__(self, bv: Any, session: TraceSession, title: str, find: Callable[[Callable[[], bool]], Optional[int]],
                 miss: str = "", report: Optional[Callable[[str], Any]] = None) -> None:
        super().__init__(f"{TITLE}: {title} (searching the trace)", True)
        self.bv = bv
        self.session = session
        self.title = title
        self.find = find
        self.miss = miss
        self.report = report
        self.start_step = session.step
        self.start_map = session.address_map
        self.found: Optional[int] = None
        self.missed = False

    def _is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self.found = _guarded(self.title, self._search)
        finally:
            try:
                bn.execute_on_main_thread(self._apply)
            finally:
                self.finish()

    def _search(self) -> Optional[int]:
        found = self.find(self._is_cancelled)
        if found is None and self.miss:
            if self.report is None:
                raise ActionError(self.miss)
            self.missed = True
        return found

    def _apply(self) -> None:
        """On the main thread: allow the next search, then move to the result unless it is stale."""
        self.session.search_running = False
        if self.found is None and not self.missed:
            return
        if adapter.CONTROLLER.session(self.bv) is not self.session or self.session.step != self.start_step:
            adapter.log_info(f"{self.title}: the trace moved while the search ran; its result was dropped")
            return
        if self.session.address_map is not self.start_map:
            adapter.log_info(f"{self.title}: the trace base changed while the search ran; its result was dropped")
            return
        if self.found is not None:
            _guarded(self.title, self.session.seek, self.found)
        elif self.report is not None:
            _guarded(self.title, self.report, self.miss)


def _start_search(bv: Any, title: str, find: Callable[[Callable[[], bool]], Optional[int]], miss: str = "",
                  report: Optional[Callable[[str], Any]] = None) -> SearchTask:
    """Start a :class:`SearchTask` for the trace of ``bv`` (one at a time per trace)."""
    session = _session(bv)
    if session.search_running:
        raise ActionError("a search of this trace is still running; wait for it or cancel it in the status bar")
    task = SearchTask(bv, session, title, find, miss, report)
    session.search_running = True
    try:
        task.start()
    except BaseException:
        session.search_running = False
        raise
    return task


def search_for_sidebar(bv: Any, title: str, find: Callable[[Callable[[], bool]], Optional[int]], miss: str = "",
                       report: Optional[Callable[[str], Any]] = None) -> Optional[SearchTask]:
    """The sidebar's Run, Access and Over buttons: the commands' background search, with misses sent to ``report``."""
    session = adapter.CONTROLLER.session(bv)
    if session is not None and session.search_running:
        if report is not None:
            report("A search of this trace is still running: wait for it, or cancel it in the status bar.")
        return None
    return _start_search(bv, title, find, miss, report)


class InferBaseTask(bn.BackgroundTaskThread):
    """Infer the trace base in a cancellable background task; the mapping changes on the main thread."""

    def __init__(self, bv: Any, session: TraceSession) -> None:
        super().__init__(f"{TITLE}: inferring the trace base", True)
        self.bv = bv
        self.session = session

    def _is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            _guarded("Infer Trace Base", self._infer)
        finally:
            self.finish()

    def _infer(self) -> None:
        mapping, guess = adapter.guess_mapping(self.bv, self.session, self._is_cancelled)
        if not guess.confident:
            raise ActionError(f"no load address fits the binary well enough ({guess.describe()}); use Set Trace Base...")

        def apply() -> None:
            if adapter.CONTROLLER.session(self.bv) is not self.session:
                return  # the trace was closed or replaced meanwhile
            self.session.set_address_map(mapping)
            _report(f"{mapping.describe()} ({guess.describe()})")

        bn.execute_on_main_thread(functools.partial(_guarded, "Infer Trace Base", apply))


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
    # The path comes from the database, which may come from someone else: only a local
    # absolute path is opened from it (see is_local_path), and only once the user has seen it.
    if not is_local_path(path):
        raise ActionError("the saved trace path is not a local absolute path (it is a network or device path, or a "
                          "relative one); open the trace with Load Trace... instead")
    if _ui_enabled():
        answer = bn.show_message_box(
            f"{TITLE}: Reload Last Trace",
            f"Load the trace this database used last time?\n\n{path}",
            bn.MessageBoxButtonSet.YesNoButtonSet,
            bn.MessageBoxIcon.QuestionIcon,
        )
        if answer != bn.MessageBoxButtonResult.YesButton:
            raise _Dismissed()
    start_loading(bv, path)


@_command("Close Trace")
def close_trace_command(bv: Any) -> None:
    session = _session(bv)
    _on_main_thread(adapter.CONTROLLER.detach, bv)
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
    _on_main_thread(session.seek, int(value))


def _stepper(title: str, move: Callable[[TraceSession], Any]) -> Callable[[Any], None]:
    @_command(title)
    def run(bv: Any) -> None:
        _on_main_thread(move, _session(bv))

    run.__name__ = title.lower().replace(" ", "_")
    return run


def _step_over(forward: bool) -> Callable[[Any], None]:
    title = "Step Over" if forward else "Step Over Backward"

    @_command(title)
    def run(bv: Any) -> None:
        session = _session(bv)
        _start_search(bv, title, lambda cancelled: session.find_step_over(forward, cancelled))

    run.__name__ = title.lower().replace(" ", "_")
    return run


step_forward_command = _stepper("Step Forward", lambda session: session.step_forward())
step_backward_command = _stepper("Step Backward", lambda session: session.step_backward())
step_over_forward_command = _step_over(True)
step_over_backward_command = _step_over(False)


def _skip_to_binary(forward: bool) -> Callable[[Any], None]:
    title = "Skip to Binary Code" if forward else "Skip Back to Binary Code"
    where = "next" if forward else "previous"
    after = "after" if forward else "before"

    @_command(title)
    def run(bv: Any) -> None:
        session = _session(bv)

        def find(cancelled: Callable[[], bool]) -> Optional[int]:
            found, exhausted = session.search_mapped(forward, cancelled=cancelled)
            if found is None and exhausted:
                raise ActionError(f"no code of this binary in the {where} {MAX_SKIP_SEGMENTS:,} segments of the "
                                  "trace; the search stopped there")
            return found

        # the search runs in a cancellable background task; the move goes to the main thread
        _start_search(bv, title, find, f"the trace does not return to code of this binary {after} this step")

    run.__name__ = title.lower().replace(" ", "_")
    return run


skip_to_binary_command = _skip_to_binary(True)
skip_back_to_binary_command = _skip_to_binary(False)


def _execution(forward: bool) -> Callable[[Any, int], None]:
    title = "Next Execution" if forward else "Previous Execution"

    @_command(title)
    def run(bv: Any, address: int) -> None:
        session = _session(bv)
        _on_main_thread(session.set_focus, address)
        where = "after" if forward else "before"
        _start_search(bv, title, lambda cancelled: session.find_execution(address, forward, cancelled),
                      f"the instruction at {format_address(address)} does not run {where} this step")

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
        length_field = bn.IntegerField(f"Bytes (1 to {MAX_MEMORY_WINDOW}):", session.watch[1] if session.watch else 1)
        kind_field = bn.ChoiceField("Access:", list(KIND_CHOICES), 0)
        if not bn.get_form_input([address_field, length_field, kind_field], f"{TITLE}: {title}"):
            raise _Dismissed()
        target = adapter.parse_address(bv, _text(address_field.result), address, session)
        # the watched range (timeline markers, the sidebar's Access buttons) holds at most this many bytes
        length = max(1, min(int(length_field.result or 1), MAX_MEMORY_WINDOW))
        kind = KIND_VALUES[kind_field.result if kind_field.result in (0, 1, 2) else 0]
        _on_main_thread(session.set_watch, target, length)
        where = "after" if forward else "before"
        _start_search(bv, title, lambda cancelled: session.find_access(target, forward, kind, length, cancelled),
                      f"no {KIND_CHOICES[KIND_VALUES.index(kind)].lower()} of {format_address(target)} {where} this step")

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
    _on_main_thread(session.set_address_map, session.address_map.with_slide(bv.start - base))
    _report(session.address_map.describe())


@_command("Infer Trace Base")
def infer_base_command(bv: Any) -> None:
    InferBaseTask(bv, _session(bv)).start()


@_command("Toggle Bookmark")
def toggle_bookmark_command(bv: Any) -> None:
    session = _session(bv)
    marked = _on_main_thread(session.toggle_bookmark)
    _report(f"step {format_count(session.step)} {'bookmarked' if marked else 'bookmark removed'}")


def _bookmark(forward: bool) -> Callable[[Any], None]:
    title = "Next Bookmark" if forward else "Previous Bookmark"

    @_command(title)
    def run(bv: Any) -> None:
        if _on_main_thread(_session(bv).go_to_bookmark, forward) is None:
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
    return adapter.has_saved_trace(bv)  # parsed once per file: Binary Ninja asks on every menu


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
    ("view", MENU + "Skip Back to Binary Code", "Move back to the previous instruction that belongs to this binary "
     "(skipping library code)", skip_back_to_binary_command, _has_trace),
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
    _SIDEBAR = sidebar.install(adapter.CONTROLLER, load_trace_command, search_for_sidebar)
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
