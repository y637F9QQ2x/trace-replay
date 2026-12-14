"""Binary Ninja glue for Tenet Trace Explorer: the open view, navigation, highlights and state.

Everything here is a thin translation between Binary Ninja objects and the core:

* facts about the view (architecture name, code ranges, instruction lengths),
* moving the view to an address and highlighting the current instruction,
* where the trace cache goes, and the per-database state (trace path, slide, bookmarks)
  kept in the database metadata,
* :class:`TraceController`, which keeps one :class:`~.core.session.TraceSession` per
  open file and moves the view along when the session's step changes.
"""

from __future__ import annotations

import hashlib
import json
import os
import traceback
import weakref
from collections import OrderedDict
from typing import Any, Callable, Optional

import binaryninja as bn

from .core.bookmarks import Bookmarks
from .core.loader import CACHE_SUFFIX
from .core.rebase import AddressMap
from .core.session import CHANGE_BOOKMARKS, CHANGE_MAPPING, CHANGE_STEP, TraceSession
from .core.textfmt import parse_number

__all__ = (
    "CACHE_IN_USER_FOLDER",
    "CACHE_NEXT_TO_TRACE",
    "CACHE_OFF",
    "CONTROLLER",
    "LOGGER_NAME",
    "METADATA_KEY",
    "Highlighter",
    "TraceController",
    "cache_path_for",
    "code_ranges",
    "instruction_verifier",
    "load_state",
    "log_error",
    "log_info",
    "log_warn",
    "navigate",
    "parse_address",
    "save_state",
    "view_architecture",
    "view_key",
)

LOGGER_NAME = "Tenet Trace Explorer"
METADATA_KEY = "trace_replay.state"
STATE_FORMAT = 1
MAX_REMEMBERED_TRACES = 32
CACHE_NEXT_TO_TRACE = "Next to the trace"
CACHE_IN_USER_FOLDER = "Binary Ninja user folder"
CACHE_OFF = "Do not keep a cache"
CACHE_FOLDER = "trace_replay_cache"
MAX_ADDRESS = (1 << 64) - 1
MAX_CLOSED_KEYS = 256
"""Closed files remembered by :class:`TraceController`, so a trace that finishes loading late is not attached."""


# ------------------------------------------------------------------- logging


def log_info(text: str) -> None:
    bn.log_info(text, LOGGER_NAME)


def log_warn(text: str) -> None:
    bn.log_warn(text, LOGGER_NAME)


def log_error(text: str) -> None:
    bn.log_error(text, LOGGER_NAME)


# ------------------------------------------------------------------- the view


def view_key(bv: Any) -> Any:
    """A key that stays the same for one open file (Binary Ninja hands out new view wrappers)."""
    try:
        session_id = bv.file.session_id
        if isinstance(session_id, int):
            return session_id
    except Exception:
        pass
    return id(bv)


def view_architecture(bv: Any) -> Optional[str]:
    """The name of the view's architecture (``x86_64``, ``thumb2``), or None."""
    try:
        return str(bv.arch.name) if bv.arch is not None else None
    except Exception:
        return None


def code_ranges(bv: Any) -> list:
    """``(start, end)`` of the executable segments; the whole view when none is marked executable."""
    ranges = []
    try:
        for segment in bv.segments:
            if segment.executable and segment.end > segment.start:
                ranges.append((int(segment.start), int(segment.end)))
    except Exception:
        ranges = []
    if not ranges:
        try:
            if bv.end > bv.start:
                ranges.append((int(bv.start), int(bv.end)))
        except Exception:
            pass
    return ranges


def _decoding_architectures(bv: Any, address: int) -> list:
    """The architectures to decode ``address`` with.

    Those of the functions containing it (Thumb functions of an ARMv7 view are Thumb-2);
    elsewhere the view's default architecture (None) and the one it associates with the
    address as Thumb code (ARMv7: Thumb-2; any other architecture: itself, not repeated).
    """
    found: list = []
    try:
        for function in bv.get_functions_containing(address):
            if function.arch is not None and function.arch not in found:
                found.append(function.arch)
    except Exception:
        found = []
    if found:
        return found
    found = [None]
    try:
        default = bv.arch
        associated, _ = default.get_associated_arch_by_address(address | 1)
        if associated is not None and associated != default:
            found.append(associated)
    except Exception:
        pass
    return found


def instruction_verifier(bv: Any) -> Callable[[int, int], bool]:
    """``verify(address, length)``: whether the view decodes an instruction of ``length`` bytes there.

    The instruction is decoded in the architecture of the code at the address (see
    :func:`_decoding_architectures`), not always in the view's default one: an ARM ELF
    view's default is ARMv7, which would decode Thumb code as A32.
    """

    def verify(address: int, length: int) -> bool:
        for arch in _decoding_architectures(bv, address):
            try:
                if int(bv.get_instruction_length(address, arch)) == length:
                    return True
            except Exception:
                continue
        return False

    return verify


def navigate(bv: Any, address: int) -> bool:
    """Show ``address`` in the view; False when the view cannot navigate (headless)."""
    try:
        return bool(bv.navigate(bv.view, address))
    except Exception:
        return False


def parse_address(bv: Any, text: str, here: int = 0, session: Optional[TraceSession] = None) -> int:
    """A trace address typed by the user.

    A plain number (``0x7ffe0010``, ``7ffe0010``) is taken as a trace address.  Anything
    else is a Binary Ninja expression (``main+0x10``, ``data_404000``) giving an address
    of the binary, which ``session`` (when given) maps to the trace.  Raises
    :class:`ValueError` when the text is neither.
    """
    cleaned = str(text).strip()
    if not cleaned:
        raise ValueError("no address given")
    try:
        number = parse_number(cleaned)
    except ValueError:
        number = None
    if number is not None:
        if number > MAX_ADDRESS:
            raise ValueError(f"{cleaned!r} is outside the 64-bit address space")
        return number
    try:
        value = bv.parse_expression(cleaned, here)
    except Exception as exc:
        raise ValueError(f"{cleaned!r} is not an address: {exc}") from None
    if not isinstance(value, int) or not 0 <= value <= MAX_ADDRESS:
        raise ValueError(f"{cleaned!r} is not an address")
    return session.to_trace(value) if session is not None else value


class Highlighter:
    """Highlights one instruction per view (the current step's) and clears the previous one."""

    def __init__(self, color: Any = None) -> None:
        self.color = color
        self._current: dict = {}

    def _paint(self, bv: Any, address: int, color: Any) -> None:
        try:
            functions = bv.get_functions_containing(address)
        except Exception:
            functions = []
        for function in functions or []:
            try:
                function.set_auto_instr_highlight(address, color)
            except Exception:
                pass

    def show(self, bv: Any, address: Optional[int]) -> None:
        """Highlight ``address`` (None: only clear the previous highlight)."""
        key = view_key(bv)
        previous = self._current.pop(key, None)
        if previous is not None and previous != address:
            self._paint(bv, previous, bn.HighlightStandardColor.NoHighlightColor)
        if address is not None:
            color = self.color if self.color is not None else bn.HighlightStandardColor.OrangeHighlightColor
            self._paint(bv, address, color)
            self._current[key] = address

    def clear(self, bv: Any) -> None:
        self.show(bv, None)


# ------------------------------------------------------------- cache and state


def cache_path_for(trace_path: str, mode: str) -> Optional[str]:
    """Where the cache of ``trace_path`` goes for the cache-location setting ``mode`` (None: no file)."""
    if mode == CACHE_OFF:
        return None
    if mode == CACHE_IN_USER_FOLDER:
        try:
            base = bn.user_directory()
        except Exception:
            base = None
        if base:
            digest = hashlib.sha256(os.path.abspath(trace_path).encode("utf-8", "surrogatepass")).hexdigest()[:24]
            return os.path.join(base, CACHE_FOLDER, digest + CACHE_SUFFIX)
    return trace_path + CACHE_SUFFIX


def _empty_state() -> dict:
    return {"format": STATE_FORMAT, "traces": {}, "last": None}


def _read_state(bv: Any) -> tuple:
    """``(state, newer)``: the saved state as :func:`load_state` returns it, and whether a newer
    release of the extension saved it (in a format this one does not read)."""
    try:
        raw = bv.query_metadata(METADATA_KEY)
    except Exception:
        return _empty_state(), False
    try:
        state = json.loads(raw) if isinstance(raw, str) else None
    except (ValueError, RecursionError, MemoryError):
        # corrupt or crafted metadata (deeply nested JSON exhausts the recursion limit)
        state = None
    if not isinstance(state, dict):
        return _empty_state(), False
    version = state.get("format")
    if version != STATE_FORMAT or not isinstance(state.get("traces"), dict):
        return _empty_state(), type(version) is int and version > STATE_FORMAT
    traces = {key: value for key, value in state["traces"].items() if isinstance(key, str) and isinstance(value, dict)}
    last = state.get("last") if isinstance(state.get("last"), str) else None
    return {"format": STATE_FORMAT, "traces": traces, "last": last}, False


def load_state(bv: Any) -> dict:
    """The database's saved trace state (an empty state when there is none or it is unreadable)."""
    return _read_state(bv)[0]


def save_state(bv: Any, state: dict) -> bool:
    try:
        bv.store_metadata(METADATA_KEY, json.dumps(state))
    except Exception as exc:
        log_warn(f"could not save the trace state in the database: {exc}")
        return False
    return True


def remember_trace(bv: Any, session: TraceSession) -> None:
    """Save the session's trace path, slide and bookmarks in the database metadata.

    State saved by a newer release (a format this one does not read) is left unchanged;
    unreadable state is replaced.
    """
    state, newer = _read_state(bv)
    if newer:
        log_warn("the trace state in this database was saved by a newer Tenet Trace Explorer; it is left unchanged")
        return
    key = session.db.source_fingerprint
    traces = state["traces"]
    used = [entry.get("used") for entry in traces.values()]
    traces[key] = {
        "path": session.trace_path,
        "slide": session.address_map.slide,
        "bookmarks": session.bookmarks.to_json(),
        "used": max([value for value in used if type(value) is int] + [0]) + 1,
    }
    if len(traces) > MAX_REMEMBERED_TRACES:
        # One stable sort: the least recently used go first, the earliest saved of equals
        # before the others; the new entry has the highest "used" and always stays.
        def last_used(name: str) -> int:
            value = traces[name].get("used")
            return value if type(value) is int else 0

        keep = set(sorted(traces, key=last_used)[len(traces) - MAX_REMEMBERED_TRACES:])
        state["traces"] = {name: entry for name, entry in traces.items() if name in keep}
    state["last"] = key
    save_state(bv, state)


def remembered(bv: Any, fingerprint: str) -> Optional[dict]:
    """What :func:`remember_trace` saved for the trace with ``fingerprint``, or None."""
    entry = load_state(bv)["traces"].get(fingerprint)
    return entry if isinstance(entry, dict) else None


def last_trace_path(bv: Any) -> Optional[str]:
    state = load_state(bv)
    entry = state["traces"].get(state["last"]) if state["last"] else None
    path = entry.get("path") if isinstance(entry, dict) else None
    return path if isinstance(path, str) and path else None


def restore_into(bv: Any, session: TraceSession) -> bool:
    """Apply the saved slide and bookmarks of this trace to ``session``; False when none were saved."""
    entry = remembered(bv, session.db.source_fingerprint)
    if entry is None:
        return False
    slide = entry.get("slide")
    if type(slide) is int and 0 <= slide < 1 << 64:
        session.set_address_map(session.address_map.with_slide(slide))
    session.set_bookmarks(Bookmarks.from_json(entry.get("bookmarks"), session.step_count))
    return True


# ---------------------------------------------------------------- the controller


def _reference(listener: Callable[[Any], None]) -> Callable[[], Any]:
    """A weak reference to a bound method; a plain (strong) one to any other callable."""
    if getattr(listener, "__self__", None) is not None and hasattr(listener, "__func__"):
        return weakref.WeakMethod(listener)  # type: ignore[arg-type]
    return lambda: listener


class TraceController:
    """One :class:`TraceSession` per open file, and the view following it.

    ``follow()`` and ``highlight()`` say (when called) whether the view should move to
    the current instruction and highlight it; the plugin passes its settings.
    """

    def __init__(self, follow: Optional[Callable[[], bool]] = None,
                 highlight: Optional[Callable[[], bool]] = None) -> None:
        self._sessions: dict = {}
        self._views: dict = {}
        self._handlers: dict = {}
        self._closed: OrderedDict = OrderedDict()
        """:func:`view_key` of the files Binary Ninja closed (the latest :data:`MAX_CLOSED_KEYS`)."""
        self._listeners: list = []
        self.follow = follow or (lambda: True)
        self.highlight = highlight or (lambda: True)
        self.highlighter = Highlighter()

    def add_listener(self, listener: Callable[[Any], None]) -> None:
        """``listener(bv)`` is called after a trace is attached to or detached from ``bv``.

        A bound method is held weakly, so a sidebar that was closed does not linger.
        """
        if not any(reference() == listener for reference in self._listeners):
            self._listeners.append(_reference(listener))

    def remove_listener(self, listener: Callable[[Any], None]) -> None:
        self._listeners = [reference for reference in self._listeners if reference() not in (None, listener)]

    def _tell(self, bv: Any) -> None:
        for reference in list(self._listeners):
            listener = reference()
            if listener is None:
                self._listeners.remove(reference)
                continue
            try:
                listener(bv)
            except Exception:
                log_error(f"a trace view failed to update:\n{traceback.format_exc()}")

    def session(self, bv: Any) -> Optional[TraceSession]:
        if bv is None:
            return None
        return self._sessions.get(view_key(bv))

    def attach(self, bv: Any, session: TraceSession) -> None:
        """Make ``session`` the trace of ``bv`` (closing the one it replaces)."""
        self.detach(bv, quiet=True)
        key = view_key(bv)
        self._sessions[key] = session
        self._views[key] = bv

        def handler(change: str) -> None:
            self._changed(key, change)

        self._handlers[key] = handler
        session.subscribe(handler)
        self.sync(bv)
        self._tell(bv)

    def detach(self, bv: Any, quiet: bool = False) -> bool:
        key = view_key(bv)
        session = self._sessions.pop(key, None)
        view = self._views.pop(key, bv)
        handler = self._handlers.pop(key, None)
        if session is None:
            return False
        if handler is not None:
            session.unsubscribe(handler)
        self.highlighter.clear(view)
        try:
            session.close()
        except Exception:
            log_error(f"closing the trace failed:\n{traceback.format_exc()}")
        if not quiet:
            self._tell(bv)
        return True

    def close_all(self) -> None:
        for key in list(self._sessions):
            self.detach(self._views[key])

    def detach_key(self, key: Any) -> bool:
        """Close the trace of the file with this :func:`view_key` (used when the file is closed)."""
        bv = self._views.get(key)
        return self.detach(bv) if bv is not None else False

    def mark_closed(self, key: Any) -> None:
        """Remember that the file with this :func:`view_key` was closed (a trace loading for it is dropped)."""
        self._closed[key] = None
        self._closed.move_to_end(key)
        while len(self._closed) > MAX_CLOSED_KEYS:
            self._closed.popitem(last=False)

    def is_closed(self, bv: Any) -> bool:
        """Whether Binary Ninja closed the file of ``bv`` (see :meth:`mark_closed`)."""
        return bv is not None and view_key(bv) in self._closed

    def _changed(self, key: Any, change: str) -> None:
        bv = self._views.get(key)
        session = self._sessions.get(key)
        if bv is None or session is None:
            return
        try:
            if change in (CHANGE_STEP, CHANGE_MAPPING):
                self.sync(bv)
            if change in (CHANGE_BOOKMARKS, CHANGE_MAPPING):
                remember_trace(bv, session)
        except Exception:
            # The session drops a listener that raises: a damaged cache segment or a view
            # that went away is logged instead, and the view keeps following the trace.
            log_error(f"following the trace failed:\n{traceback.format_exc()}")

    def sync(self, bv: Any) -> Optional[int]:
        """Move the view to the current instruction and highlight it (as the settings say)."""
        session = self.session(bv)
        if session is None:
            return None
        address = session.view_pc()
        if self.highlight():
            self.highlighter.show(bv, address)
        else:
            self.highlighter.clear(bv)
        if address is not None and self.follow():
            navigate(bv, address)
        return address


CONTROLLER = TraceController()
"""The controller the plugin's commands and sidebar share."""


def guess_mapping(bv: Any, session: TraceSession, cancelled: Optional[Callable[[], bool]] = None) -> tuple:
    """``(AddressMap, SlideGuess)``: the view's code ranges with the inferred slide (the session is not changed).

    ``cancelled()`` is polled once per candidate slide (:class:`~.core.errors.Cancelled`).
    """
    ranges = tuple(code_ranges(bv))
    guess = session.guess_slide(instruction_verifier(bv), ranges, cancelled=cancelled)
    return AddressMap(guess.slide, ranges), guess
