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
import threading
import traceback
import weakref
from collections import OrderedDict
from typing import Any, Callable, Optional

import binaryninja as bn

from .core.bookmarks import FORMAT as BOOKMARKS_FORMAT
from .core.bookmarks import MAX_BOOKMARKS, MAX_NOTE, Bookmarks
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
MAX_PATH_CHARS = 32767
"""The longest trace path that can be opened (the Windows limit; Linux and macOS allow fewer)."""
_KEY_CHARS = 61
"""The longest key of a trace: its fingerprint (the file size, a colon and 40 hex digits)."""
_NUMBER_CHARS = 20
"""The most digits of a step, an address offset or a ``used`` counter (all are below 2**64)."""
_ESCAPED_CHARS = 12
"""The most JSON text ``json.dumps`` writes for one character (two ``\\uXXXX`` escapes outside the BMP)."""
_BOOKMARK_CHARS = len('[, ""], ') + _NUMBER_CHARS + _ESCAPED_CHARS * MAX_NOTE
"""The most JSON text of one saved bookmark, with its separator."""
_ENTRY_CHARS = (len('"": {"path": "", "slide": , "bookmarks": {"format": 1, "bookmarks": []}, "used": }, ')
                + _ESCAPED_CHARS * (_KEY_CHARS + MAX_PATH_CHARS) + 2 * _NUMBER_CHARS)
"""The most JSON text of one trace's entry (with its key and separator) apart from its bookmarks."""
MAX_STATE_CHARS = (len('{"format": 1, "traces": {}, "last": ""}') + _ESCAPED_CHARS * _KEY_CHARS
                   + MAX_REMEMBERED_TRACES * (_ENTRY_CHARS + MAX_BOOKMARKS * _BOOKMARK_CHARS))
"""The longest saved state (JSON text) any release of this extension writes: as many traces as
are remembered, each with the longest path and as many bookmarks as a trace can have, every
note as long as allowed and made of the characters JSON escapes the most (about 1.9 GB).
A longer value was not written by this extension: it is not parsed (state from a shared
database is untrusted) and saving leaves it unchanged, as it does state of a newer format."""
MAX_USED = 1 << 62
"""``used`` counters at or past this (or not plain ints) count as 0 when entries are ranked."""
MAX_MEMO_FILES = 256
"""Files whose answer to "is there a trace to reload" is remembered."""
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


# --------------------------------------------------------------- the main thread


def is_main_thread() -> bool:
    """Whether this is Binary Ninja's main (user interface) thread; True when that cannot be told."""
    try:
        return bool(bn.is_main_thread())
    except Exception:
        return True


def post_to_main_thread(action: Callable[[], Any]) -> None:
    """Run ``action()`` on the main thread later; a failure there is logged, never raised into Binary Ninja."""

    def run() -> None:
        try:
            action()
        except Exception:
            log_error(f"a trace view failed to update:\n{traceback.format_exc()}")

    bn.execute_on_main_thread(run)


def run_on_main_thread(func: Callable[..., Any], *args: Any) -> Any:
    """``func(*args)`` on the main thread, waiting for its result (here when this is the main thread).

    Plugin commands run on a worker thread, while moving the trace redraws the sidebar,
    whose Qt widgets may only be touched from the main thread.  An exception is raised here.
    """
    if is_main_thread():
        return func(*args)
    outcome: list = []

    def run() -> None:
        try:
            outcome.append((True, func(*args)))
        except BaseException as exc:  # handed back to the waiting thread
            outcome.append((False, exc))

    bn.execute_on_main_thread_and_wait(run)
    if not outcome:
        raise RuntimeError("the main thread did not run the action")
    succeeded, value = outcome[0]
    if not succeeded:
        raise value
    return value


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


def _symbol_address(bv: Any, name: str) -> Optional[int]:
    """The address of the binary's symbol called exactly ``name`` (None when there is none)."""
    try:
        symbols = bv.get_symbols_by_name(name)
    except Exception:
        return None
    for symbol in symbols or ():
        try:
            address = symbol.address
        except Exception:
            continue
        if isinstance(address, int) and 0 <= address <= MAX_ADDRESS:
            return address
    return None


def parse_address(bv: Any, text: str, here: int = 0, session: Optional[TraceSession] = None) -> int:
    """A trace address typed by the user.

    A number with a ``0x`` or ``#`` prefix is taken as a trace address.  Otherwise a
    symbol of the binary with exactly that name comes first, as in Binary Ninja's own
    address fields (``add``, ``_add`` and ``face`` are also hex numbers); then a plain
    number (``7ffe0010``, ``401000h``) is a trace address, and anything else is a Binary
    Ninja expression (``main+0x10``, ``data_404000``).  A symbol or an expression gives an
    address of the binary, which ``session`` (when given) maps to the trace.  Raises
    :class:`ValueError` when the text is none of these.
    """
    cleaned = str(text).strip()
    if not cleaned:
        raise ValueError("no address given")
    explicit = cleaned[:2].lower() == "0x" or cleaned.startswith("#")
    if not explicit:
        symbol = _symbol_address(bv, cleaned)
        if symbol is not None:
            return session.to_trace(symbol) if session is not None else symbol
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
    """``(state, kept)``: the saved state as :func:`load_state` returns it, and why saving must
    leave it unchanged (None when it may be replaced): a newer release of the extension saved it
    (in a format this one does not read), or it is longer than any release writes."""
    try:
        raw = bv.query_metadata(METADATA_KEY)
    except Exception:
        return _empty_state(), None
    if not isinstance(raw, str):
        return _empty_state(), None
    if len(raw) > MAX_STATE_CHARS:
        return _empty_state(), "is longer than Tenet Trace Explorer writes"  # not parsed
    try:
        state = json.loads(raw)
    except (ValueError, RecursionError, MemoryError):
        # corrupt or crafted metadata (deeply nested JSON exhausts the recursion limit)
        state = None
    if not isinstance(state, dict):
        return _empty_state(), None
    version = state.get("format")
    if version != STATE_FORMAT or not isinstance(state.get("traces"), dict):
        newer = type(version) is int and version > STATE_FORMAT
        return _empty_state(), "was saved by a newer Tenet Trace Explorer" if newer else None
    traces = {key: value for key, value in state["traces"].items() if isinstance(key, str) and isinstance(value, dict)}
    last = state.get("last") if isinstance(state.get("last"), str) else None
    return {"format": STATE_FORMAT, "traces": traces, "last": last}, None


def load_state(bv: Any) -> dict:
    """The database's saved trace state (an empty state when there is none or it is unreadable)."""
    return _read_state(bv)[0]


def _encode_state(state: dict) -> Optional[str]:
    """``state`` as JSON text; None (logged) when it cannot be written."""
    try:
        return json.dumps(state)
    except Exception as exc:
        log_warn(f"could not save the trace state in the database: {exc}")
        return None


def _store_state(bv: Any, text: str) -> bool:
    try:
        bv.store_metadata(METADATA_KEY, text)
    except Exception as exc:
        log_warn(f"could not save the trace state in the database: {exc}")
        return False
    finally:
        _SAVED_TRACE.forget(_memo_key(bv))
    return True


def save_state(bv: Any, state: dict) -> bool:
    text = _encode_state(state)
    return text is not None and _store_state(bv, text)


def _used(entry: Any) -> int:
    """An entry's ``used`` counter for ranking: a plain int in ``0 .. MAX_USED - 1``, anything else 0.

    A crafted counter (a 4,300-digit number, a float) would otherwise make every later save
    fail, or keep its entry forever.
    """
    value = entry.get("used") if isinstance(entry, dict) else None
    return value if type(value) is int and 0 <= value < MAX_USED else 0


def _json_length(value: Any) -> int:
    return len(json.dumps(value))


def _fit_state(state: dict, key: str, ranks: dict) -> None:
    """Bring the saved text under :data:`MAX_STATE_CHARS`, which only state this extension did not
    write can exceed: the least recently used other traces lose their bookmarks first, then their
    entries; as a last resort the current trace loses as few notes, then bookmarks, as it must."""
    traces = state["traces"]
    # Each entry counts as '"name": {...}, ' and the last has no ', ' (the current trace's
    # entry always stays): exactly what json.dumps writes.
    sizes = {name: _json_length(name) + _json_length(entry) + 4 for name, entry in traces.items()}
    total = _json_length({**state, "traces": {}, "last": key}) + sum(sizes.values()) - 2
    if total <= MAX_STATE_CHARS:
        return
    others = sorted((name for name in traces if name != key), key=ranks.__getitem__)
    for name in others:
        if total <= MAX_STATE_CHARS:
            return
        if "bookmarks" in traces[name]:
            traces[name] = {field: value for field, value in traces[name].items() if field != "bookmarks"}
            resized = _json_length(name) + _json_length(traces[name]) + 4
            total += resized - sizes[name]
            sizes[name] = resized
    for name in others:
        if total <= MAX_STATE_CHARS:
            return
        total -= sizes.pop(name)
        del traces[name]
    if total > MAX_STATE_CHARS:
        _trim_bookmarks(traces[key], total - MAX_STATE_CHARS)


def _trim_bookmarks(entry: dict, excess: int) -> None:
    """Cut at least ``excess`` characters from the saved text of ``entry``'s bookmarks (as
    :func:`remember_trace` writes them): the notes of the last bookmarks go first, then the last
    bookmarks themselves, only as many as needed."""
    marks = entry.get("bookmarks")
    items = marks.get("bookmarks") if isinstance(marks, dict) else None
    if not isinstance(items, list) or marks.get("format") != BOOKMARKS_FORMAT:
        return  # bookmarks of a newer format are kept as they are
    notes = 0
    index = len(items)
    while excess > 0 and index > 0:
        index -= 1
        step, note = items[index]
        if note:
            excess -= _json_length(note) - 2  # the note becomes ""
            items[index] = [step, ""]
            notes += 1
    dropped = 0
    while excess > 0 and items:
        excess -= _json_length(items.pop()) + (2 if items else 0)  # with its ', ' when others remain
        dropped += 1
    if dropped:
        log_warn(f"this trace's bookmarks do not all fit in the database: the last {dropped:,} and the notes "
                 f"of the others were not saved")
    elif notes:
        log_warn(f"this trace's bookmarks do not all fit in the database: the notes of the last {notes:,} "
                 f"were not saved")


def _bookmarks_to_save(entry: Any, session: TraceSession) -> Any:
    """The bookmarks :func:`remember_trace` saves for ``session``'s trace, whose saved entry is
    ``entry``: the session's bookmarks, followed by the well formed saved ones it could not
    restore (past the end of the trace or the bookmark limit), so a save never drops them.
    Saved bookmarks of a newer format are left unchanged."""
    saved = entry.get("bookmarks") if isinstance(entry, dict) else None
    previous = Bookmarks.from_json(saved, session.step_count)
    if previous.newer_format:
        log_warn("this trace's bookmarks were saved by a newer Tenet Trace Explorer; they are left unchanged "
                 "and the bookmarks of this session were not saved")
        return saved
    marks = session.bookmarks.to_json()
    seen = set()
    for step, note in previous.unread:
        if step not in session.bookmarks and step not in seen:
            seen.add(step)
            marks["bookmarks"].append([step, note])
    return marks


def remember_trace(bv: Any, session: TraceSession) -> None:
    """Save the session's trace path, slide and bookmarks in the database metadata.

    State that must be kept (saved by a newer release, in a format this one does not read, or
    longer than :data:`MAX_STATE_CHARS`, which no release writes) is left unchanged; unreadable
    state is replaced.  At most :data:`MAX_REMEMBERED_TRACES` traces are kept (the least
    recently used go first).
    """
    state, kept = _read_state(bv)
    if kept:
        log_warn(f"the trace state in this database {kept}; it is left unchanged")
        return
    key = session.db.source_fingerprint
    traces = state["traces"]
    bookmarks = _bookmarks_to_save(traces.get(key), session)
    # Each entry's rank is computed once (a sort that scanned for the minimum again for every
    # entry to drop took hours on crafted state); the new entry ranks above all of them.
    ranks = {name: _used(entry) for name, entry in traces.items()}
    used = min(max(ranks.values(), default=0) + 1, MAX_USED - 1)
    traces[key] = {
        "path": session.trace_path,
        "slide": session.address_map.slide,
        "bookmarks": bookmarks,
        "used": used,
    }
    ranks[key] = used
    if len(traces) > MAX_REMEMBERED_TRACES:
        # One stable sort: the least recently used go first, the earliest saved of equals
        # before the others; the new entry has the highest rank (last among equals, should
        # crafted counters reach the cap) and always stays.
        order = sorted(traces, key=lambda name: (ranks[name], name == key))
        keep = set(order[len(traces) - MAX_REMEMBERED_TRACES:])
        state["traces"] = traces = {name: entry for name, entry in traces.items() if name in keep}
    state["last"] = key
    text = _encode_state(state)
    if text is not None and len(text) > MAX_STATE_CHARS:
        _fit_state(state, key, ranks)
        text = _encode_state(state)
        if text is not None and len(text) > MAX_STATE_CHARS:
            # Only a path far longer than any system opens gets here: writing it would make
            # every later save leave the state unchanged.
            log_warn("the path of this trace is too long to save in the database; the trace state was not saved")
            return
    if text is not None:
        _store_state(bv, text)


def remembered(bv: Any, fingerprint: str) -> Optional[dict]:
    """What :func:`remember_trace` saved for the trace with ``fingerprint``, or None."""
    entry = load_state(bv)["traces"].get(fingerprint)
    return entry if isinstance(entry, dict) else None


def last_trace_path(bv: Any) -> Optional[str]:
    state = load_state(bv)
    entry = state["traces"].get(state["last"]) if state["last"] else None
    path = entry.get("path") if isinstance(entry, dict) else None
    return path if isinstance(path, str) and path else None


class _SavedTraceMemo:
    """``(session_id, view type)`` -> whether that view's database names a trace to reload, as last read.

    Thread-safe.  An answer read while the state was being saved is dropped (``put`` with
    the generation from before the read), so a stale answer is never kept.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answers: OrderedDict = OrderedDict()
        self._generation = 0

    def get(self, key: Any) -> tuple:
        """``(answer or None, generation)``."""
        with self._lock:
            answer = self._answers.get(key) if key is not None else None
            if answer is not None:
                self._answers.move_to_end(key)
            return answer, self._generation

    def put(self, key: Any, answer: bool, generation: int) -> None:
        with self._lock:
            if key is None or generation != self._generation:
                return
            self._answers[key] = answer
            while len(self._answers) > MAX_MEMO_FILES:
                self._answers.popitem(last=False)

    def forget(self, key: Any) -> None:
        with self._lock:
            self._generation += 1
            if key is not None:
                self._answers.pop(key, None)


_SAVED_TRACE = _SavedTraceMemo()


def _memo_key(bv: Any) -> Optional[tuple]:
    """The file and view type of ``bv`` (the views of one file, Raw and ELF say, keep their own metadata)."""
    try:
        key = bv.file.session_id
    except Exception:
        return None
    if not isinstance(key, int):
        return None
    try:
        kind = bv.view_type
    except Exception:
        kind = None
    return key, kind if isinstance(kind, str) else None


def has_saved_trace(bv: Any) -> bool:
    """Whether the database names a trace to reload (the validity of Reload Last Trace).

    Binary Ninja asks on every menu and command palette it shows, on the main thread: the
    saved state is parsed once per view and the answer kept until the state is saved again.
    """
    key = _memo_key(bv)
    answer, generation = _SAVED_TRACE.get(key)
    if answer is not None:
        return answer
    found = last_trace_path(bv) is not None
    _SAVED_TRACE.put(key, found, generation)
    return found


def restore_into(bv: Any, session: TraceSession) -> bool:
    """Apply the saved slide and bookmarks of this trace to ``session``; False when none were saved."""
    return restore_saved(bv, session)[0]


def restore_saved(bv: Any, session: TraceSession) -> tuple:
    """``(found, slide restored)``: apply what was saved for this trace to ``session``.

    The bookmarks are applied whenever an entry exists; the slide only when it is a valid
    address offset (a damaged one is ignored, so the caller can infer it instead).
    """
    entry = remembered(bv, session.db.source_fingerprint)
    if entry is None:
        return False, False
    slide = entry.get("slide")
    restored = type(slide) is int and 0 <= slide < 1 << 64
    if restored:
        session.set_address_map(session.address_map.with_slide(slide))
    marks = Bookmarks.from_json(entry.get("bookmarks"), session.step_count)
    if marks.newer_format:
        log_warn("this trace's bookmarks were saved by a newer Tenet Trace Explorer; they were not restored "
                 "(saving leaves them unchanged)")
    elif marks.skipped:
        log_warn(f"at least {marks.skipped:,} saved bookmarks of this trace were not restored (damaged, past the "
                 f"end of the trace or past the bookmark limit)")
    session.set_bookmarks(marks)
    return True, restored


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
