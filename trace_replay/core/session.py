"""The state of one trace being explored, and what the views show of it.

A :class:`TraceSession` holds the opened trace, the current step, the mapping of trace
addresses onto the binary, the memory range being watched and the bookmarks.  It
answers every navigation command and builds plain data for the views (register rows,
hex rows, the timeline), so the user interface only draws what it is given.  Listeners
registered with :meth:`TraceSession.subscribe` are told when the step, the mapping, the
watched range or the bookmarks change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from . import calls
from .bookmarks import Bookmarks
from .errors import Cancelled
from .model import Access, RegisterState
from .parser import READ, READ_WRITE, WRITE, kind_name
from .rebase import AddressMap, SlideGuess, infer_slide
from .textfmt import format_address, format_count, format_value, plural, printable
from .tracedb import MAX_MEMORY_WINDOW, MEMORY_SCAN_SEGMENTS, TraceDB

__all__ = (
    "CHANGE_BOOKMARKS",
    "CHANGE_FOCUS",
    "CHANGE_MAPPING",
    "CHANGE_STEP",
    "CHANGE_WATCH",
    "HexCell",
    "HexRow",
    "RegisterRow",
    "TimelineModel",
    "TraceSession",
)

CHANGE_STEP = "step"
CHANGE_MAPPING = "mapping"
CHANGE_WATCH = "watch"
CHANGE_FOCUS = "focus"
CHANGE_BOOKMARKS = "bookmarks"
HEX_WIDTH = 16
MAX_SKIP_SEGMENTS = 4096
"""Segments searched by :meth:`TraceSession.next_mapped` before it gives up."""
EXACT_TIMELINE_STEPS = 1 << 15
"""Traces up to this many steps shade the timeline per step; longer ones per segment."""
MAX_LISTENER_ERRORS = 10
EXACT_MARKER_SEGMENTS = 8
"""Segments decoded for the run (or access) markers of the timeline; past this they are drawn
per segment.  The sidebar redraws the timeline on the main thread whenever the instruction
under the cursor changes (on every step with Follow on), so this stays well below what the
segment cache holds; a script may ask for more (``exact_segments``)."""


@dataclass(frozen=True)
class RegisterRow:
    """One line of the register view."""

    name: str
    text: str
    value: Optional[int]
    changed: bool
    """Changed by the previous instruction."""
    role: str = ""
    """``pc``, ``sp`` or empty."""


@dataclass(frozen=True)
class HexCell:
    """One byte of the hex view."""

    text: str
    value: Optional[int]
    state: int
    """:data:`~.model.UNKNOWN`, :data:`~.model.KNOWN` or :data:`~.model.INFERRED`."""
    access: int
    """Bit 1: the current instruction reads the byte; bit 2: it writes it."""
    after: Optional[int]
    """The value the current instruction writes, when it writes the byte."""
    watched: bool = False


@dataclass(frozen=True)
class HexRow:
    address: int
    address_text: str
    cells: tuple
    ascii: str
    complete: bool = True
    """False when the search for earlier (or later) accesses stopped at its budget: a byte
    shown as unknown may have been accessed further away in the trace."""


@dataclass(frozen=True)
class TimelineModel:
    """What the timeline draws: one entry per horizontal bucket."""

    step_count: int
    cursor: int
    """Bucket of the current step."""
    mapped: bytes
    """1 when the bucket runs code of the binary (0: only code outside it, such as libraries)."""
    executions: tuple
    """Executions of the focused instruction per bucket."""
    reads: tuple
    writes: tuple
    bookmarks: tuple
    """Buckets holding a bookmark."""
    exact: bool

    @property
    def buckets(self) -> int:
        return len(self.mapped)

    def step_at(self, fraction: float) -> int:
        """The step at a horizontal position (0.0 = left edge, 1.0 = right edge)."""
        position = min(max(float(fraction), 0.0), 1.0)
        return min(self.step_count - 1, int(position * self.step_count))


class TraceSession:
    """One trace opened against one binary."""

    def __init__(self, db: TraceDB, address_map: Optional[AddressMap] = None, trace_path: str = "",
                 cache_path: Optional[str] = None) -> None:
        self.db = db
        self.address_map = address_map or AddressMap()
        self.trace_path = trace_path
        self.cache_path = cache_path
        self.step = 0
        self.bookmarks = Bookmarks()
        self.watch: Optional[tuple] = None
        self.focus: Optional[int] = None
        """Binary address of the instruction whose executions the timeline marks."""
        self._listeners: list = []
        self.listener_errors: list = []
        """Errors of listeners that were unsubscribed because they raised."""
        self.search_running = False
        """Set by the user interface while a navigation search for this trace runs in the background."""
        self._segment_mapped: Optional[tuple] = None
        """``(address map, flags)``: the per-segment flags of :meth:`_mapped_segments` and the map they were built from."""
        self._layers: dict = {}

    # -- listeners ------------------------------------------------------------------

    def subscribe(self, listener: Callable[[str], None]) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: Callable[[str], None]) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self, change: str) -> None:
        """Tell every listener; one that raises is unsubscribed (its error kept in ``listener_errors``)."""
        for listener in list(self._listeners):
            try:
                listener(change)
            except Exception as exc:
                self.unsubscribe(listener)
                if len(self.listener_errors) < MAX_LISTENER_ERRORS:
                    self.listener_errors.append(f"{type(exc).__name__}: {exc}")

    def close(self) -> None:
        self._listeners.clear()
        self.db.close()

    # -- mapping ----------------------------------------------------------------------

    def set_address_map(self, address_map: AddressMap) -> None:
        self.address_map = address_map
        self._segment_mapped = None
        self._notify(CHANGE_MAPPING)

    def guess_slide(self, verify: Optional[Callable[[int, int], bool]] = None, ranges: Optional[tuple] = None,
                    samples: int = 16, cancelled: Optional[Callable[[], bool]] = None) -> SlideGuess:
        """Infer the slide onto ``ranges`` (default: the mapping's ranges); see :func:`~.rebase.infer_slide`."""
        _, lengths = self.db.sample(samples)
        target = self.address_map.ranges if ranges is None else ranges
        return infer_slide(self.db.executed_pages(), target, lengths, verify, cancelled=cancelled)

    def to_view(self, address: Optional[int]) -> Optional[int]:
        return self.address_map.to_view(address)

    def to_trace(self, view_address: int) -> int:
        return self.address_map.to_trace(view_address)

    def _mapped_segments(self, address_map: Optional[AddressMap] = None) -> bytearray:
        """Per segment, whether it may run code of the binary under ``address_map`` (default: the
        current mapping).  The flags are cached with the map they were built from, and only while
        that map is still the session's: a background search that built them from a map that
        :meth:`set_address_map` has since replaced neither stores nor reuses them."""
        amap = self.address_map if address_map is None else address_map
        cached = self._segment_mapped
        if cached is not None and cached[0] is amap:
            return cached[1]
        flags = self.db.segment_flags(amap.maps_page)
        if self.address_map is amap:
            self._segment_mapped = (amap, flags)
        return flags

    # -- position ---------------------------------------------------------------------

    @property
    def step_count(self) -> int:
        return self.db.step_count

    def seek(self, step: int) -> int:
        """Go to ``step`` (clamped to the trace); returns the new step."""
        target = min(max(int(step), 0), self.db.step_count - 1)
        if target != self.step:
            self.step = target
            self._notify(CHANGE_STEP)
        return self.step

    def step_forward(self, count: int = 1) -> int:
        return self.seek(self.step + max(1, count))

    def step_backward(self, count: int = 1) -> int:
        return self.seek(self.step - max(1, count))

    def step_over_forward(self) -> int:
        return self.seek(self.find_step_over(True))

    def step_over_backward(self) -> int:
        return self.seek(self.find_step_over(False))

    def first(self) -> int:
        return self.seek(0)

    def last(self) -> int:
        return self.seek(self.db.step_count - 1)

    def _go(self, found: Optional[int]) -> Optional[int]:
        if found is None:
            return None
        return self.seek(found)

    # The find_* methods search without moving, so the user interface can run them in a
    # background task (``cancelled()`` is polled before each segment is decoded) and seek
    # to the result on the main thread.

    def find_step_over(self, forward: bool, cancelled: Optional[Callable[[], bool]] = None) -> int:
        """The step :meth:`step_over_forward` (or :meth:`step_over_backward`) goes to; the session does not move."""
        if forward:
            return calls.step_over_forward(self.db, self.step, cancelled)
        return calls.step_over_backward(self.db, self.step, cancelled)

    def find_execution(self, view_address: int, forward: bool,
                       cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The step :meth:`go_to_execution` goes to (None if never); the session does not move."""
        address = self.to_trace(view_address)
        if forward:
            return self.db.next_execution(address, self.step, cancelled)
        return self.db.prev_execution(address, self.step, cancelled)

    def find_access(self, address: int, forward: bool, kinds: int = READ_WRITE, length: int = 1,
                    cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The step :meth:`go_to_access` goes to (None if never); the session does not move."""
        if forward:
            return self.db.next_access(address, self.step, kinds, length, cancelled)
        return self.db.prev_access(address, self.step, kinds, length, cancelled)

    def go_to_execution(self, view_address: int, forward: bool) -> Optional[int]:
        """The next (or previous) time the binary's instruction at ``view_address`` runs; None if never."""
        return self._go(self.find_execution(view_address, forward))

    def go_to_access(self, address: int, forward: bool, kinds: int = READ_WRITE, length: int = 1) -> Optional[int]:
        """The next (or previous) instruction that reads/writes ``length`` bytes at the trace address ``address``."""
        return self._go(self.find_access(address, forward, kinds, length))

    def next_mapped(self, forward: bool = True) -> Optional[int]:
        """The next (or previous) step whose instruction lies in the binary (skipping library code)."""
        found = self.find_mapped(forward)
        return None if found is None else self.seek(found)

    def find_mapped(self, forward: bool = True) -> Optional[int]:
        """The step :meth:`next_mapped` goes to (None if none, or none within the search budget:
        :meth:`search_mapped` tells the two apart); the session does not move."""
        return self.search_mapped(forward)[0]

    def search_mapped(self, forward: bool = True, cancelled: Optional[Callable[[], bool]] = None) -> tuple:
        """``(step or None, exhausted)``: :meth:`find_mapped`, and whether the search gave up after
        :data:`MAX_SKIP_SEGMENTS` segments with steps left to search (a None step then does not
        mean that no later, or earlier, step runs code of the binary).  ``cancelled()`` is
        polled before each segment is searched (:class:`~.errors.Cancelled`)."""
        db = self.db
        amap = self.address_map  # one map for the whole search, even if the mapping changes meanwhile
        flags = self._mapped_segments(amap)
        step = self.step + (1 if forward else -1)
        number = db.segment_of(min(max(step, 0), db.step_count - 1))
        searched = 0
        while 0 <= step < db.step_count and searched < MAX_SKIP_SEGMENTS:
            if cancelled is not None and cancelled():
                raise Cancelled("the search was cancelled")
            first, count = db.segment_span(number)
            if flags[number]:
                stop = first + count if forward else first - 1
                for candidate in range(step, stop, 1 if forward else -1):
                    if candidate >= db.pc_known_from and amap.maps(db.pc(candidate)):
                        return candidate, False
            searched += 1
            number += 1 if forward else -1
            if not 0 <= number < db.segment_count:
                return None, False
            first, count = db.segment_span(number)
            step = first if forward else first + count - 1
        return None, 0 <= step < db.step_count

    def go_to_bookmark(self, forward: bool) -> Optional[int]:
        found = self.bookmarks.next_after(self.step) if forward else self.bookmarks.prev_before(self.step)
        return None if found is None else self.seek(found.step)

    # -- bookmarks and watch ---------------------------------------------------------------

    def toggle_bookmark(self, note: str = "") -> bool:
        """Bookmark the current step, or remove its bookmark; returns whether it is now bookmarked."""
        if self.step in self.bookmarks:
            self.bookmarks.remove(self.step)
            marked = False
        else:
            marked = self.bookmarks.add(self.step, note)
        self._notify(CHANGE_BOOKMARKS)
        return marked

    def set_bookmarks(self, bookmarks: Bookmarks) -> None:
        self.bookmarks = bookmarks
        self._notify(CHANGE_BOOKMARKS)

    def set_watch(self, address: Optional[int], length: int = 1) -> None:
        """Watch ``length`` bytes at the trace address ``address`` (None: stop watching)."""
        self.watch = None if address is None else (int(address), max(1, min(int(length), MAX_MEMORY_WINDOW)))
        self._notify(CHANGE_WATCH)

    def set_focus(self, view_address: Optional[int]) -> None:
        """The binary address whose executions the timeline marks (None: none)."""
        if view_address != self.focus:
            self.focus = view_address
            self._notify(CHANGE_FOCUS)

    # -- state ------------------------------------------------------------------------------

    def pc(self) -> Optional[int]:
        return self.db.pc(self.step)

    def view_pc(self) -> Optional[int]:
        """The binary's address of the current instruction, or None when it is outside the binary."""
        return self.to_view(self.pc())

    def registers(self) -> RegisterState:
        return self.db.registers(self.step)

    def accesses(self) -> tuple:
        return self.db.accesses(self.step)

    def register_rows(self) -> list:
        state = self.registers()
        digits = self.db.arch.value_digits
        rows = []
        for index, name in enumerate(state.names):
            value = state.values[index]
            role = "pc" if index == self.db.pc_index else "sp" if index == self.db.sp_index else ""
            rows.append(RegisterRow(name, format_value(value, digits), value, state.is_changed(index), role))
        return rows

    def memory_rows(self, address: int, rows: int = 16, width: int = HEX_WIDTH,
                    budget: int = MEMORY_SCAN_SEGMENTS) -> list:
        """Hex rows of ``rows`` x ``width`` bytes starting at ``address`` (rounded down to ``width``).

        An address outside the 64-bit address space is moved to its nearest end.  At most
        ``budget`` segments are searched back (and ahead) for each byte's accesses; see
        :meth:`~.tracedb.TraceDB.memory`.
        """
        width = max(1, min(int(width), 64))
        rows = max(1, min(int(rows), MAX_MEMORY_WINDOW // width))
        address = min(max(int(address), 0), (1 << 64) - 1)
        start = address - address % width
        length = min(rows * width, (1 << 64) - start)
        snapshot = self.db.memory(self.step, start, length, budget=budget)
        watch_low, watch_high = (self.watch[0], self.watch[0] + self.watch[1]) if self.watch else (0, 0)
        result = []
        for row in range(0, length, width):
            cells = []
            text = []
            for offset in range(row, min(row + width, length)):
                state = snapshot.known[offset]
                value = snapshot.data[offset] if state else None
                access = snapshot.access[offset]
                after = snapshot.after[offset] if access & WRITE else None
                cells.append(HexCell(
                    f"{value:02x}" if value is not None else "??", value, state, access, after,
                    watch_low <= start + offset < watch_high,
                ))
                text.append(printable(value))
            result.append(HexRow(start + row, f"{start + row:0{self.db.arch.value_digits}x}", tuple(cells), "".join(text),
                                 snapshot.complete))
        return result

    def timeline(self, buckets: int, exact_segments: int = EXACT_MARKER_SEGMENTS) -> TimelineModel:
        """The timeline at ``buckets`` horizontal positions.

        The layers are cached separately: the shading until the mapping changes, the run
        markers until the focus changes, the access markers until the watched range
        changes; moving through the trace only moves the cursor.  At most
        ``exact_segments`` segments are decoded for the run markers (and for each kind of
        access marker); past that they are drawn per segment.
        """
        db = self.db
        buckets = max(1, min(int(buckets), db.step_count, 1 << 16))
        exact_segments = max(0, int(exact_segments))
        mapped = self._layer("mapped", (buckets, self.address_map), lambda: bytes(self._mapped_buckets(buckets)))
        executions, exact_runs = self._layer("runs", (buckets, self.address_map, self.focus, exact_segments),
                                             lambda: self._run_layer(buckets, exact_segments))
        reads, writes, exact_accesses = self._layer("accesses", (buckets, self.watch, exact_segments),
                                                    lambda: self._access_layer(buckets, exact_segments))
        marks = tuple(sorted({min(buckets - 1, mark.step * buckets // db.step_count) for mark in self.bookmarks}))
        cursor = min(buckets - 1, self.step * buckets // db.step_count)
        return TimelineModel(db.step_count, cursor, mapped, executions, reads, writes, marks,
                             exact_runs and exact_accesses)

    def _layer(self, name: str, key: tuple, build: Callable[[], Any]) -> Any:
        cached = self._layers.get(name)
        if cached is not None and cached[0] == key:
            return cached[1]
        value = build()
        self._layers[name] = (key, value)
        return value

    def _run_layer(self, buckets: int, exact_segments: int = EXACT_MARKER_SEGMENTS) -> tuple:
        if self.focus is None:
            return (0,) * buckets, True
        density = self.db.execution_density(self.to_trace(self.focus), buckets, exact_segments)
        return density.counts, density.exact

    def _access_layer(self, buckets: int, exact_segments: int = EXACT_MARKER_SEGMENTS) -> tuple:
        if self.watch is None:
            return (0,) * buckets, (0,) * buckets, True
        address, length = self.watch
        reads = self.db.access_density(address, length, READ, buckets, exact_segments)
        writes = self.db.access_density(address, length, WRITE, buckets, exact_segments)
        return reads.counts, writes.counts, reads.exact and writes.exact

    def _mapped_buckets(self, buckets: int) -> bytearray:
        """Which buckets run code of the binary: per step for short traces, per segment otherwise."""
        db = self.db
        mapped = bytearray(buckets)
        if db.step_count <= EXACT_TIMELINE_STEPS:
            maps = self.address_map.maps
            for number in range(db.segment_count):
                first, _ = db.segment_span(number)
                for offset, pc in enumerate(db.segment_pcs(number)):
                    if maps(pc):
                        mapped[min(buckets - 1, (first + offset) * buckets // db.step_count)] = 1
            return mapped
        flags = self._mapped_segments()
        for number in range(db.segment_count):
            if flags[number]:
                first, count = db.segment_span(number)
                low = min(buckets - 1, first * buckets // db.step_count)
                high = min(buckets - 1, (first + count - 1) * buckets // db.step_count)
                for bucket in range(low, high + 1):
                    mapped[bucket] = 1
        return mapped

    # -- text -------------------------------------------------------------------------------

    def describe_access(self, access: Access) -> str:
        return f"{kind_name(access.kind)} {format_address(access.address)} ({plural(access.length, 'byte')}): {access.data[:16].hex()}{'...' if access.length > 16 else ''}"

    def status(self) -> str:
        """One line about the current step."""
        pc = self.pc()
        view = self.to_view(pc)
        place = format_address(pc)
        if pc is not None and view is None:
            place += " (outside the binary)"
        elif view is not None and view != pc:
            place += f" = {format_address(view)} in the binary"
        text = f"Step {format_count(self.step)} of {format_count(self.db.step_count - 1)}  PC {place}"
        accesses = self.accesses()
        if accesses:
            text += "  " + "; ".join(self.describe_access(access) for access in accesses[:3])
            if len(accesses) > 3:
                text += f"; {len(accesses) - 3} more"
        note = self.bookmarks.note(self.step)
        if note is not None:
            text += f"  [bookmark{': ' + note if note else ''}]"
        return text

    def summary_markdown(self) -> str:
        """A Markdown report on the trace and the mapping."""
        db = self.db
        stats = db.stats
        lines = [
            f"# Trace {db.source_name or '(unnamed)'}",
            "",
            "| | |",
            "|---|---|",
            f"| Architecture | {db.arch.title} ({len(db.register_names)} registers) |",
            f"| Steps | {format_count(db.step_count)} |",
            f"| Lines read | {format_count(stats.lines)} |",
            f"| Memory accesses | {format_count(stats.accesses)} ({format_count(stats.access_bytes)} bytes) |",
            f"| Segments | {format_count(db.segment_count)} |",
            f"| Mapping | {self.address_map.describe()} |",
        ]
        if self.trace_path:
            lines.append(f"| Trace file | `{self.trace_path}` |")
        if self.cache_path:
            lines.append(f"| Cache file | `{self.cache_path}` |")
        flags = self._mapped_segments()
        share = sum(flags) / len(flags) if len(flags) else 0.0
        lines.append(f"| Segments running code of the binary | {share:.0%} |")
        # The fields past the limit of a cut line count as one unreadable field.
        bad = ("at least " if stats.truncated_lines else "") + format_count(stats.bad_fields)
        problems = [
            ("Blank lines", stats.blank_lines, format_count(stats.blank_lines)),
            ("Malformed lines (skipped)", stats.malformed_lines, format_count(stats.malformed_lines)),
            ("Overlong lines (skipped)", stats.overlong_lines, format_count(stats.overlong_lines)),
            ("Unreadable fields (skipped)", stats.bad_fields, bad),
            ("Lines cut at the field limit (the rest skipped)", stats.truncated_lines,
             format_count(stats.truncated_lines)),
            ("Register fields dropped (too many registers)", stats.dropped_registers,
             format_count(stats.dropped_registers)),
        ]
        lines.extend(f"| {label} | {text} |" for label, count, text in problems if count)
        if stats.warnings:
            lines += ["", "## Input problems", ""]
            lines.extend(f"* {warning}" for warning in stats.warnings)
        pages = sorted(db.executed_pages(), key=lambda item: -item[1])[:10]
        if pages:
            lines += ["", "## Most executed pages", "", "| Trace page | Binary page | Segments |", "|---|---|---|"]
            for page, weight in pages:
                view = self.to_view(page)
                lines.append(f"| {format_address(page)} | {format_address(view)} | {format_count(weight)} |")
        if len(self.bookmarks):
            lines += ["", "## Bookmarks", ""]
            lines.extend(f"* step {format_count(mark.step)}{': ' + mark.note if mark.note else ''}" for mark in self.bookmarks)
        return "\n".join(lines) + "\n"

