"""Building a trace cache from Tenet trace text in one streaming pass.

:func:`index_trace` reads a :class:`~.source.TraceSource` and writes the cache to a
binary file object it is handed; :func:`trace_replay.files.build_cache_file` gives it a
new file on disk.

The text is read line by line and never held in memory as a whole.  Each line that
holds at least one readable field is one *step*: the state reached after the previous
instruction executed, with the program counter at the instruction about to execute.
The memory accesses written on line *k* were made by the instruction of step *k - 1*,
so they are attached to that step (accesses on the first line, which no traced
instruction made, are kept as reads of step 0: they show the memory at the start).

Steps are grouped into segments of ``segment_steps`` (fewer when a segment's memory
data passes ``segment_bytes``).  Each finished segment is compressed and written out at
once, together with a checkpoint of the full register state at its first step; only the
small per-segment page index entries stay in memory.  At the end the page indexes are
transposed into page-major order and written with the segment table and the table of
contents.  Memory use is therefore one segment plus a few dozen bytes per (segment,
page) pair while reading, and about a hundred more per distinct page for the
transposition at the end.  The work per line is bounded too: lines over the line limit
are skipped, at most :data:`~.parser.MAX_LINE_FIELDS` fields of a line are read, and a
trace touching more than :data:`MAX_INDEX_ENTRIES` (segment, page) pairs is refused
with :class:`ParseError` rather than exhausting memory.
"""

from __future__ import annotations

from array import array
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Callable, Optional

from .arch import PC_CANDIDATES, SP_CANDIDATES, ArchSpec, architecture_by_name, detect_architecture, generic_architecture
from .errors import Cancelled, ParseError
from .pageindex import PageIndex
from .parser import (
    ACCESS_KINDS,
    MAX_LINE_FIELDS,
    MAX_LINE_SCAN,
    MAX_NAME_LENGTH,
    MAX_VALUE,
    READ,
    ParseLimits,
    _fields,
    _parse_line,
    parse_line,
)
from .segment import ACCESS_ITEM_BYTES, MAX_SEGMENT_BLOB_BYTES, SegmentBuilder
from .source import TraceSource
from .store import MAX_BLOB_BYTES, MAX_TABLE_BYTES, U32, U64, CacheWriter

__all__ = ("IndexOptions", "TraceStats", "index_trace")

PROGRESS_LINES = 1 << 14
"""Progress is reported (and cancellation checked) every this many lines, or sooner (:data:`PROGRESS_BYTES`)."""
PROGRESS_BYTES = 4 << 20
"""Progress is also reported once this many characters were read since the last report, so a
trace of long lines is checked for cancellation as often as one of short lines (and, for a
gzip file, once this many compressed bytes were read)."""
POSITION_LINES = 64
"""Lines between two looks at the compressed position of a gzip file."""
SPELLING_LIMIT = 4096
"""Register spellings remembered for the fast path (a hostile trace can invent any number)."""
MAX_SPELLING_LENGTH = 2 * MAX_NAME_LENGTH
"""The longest spelling (a name with the spaces around it) remembered for the fast path; a
name padded with megabytes of whitespace is still read, but its spelling is not kept."""
PENDING_FIELDS = 1 << 14
"""Fields held while the architecture is undecided; past this it is decided at once."""
PENDING_BYTES = 8 << 20
"""Memory-access bytes held while the architecture is undecided; past this it is decided at once."""
PENDING_NAMES = 4096
"""Distinct register names collected for detection (program counter and stack pointer names always count)."""
_ALWAYS_COLLECTED = frozenset(PC_CANDIDATES + SP_CANDIDATES)
MAX_SEGMENT_BYTES = 64 << 20
"""The largest ``segment_bytes``: with the access records of one more (64 MiB) line a segment
stays under :data:`~.segment.MAX_SEGMENT_BLOB_BYTES`."""
MAX_STORED_WARNINGS = 1000
"""Warnings kept in the cache's table of contents (the counts stay exact)."""
MAX_INDEX_ENTRIES = 1 << 24
"""(segment, page) pairs of either page index the indexer keeps; a trace that needs more is refused."""


@dataclass(frozen=True)
class IndexOptions:
    """How a trace is indexed."""

    architecture: Optional[str] = None
    """Force a register table (``x86``, ``x86_64``, ``arm``, ``aarch64``); None detects it."""
    segment_steps: int = 4096
    segment_bytes: int = 8 << 20
    """A segment is closed once its encoded size (program counters, register changes,
    accesses and their data) reaches this; one more line can push it further."""
    detect_lines: int = 64
    """Lines read before giving up on detecting a known architecture."""
    level: int = 1
    """zlib compression level of the cache."""
    limits: ParseLimits = field(default_factory=ParseLimits)

    def __post_init__(self) -> None:
        if self.architecture is not None and architecture_by_name(self.architecture) is None:
            raise ValueError(f"unknown architecture {self.architecture!r}")
        if not 1 <= self.segment_steps <= 1 << 20:
            raise ValueError("segment_steps must be between 1 and 1048576")
        if not 1 <= self.segment_bytes <= MAX_SEGMENT_BYTES:
            raise ValueError(f"segment_bytes must be between 1 and {MAX_SEGMENT_BYTES}")
        if self.detect_lines < 1:
            raise ValueError("detect_lines must be positive")
        if not 0 <= self.level <= 9:
            raise ValueError("level must be between 0 and 9")


@dataclass(frozen=True)
class TraceStats:
    """What reading the trace text found."""

    lines: int = 0
    steps: int = 0
    blank_lines: int = 0
    malformed_lines: int = 0
    """Lines with no readable field (skipped)."""
    bad_fields: int = 0
    """Unreadable fields on otherwise readable lines, and on malformed lines.  The fields past the
    field limit of a line count as one, so this is a lower bound when ``truncated_lines`` > 0."""
    overlong_lines: int = 0
    accesses: int = 0
    access_bytes: int = 0
    dropped_registers: int = 0
    """Register fields skipped because the trace names more than the limit of distinct registers."""
    warnings: tuple = ()
    truncated_lines: int = 0
    """Lines cut at :data:`~.parser.MAX_LINE_FIELDS` (or :data:`~.parser.MAX_LINE_SCAN`) fields."""

    def to_json(self) -> dict:
        return {
            "lines": self.lines,
            "steps": self.steps,
            "blank_lines": self.blank_lines,
            "malformed_lines": self.malformed_lines,
            "bad_fields": self.bad_fields,
            "overlong_lines": self.overlong_lines,
            "accesses": self.accesses,
            "access_bytes": self.access_bytes,
            "dropped_registers": self.dropped_registers,
            "warnings": list(self.warnings[:MAX_STORED_WARNINGS]),
            "truncated_lines": self.truncated_lines,
        }

    @classmethod
    def from_json(cls, value: Any) -> Optional["TraceStats"]:
        """The statistics from their JSON form, or None if it is malformed."""
        if not isinstance(value, dict):
            return None
        numbers = {}
        for name in ("lines", "steps", "blank_lines", "malformed_lines", "bad_fields", "overlong_lines",
                     "accesses", "access_bytes", "dropped_registers"):
            number = value.get(name)
            if type(number) is not int or number < 0:
                return None
            numbers[name] = number
        truncated = value.get("truncated_lines", 0)  # absent in a cache written by an earlier release
        if type(truncated) is not int or truncated < 0:
            return None
        numbers["truncated_lines"] = truncated
        warnings = value.get("warnings")
        if not isinstance(warnings, list) or not all(isinstance(item, str) for item in warnings):
            return None
        return cls(warnings=tuple(warnings[:MAX_STORED_WARNINGS]), **numbers)

    @property
    def problems(self) -> int:
        return self.malformed_lines + self.overlong_lines + self.bad_fields + self.dropped_registers


def _check_table_budget(sizes) -> None:
    """Raise :class:`ParseError` when one table of ``sizes`` (bytes) exceeds :data:`~.store.MAX_BLOB_BYTES`
    or all of them exceed :data:`~.store.MAX_TABLE_BYTES` (the limits the cache reader enforces)."""
    total = 0
    for size in sizes:
        total += size
        if size > MAX_BLOB_BYTES or total > MAX_TABLE_BYTES:
            raise ParseError(f"the trace is too large to index: its index tables would take more than a cache "
                             f"may hold ({MAX_BLOB_BYTES:,} bytes for one, {MAX_TABLE_BYTES:,} in all)")


class _Builder:
    """The streaming state machine behind :func:`index_trace`."""

    def __init__(self, writer: CacheWriter, options: IndexOptions) -> None:
        self.writer = writer
        self.options = options
        self.limits = options.limits
        self.arch: Optional[ArchSpec] = None
        if options.architecture is not None:
            self._set_arch(architecture_by_name(options.architecture))  # type: ignore[arg-type]
        self.pending: list = []
        """``(line number, registers, accesses)`` of the lines held while the architecture is undecided."""
        self.pending_names: dict = {}
        self.pending_fields = 0
        self.pending_bytes = 0
        self.replaying: Optional[int] = None
        """The number of the held line being replayed once the architecture is decided (warnings name it)."""
        # statistics
        self.lines = 0
        self.blank = 0
        self.malformed = 0
        self.bad_fields = 0
        self.overlong = 0
        self.accesses = 0
        self.access_bytes = 0
        self.dropped = 0
        self.truncated = 0
        self.warnings: list = []
        # trace state
        self.steps = 0
        self.snapshot_accesses = 0
        """Memory fields of the first step's line: what the memory held before any instruction ran."""
        self.pc = 0
        self.pc_known_from: Optional[int] = None
        self.segment: Optional[SegmentBuilder] = None
        self.encoded = 0
        """Encoded bytes of the open segment so far (it is closed at ``segment_bytes``)."""
        self._segment_steps = options.segment_steps
        self._segment_bytes = options.segment_bytes
        # segment table and index entries (segment-major)
        self.seg_first = array(U64)
        self.seg_steps = array(U32)
        self.seg_offset = array(U64)
        self.seg_length = array(U64)
        self.seg_size = array(U32)
        self.checkpoints: list = []
        self.checkpoint_known = array(U64)
        self.exec_page = array(U64)
        self.exec_seg = array(U32)
        self.exec_mask = array(U64)
        self.mem_page = array(U64)
        self.mem_seg = array(U32)
        self.mem_read = array(U64)
        self.mem_write = array(U64)
        self._exec_pages_floor = 0
        self._mem_pages_floor = 0
        """The most distinct pages one segment executed (accessed): at least that many pages are indexed."""

    # -- registers ----------------------------------------------------------------

    def _set_arch(self, arch: ArchSpec) -> None:
        self.arch = arch
        self.names = list(arch.registers)
        self.index_of = {name: index for index, name in enumerate(self.names)}
        for alias, target in arch.aliases:
            self.index_of[alias] = self.index_of[target]
        self.values = [0] * len(self.names)
        self.known = 0
        self.pc_index = self.index_of[arch.pc]
        self._kinds = {key: kind for key, kind in ACCESS_KINDS}

    def _register_index(self, name: str) -> int:
        """The index of a register name not seen before (-1 when the table is full)."""
        assert self.arch is not None
        canonical = self.arch.canonical(name)
        index = self.index_of.get(canonical)
        if index is None:
            if len(self.names) >= self.limits.max_registers:
                if len(self.index_of) < SPELLING_LIMIT:
                    self.index_of[name] = -1
                self._warn(f"line {self._line()}: register {name!r} dropped "
                           f"(more than {self.limits.max_registers} registers)")
                return -1
            index = len(self.names)
            self.names.append(canonical)
            self.values.append(0)
            self.index_of[canonical] = index
        self.index_of[name] = index
        return index

    def _decide_arch(self) -> None:
        detected = detect_architecture(self.pending_names)
        if detected is None:
            detected = generic_architecture(self.pending_names, limit=self.limits.max_registers)
        if detected is None:
            raise ParseError(
                "no program counter register (pc, rip, eip or ip) found; choose the architecture explicitly"
            )
        self._set_arch(detected)
        pending, self.pending, self.pending_names = self.pending, [], {}
        self.pending_fields = self.pending_bytes = 0
        try:
            for line, registers, accesses in pending:
                self.replaying = line
                self._step([(self._resolve(name), value) for name, value in registers], accesses)
        finally:
            self.replaying = None

    def _line(self) -> int:
        """The number of the line being read (or replayed), for warnings."""
        return self.lines if self.replaying is None else self.replaying

    def _resolve(self, name: str) -> int:
        index = self.index_of.get(name)
        return self._register_index(name) if index is None else index

    # -- lines ----------------------------------------------------------------------

    def _warn(self, text: str) -> None:
        if len(self.warnings) < self.limits.max_warnings:
            self.warnings.append(text)

    def overlong_line(self) -> None:
        self.lines += 1
        self.overlong += 1
        self._warn(f"line {self.lines}: longer than {self.limits.max_line_bytes} bytes, skipped")

    def _too_many_fields(self) -> None:
        self.truncated += 1
        self._warn(f"line {self.lines}: more than {MAX_LINE_FIELDS} fields, the rest skipped")

    def _tokenize(self, line: str) -> tuple:
        """:func:`parse_line` with register names already resolved to indices.

        Fields spelled the way the register table knows them take a fast path; anything
        else (other letter case, spaces, unknown names, damage) goes through
        :func:`parse_line`, and a new spelling of a known register is remembered when it
        is at most :data:`MAX_SPELLING_LENGTH` characters.  Like
        :func:`parse_line`, a line is read up to :data:`~.parser.MAX_LINE_FIELDS` non-empty
        fields (and :data:`~.parser.MAX_LINE_SCAN` fields of any kind) and the rest counts
        as one bad field.
        """
        registers: list = []
        accesses: list = []
        bad = 0
        fields = 0
        scanned = 0
        index_of = self.index_of
        kinds = self._kinds
        limit = self.limits.max_access_bytes
        for token in _fields(line):
            scanned += 1
            if scanned > MAX_LINE_SCAN:
                bad += 1
                self._too_many_fields()
                break
            key, separator, value = token.partition("=")
            if not separator and not token.strip():
                continue
            fields += 1
            if fields > MAX_LINE_FIELDS:
                bad += 1
                self._too_many_fields()
                break
            if separator:
                index = index_of.get(key)
                if index is not None:
                    try:
                        number = int(value, 16)
                    except ValueError:
                        bad += 1
                        continue
                    if 0 <= number <= MAX_VALUE:
                        registers.append((index, number))
                    else:
                        bad += 1
                    continue
                kind = kinds.get(key)
                if kind is not None:
                    address_text, colon, hex_text = value.partition(":")
                    if colon and len(hex_text) <= 3 * limit:
                        try:
                            address = int(address_text, 16)
                            data = bytes.fromhex(hex_text)
                        except ValueError:
                            bad += 1
                            continue
                        if address >= 0 and data and len(data) <= limit and address + len(data) - 1 <= MAX_VALUE:
                            accesses.append((kind, address, data))
                            continue
                    bad += 1
                    continue
            names, more, damaged = parse_line(token, limit)
            bad += damaged
            accesses.extend(more)
            for name, number in names:
                index = self._resolve(name)
                if len(key) <= MAX_SPELLING_LENGTH and len(index_of) < SPELLING_LIMIT:
                    index_of[key] = index
                registers.append((index, number))
        return registers, accesses, bad

    def _account(self, registers: list, accesses: list, bad: int) -> bool:
        """Count a parsed line; False when it holds no readable field (it is not a step)."""
        if bad:
            self.bad_fields += bad
        if not registers and not accesses:
            if bad:
                self.malformed += 1
                self._warn(f"line {self.lines}: no readable field, skipped")
            else:
                self.blank += 1
            return False
        if bad:
            self._warn(f"line {self.lines}: {bad} unreadable field{'s' if bad != 1 else ''} skipped")
        return True

    def feed(self, text: str) -> None:
        self.lines += 1
        line = text.strip()
        if not line:
            self.blank += 1
            return
        if "\r" in line:  # only a UTF-16 trace is split on a bare CR (see TraceSource)
            self._warn(f"line {self.lines}: holds a carriage return; the lines of a trace that is not UTF-16 "
                       "must end with LF or CRLF")
        if self.arch is not None:
            registers, accesses, bad = self._tokenize(line)
            if self._account(registers, accesses, bad):
                self._step(registers, accesses)
            return
        registers, accesses, bad, truncated = _parse_line(line, self.limits.max_access_bytes)
        if truncated:
            self._too_many_fields()
        if not self._account(registers, accesses, bad):
            return
        self.pending.append((self.lines, registers, accesses))
        names = self.pending_names
        for name, _ in registers:
            if name not in names and (len(names) < PENDING_NAMES or name in _ALWAYS_COLLECTED):
                names[name] = None
        self.pending_fields += len(registers) + len(accesses)
        self.pending_bytes += sum(len(data) for _, _, data in accesses)
        if (detect_architecture(names) is not None or len(self.pending) >= self.options.detect_lines
                or self.pending_fields >= PENDING_FIELDS or self.pending_bytes >= PENDING_BYTES):
            self._decide_arch()

    def _step(self, registers: list, accesses: list) -> None:
        step = self.steps
        segment = self.segment
        if accesses and segment is not None:
            offset = step - 1 - segment.first
            added = 0
            for kind, address, data in accesses:
                segment.add_access(offset, kind, address, data)
                added += len(data)
            self.access_bytes += added
            self.accesses += len(accesses)
            self.encoded += added + ACCESS_ITEM_BYTES * len(accesses)
        if segment is None or len(segment.pcs) >= self._segment_steps or self.encoded >= self._segment_bytes:
            if segment is not None:
                self._seal()
            segment = self.segment = SegmentBuilder(step, [], 0)
            self.encoded = 0
        mask = 0
        changed: list = []
        values = self.values
        for index, value in registers:
            if index < 0:
                self.dropped += 1
                continue
            bit = 1 << index
            if index == self.pc_index:
                if self.pc_known_from is None or value != self.pc:
                    self.pc = value
                    mask |= bit
                    if self.pc_known_from is None:
                        self.pc_known_from = step
                continue
            if self.known & bit and values[index] == value and not mask & bit:
                continue
            values[index] = value
            self.known |= bit
            if not mask & bit:
                mask |= bit
                changed.append(index)
        segment.pcs.append(self.pc)
        segment.masks.append(mask)
        if changed:
            changed.sort()
            segment.values.extend(values[index] for index in changed)
            self.encoded += 16 + 8 * len(changed)
        else:
            self.encoded += 16
        if len(segment.pcs) == 1:
            segment.checkpoint = list(values)
            segment.known = self.known
        if accesses and step == 0:
            # Recorded first among step 0's accesses (instruction 0's own come with the next line).
            for _, address, data in accesses:
                segment.add_access(0, READ, address, data)
                self.accesses += 1
                self.access_bytes += len(data)
                self.encoded += ACCESS_ITEM_BYTES + len(data)
            self.snapshot_accesses = len(accesses)
        self.steps = step + 1

    # -- segments -------------------------------------------------------------------

    def _seal(self) -> None:
        segment = self.segment
        assert segment is not None and segment.count
        number = len(self.seg_first)
        raw = segment.encode(len(self.names))
        if len(raw) > MAX_SEGMENT_BLOB_BYTES:  # the segment and line limits keep it well below
            raise ParseError(f"segment {number} would take {len(raw):,} bytes, more than a cache segment may hold")
        ref = self.writer.blob(raw)
        self.seg_first.append(segment.first)
        self.seg_steps.append(segment.count)
        self.seg_offset.append(ref.offset)
        self.seg_length.append(ref.length)
        self.seg_size.append(ref.size)
        self.checkpoints.append(array(U64, segment.checkpoint))
        self.checkpoint_known.append(segment.known)
        if self.pc_known_from is None:
            known_offset = segment.count
        else:
            known_offset = max(0, self.pc_known_from - segment.first)
        executed = segment.execution_pages(known_offset)
        for page, mask in sorted(executed.items()):
            self.exec_page.append(page)
            self.exec_seg.append(number)
            self.exec_mask.append(mask)
        accessed = segment.access_pages()
        for page, (read, write) in sorted(accessed.items()):
            self.mem_page.append(page)
            self.mem_seg.append(number)
            self.mem_read.append(read)
            self.mem_write.append(write)
        self._exec_pages_floor = max(self._exec_pages_floor, len(executed))
        self._mem_pages_floor = max(self._mem_pages_floor, len(accessed))
        if len(self.exec_page) > MAX_INDEX_ENTRIES or len(self.mem_page) > MAX_INDEX_ENTRIES:
            raise ParseError(f"the trace touches more than {MAX_INDEX_ENTRIES:,} (segment, page) pairs; "
                             "it is too large to index")
        try:
            _check_table_budget(self._table_floor())
        except ParseError as exc:
            if self.pc_known_from is not None:
                raise
            # The floor only grows, so this trace is refused either way: for its size if the pc
            # shows up later, for the missing pc if it never does. Refuse now and name both.
            raise ParseError(f"the trace never gives the program counter ({self.arch.pc}) in its first "
                             f"{self.steps:,} steps, and {exc}") from None
        self.segment = None

    def _table_floor(self) -> list:
        """A lower bound of each table size :meth:`finish` will compute, in bytes.

        Every figure is at most what :meth:`finish` measures for the same table (the
        checkpoints are padded to the final register count, which only grows, and the
        distinct pages are at least the most any one segment touched), so a trace refused
        here would also be refused by the final budget check of :meth:`finish` (the same
        ParseError).  While the program counter is still unknown, :meth:`_seal` refuses a
        trace over the budget with a message that names both the missing pc and the size.
        """
        segments = len(self.seg_first)
        executions, accesses = len(self.exec_page), len(self.mem_page)
        exec_pages, mem_pages = self._exec_pages_floor, self._mem_pages_floor
        seg_item, mask_item = self.exec_seg.itemsize, self.exec_mask.itemsize
        return [
            len(self.seg_first) * self.seg_first.itemsize,
            len(self.seg_steps) * self.seg_steps.itemsize,
            len(self.seg_offset) * self.seg_offset.itemsize,
            len(self.seg_length) * self.seg_length.itemsize,
            len(self.seg_size) * self.seg_size.itemsize,
            segments * len(self.names) * mask_item,  # checkpoints
            len(self.checkpoint_known) * self.checkpoint_known.itemsize,
            exec_pages * mask_item,  # exec_pages
            (exec_pages + 1) * mask_item,  # exec_starts
            executions * seg_item,  # exec_segs
            executions * mask_item,  # exec_masks
            mem_pages * mask_item,  # mem_pages
            (mem_pages + 1) * mask_item,  # mem_starts
            accesses * seg_item,  # mem_segs
            accesses * mask_item,  # mem_reads
            accesses * mask_item,  # mem_writes
        ]

    def stats(self) -> TraceStats:
        return TraceStats(
            lines=self.lines,
            steps=self.steps,
            blank_lines=self.blank,
            malformed_lines=self.malformed,
            bad_fields=self.bad_fields,
            overlong_lines=self.overlong,
            accesses=self.accesses,
            access_bytes=self.access_bytes,
            dropped_registers=self.dropped,
            warnings=tuple(self.warnings),
            truncated_lines=self.truncated,
        )

    def finish(self, source: dict, cancelled: Optional[Callable[[], bool]] = None) -> dict:
        if self.arch is None and self.pending:
            self._decide_arch()
        if self.segment is not None:
            self._seal()
        if self.steps == 0 or self.arch is None:
            raise ParseError("the trace holds no instruction (no line with a readable register or memory field)")
        if self.pc_known_from is None:
            raise ParseError(f"the trace never gives the program counter ({self.arch.pc})")
        count = len(self.names)
        flat = array(U64)
        for checkpoint in self.checkpoints:
            flat.extend(checkpoint)
            flat.extend([0] * (count - len(checkpoint)))
        executions = PageIndex.build(self.exec_page, self.exec_seg, (self.exec_mask,), cancelled)
        memory = PageIndex.build(self.mem_page, self.mem_seg, (self.mem_read, self.mem_write), cancelled)
        tables = {
            "seg_first": self.seg_first,
            "seg_steps": self.seg_steps,
            "seg_offset": self.seg_offset,
            "seg_length": self.seg_length,
            "seg_size": self.seg_size,
            "checkpoints": flat,
            "checkpoint_known": self.checkpoint_known,
            "exec_pages": executions.pages,
            "exec_starts": executions.starts,
            "exec_segs": executions.segs,
            "exec_masks": executions.masks[0],
            "mem_pages": memory.pages,
            "mem_starts": memory.starts,
            "mem_segs": memory.segs,
            "mem_reads": memory.masks[0],
            "mem_writes": memory.masks[1],
        }
        # The reader refuses a table over MAX_BLOB_BYTES and tables over MAX_TABLE_BYTES in all:
        # a trace that needs more is refused here, before anything else is written (and, as
        # soon as a lower bound of the tables exceeds the budget, already in _seal).
        _check_table_budget(len(values) * values.itemsize for values in tables.values())
        writer = self.writer
        arrays = {name: writer.array(values).to_json() for name, values in tables.items()}
        arch = self.arch
        toc = {
            "architecture": {
                "name": arch.name,
                "title": arch.title,
                "pointer_size": arch.pointer_size,
                "pc": arch.pc,
                "sp": arch.sp,
                "link_register": arch.link_register,
            },
            "registers": list(self.names),
            "steps": self.steps,
            "snapshot_accesses": self.snapshot_accesses,
            "pc_known_from": self.pc_known_from,
            "segments": len(self.seg_first),
            "segment_steps": self.options.segment_steps,
            "index": {
                "exec_pages": len(executions.pages),
                "exec_entries": executions.entry_count,
                "mem_pages": len(memory.pages),
                "mem_entries": memory.entry_count,
            },
            "options": {"architecture": self.options.architecture},
            "source": source,
            "stats": self.stats().to_json(),
            "arrays": arrays,
        }
        writer.finish(toc)
        return toc


def index_trace(
    source: TraceSource,
    sink: BinaryIO,
    options: Optional[IndexOptions] = None,
    progress: Optional[Callable[[int, int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """Read the trace from ``source`` and write its cache to ``sink``; returns the table of contents.

    ``progress(bytes_read, total_bytes, steps)`` and ``cancelled()`` are called every
    :data:`PROGRESS_LINES` lines or :data:`PROGRESS_BYTES` characters, whichever comes
    first (``cancelled()`` also while an overlong line is skipped); when ``cancelled()``
    returns True, :class:`Cancelled` is raised (the sink then holds an unfinished cache,
    which readers reject).  Raises :class:`ParseError` when the text holds no usable
    instruction.
    """
    options = options or IndexOptions()
    source_info = {
        "name": source.name,
        "size": source.size,
        "fingerprint": source.fingerprint(),
        "mtime_ns": source.mtime_ns,
        "compressed": source.compressed,
        "encoding": source.encoding,
    }
    builder = _Builder(CacheWriter(sink, options.level), options)
    feed = builder.feed
    line_limit = options.limits.max_line_bytes
    countdown = PROGRESS_LINES
    consumed = 0
    # A gzip file can hold long stretches that give no line (empty members, padding): the
    # reader polls cancelled() itself while it reads them, and the compressed position
    # counts here too, so a few short lines far apart are not read without a poll.
    compressed = bool(source.compressed)
    polled_at = source.position() if compressed else 0
    for text in source.lines(line_limit, cancelled):
        if text is None:
            builder.overlong_line()
            consumed += line_limit
        else:
            feed(text)
            consumed += len(text)
        countdown -= 1
        if (not countdown or consumed >= PROGRESS_BYTES
                or (compressed and not countdown % POSITION_LINES and source.position() - polled_at >= PROGRESS_BYTES)):
            countdown = PROGRESS_LINES
            consumed = 0
            if compressed:
                polled_at = source.position()
            if cancelled is not None and cancelled():
                raise Cancelled("indexing the trace was cancelled")
            if progress is not None:
                progress(source.position(), source.size, builder.steps)
    toc = builder.finish(source_info, cancelled)
    if progress is not None:
        progress(source.size, source.size, builder.steps)
    return toc
