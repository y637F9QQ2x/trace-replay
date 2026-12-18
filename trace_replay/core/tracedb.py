"""Queries over an indexed trace: the state at any step, memory, executions and accesses.

A :class:`TraceDB` reads a cache written by :mod:`.indexer` from an open file object
(:func:`trace_replay.files.open_cache` opens one by name).  Only the table of
contents, the segment table, the register checkpoints and the two page indexes are
loaded; segments are decoded on demand and kept in a small cache bounded in bytes.

Every step is the state *before* the instruction at its program counter executes:
``registers(t)`` is that state and ``memory(t, ...)`` the memory at that point, while
``accesses(t)`` lists what the instruction of step *t* reads and writes.  Navigation
queries (:meth:`next_execution`, :meth:`prev_access`, ...) return a step number or
None and never raise for an address the trace does not touch.

* The state at step *t* is found with a binary search for the segment holding *t*
  (whose checkpoint is the full register state at its first step), then a replay of at
  most :data:`~.segment.SNAPSHOT_INTERVAL` - 1 register deltas.
* Previous/next access and execution queries search the sorted page index for the
  segments whose 64-byte lines overlap the address, then check the accesses (or
  program counters) of those segments exactly.  A search that finds nothing decodes
  every segment touching that line, so these queries take a ``cancelled()`` callback,
  polled before each segment is decoded.
"""

from __future__ import annotations

import bisect
import threading
from array import array
from collections import OrderedDict
from typing import Any, BinaryIO, Callable, Optional

from .arch import ArchSpec, architecture_by_name
from .errors import CacheError, Cancelled
from .indexer import TraceStats
from .model import INFERRED, KNOWN, Access, Density, MemorySnapshot, RegisterState
from .pageindex import PageIndex
from .parser import MAX_VALUE, READ, READ_WRITE, WRITE
from .segment import LINE_SHIFT, MAX_SEGMENT_BLOB_BYTES, PAGE_SHIFT, SegmentData, decode_segment, page_line_masks
from .store import MAX_TABLE_BYTES, U32, U64, BlobRef, CacheReader

__all__ = ("DEFAULT_CACHE_BYTES", "MAX_MEMORY_WINDOW", "MAX_SEGMENT_BLOB_BYTES", "TraceDB")

DEFAULT_CACHE_BYTES = 64 << 20
"""Decoded segments kept in memory (approximate bytes)."""
MAX_MEMORY_WINDOW = 1 << 16
"""The most bytes :meth:`TraceDB.memory` reconstructs at once."""
MAX_QUERY_LENGTH = 1 << 20
"""The longest address range an access query covers."""
MEMORY_SCAN_SEGMENTS = 512
"""Segments searched for earlier (and later) accesses before a memory window gives up."""
MIN_BLOB_BYTES = 8
"""The smallest zlib stream: every segment needs at least this much of the file."""
TOUCHED_ENTRIES = 16384
"""(segment, page) byte masks remembered by memory queries (about 10 MB at most): a byte no
instruction touches, in a 64-byte line other bytes of which are busy, would otherwise cost
a decoded segment per candidate on every query."""
PAGE_BYTES = 1 << PAGE_SHIFT
_UNSET_DIGITS = bytes([0x31] + [0x30] * 255)
"""A translation table: a flag of 0 becomes the digit 1, anything else the digit 0."""
_REGISTER_NAME_LIMIT = 64


def _checked_int(value: Any, what: str, low: int = 0, high: int = MAX_VALUE) -> int:
    if type(value) is not int or not low <= value <= high:
        raise CacheError(f"the cache {what} is invalid")
    return value


def _poll(cancelled: Optional[Callable[[], bool]]) -> None:
    """Raise :class:`Cancelled` when ``cancelled()`` says so (checked before each segment a search decodes)."""
    if cancelled is not None and cancelled():
        raise Cancelled("the search was cancelled")


def _architecture(value: Any, registers: list) -> ArchSpec:
    if not isinstance(value, dict):
        raise CacheError("the cache architecture is invalid")
    name, pc, sp = value.get("name"), value.get("pc"), value.get("sp")
    if not isinstance(name, str) or not isinstance(pc, str) or not isinstance(sp, str):
        raise CacheError("the cache architecture is invalid")
    known = architecture_by_name(name)
    if known is not None and known.name == name:
        if known.pc != pc or known.sp != sp or known.pc not in registers:
            raise CacheError("the cache architecture does not match its register table")
        return known
    title = value.get("title")
    pointer_size = value.get("pointer_size")
    link = value.get("link_register")
    if not isinstance(title, str) or pointer_size not in (4, 8) or not (link is None or isinstance(link, str)):
        raise CacheError("the cache architecture is invalid")
    if pc not in registers:
        raise CacheError("the cache register list lacks the program counter")
    return ArchSpec(name=name, title=title, pointer_size=pointer_size, pc=pc, sp=sp, registers=tuple(registers),
                    link_register=link)


class TraceDB:
    """An opened trace cache.  Thread-safe; close it (or use ``with``) when done."""

    def __init__(self, reader: CacheReader, owned: Optional[BinaryIO] = None,
                 cache_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        self._reader = reader
        self._owned = owned
        self._lock = threading.RLock()
        self._cache: OrderedDict = OrderedDict()
        self._cache_sizes: dict = {}
        """The bytes each cached segment was last counted at (its lookup tables grow after decoding)."""
        self._recent: Optional[int] = None
        """The segment :meth:`_segment` returned last."""
        self._cache_bytes = 0
        self._cache_limit = max(1, cache_bytes)
        self._touched: OrderedDict = OrderedDict()
        self._scanning = threading.local()
        """``active`` while this thread runs :meth:`_scan_segment`."""
        self.transient_decodes = 0
        """Segments decoded for a scan and dropped because the cache was full (for tests and diagnostics)."""
        self._closed = False
        """Set by :meth:`close`: a query still running then ends with :class:`Cancelled`."""
        try:
            self._load(reader)
        except MemoryError:
            # A table that passed every check can still be too large for this machine: the
            # cache is then unusable (and the trace is indexed again), not a crash.
            raise CacheError("the cache tables do not fit in memory") from None

    def _load(self, reader: CacheReader) -> None:
        """Check the table of contents and load the tables (:class:`CacheError` when anything is off)."""
        toc = reader.toc
        registers = toc.get("registers")
        if (not isinstance(registers, list) or not 0 < len(registers) <= _REGISTER_NAME_LIMIT
                or not all(isinstance(name, str) and name for name in registers)
                or len(set(registers)) != len(registers)):
            raise CacheError("the cache register list is invalid")
        self.arch = _architecture(toc.get("architecture"), registers)
        self.register_names: tuple = tuple(registers)
        self.pc_index = self.register_names.index(self.arch.pc)
        self.sp_index = self.register_names.index(self.arch.sp) if self.arch.sp in self.register_names else -1
        self.step_count = _checked_int(toc.get("steps"), "step count", 1)
        self.pc_known_from = _checked_int(toc.get("pc_known_from"), "first program counter", 0, self.step_count - 1)
        self.snapshot_accesses = _checked_int(toc.get("snapshot_accesses", 0), "first-line memory count")
        """The leading accesses of step 0 that are the memory shown on the first line (0 in a
        cache written by an earlier release, which did not record it)."""
        self.segment_count = _checked_int(toc.get("segments"), "segment count", 1, self.step_count)
        segment_steps = _checked_int(toc.get("segment_steps"), "segment size", 1, 1 << 20)
        stats = TraceStats.from_json(toc.get("stats"))
        if stats is None:
            raise CacheError("the cache statistics are invalid")
        self.stats = stats
        source = toc.get("source")
        if not isinstance(source, dict) or not isinstance(source.get("fingerprint"), str):
            raise CacheError("the cache source description is invalid")
        self.source_name = str(source.get("name", ""))
        self.source_fingerprint = source["fingerprint"]
        mtime = source.get("mtime_ns")
        self.source_mtime: Optional[int] = mtime if type(mtime) is int else None
        """The modification time (ns) of the trace file the cache was built from (None: not recorded)."""
        options = toc.get("options")
        self.forced_architecture = options.get("architecture") if isinstance(options, dict) else None
        index = toc.get("index")
        arrays = toc.get("arrays")
        if not isinstance(index, dict) or not isinstance(arrays, dict):
            raise CacheError("the cache index description is invalid")
        segments, nregs = self.segment_count, len(self.register_names)
        if segments * MIN_BLOB_BYTES > reader.data_end:
            raise CacheError("the cache names more segments than the file can hold")
        # A fixed budget, not one that grows with the file: padding between blobs must not let a
        # small crafted cache inflate hundreds of megabytes (the indexer keeps to the same limit).
        budget = [MAX_TABLE_BYTES]

        def load(name: str, typecode: str, count: int) -> array:
            if name not in arrays:
                raise CacheError(f"the cache lacks the {name} table")
            budget[0] -= count * array(typecode).itemsize
            if budget[0] < 0:
                raise CacheError(f"the cache tables are larger than the file can account for "
                                 f"(more than {MAX_TABLE_BYTES:,} bytes)")
            return reader.array(arrays[name], typecode, count, name.replace("_", " ") + " table")

        self._seg_first = load("seg_first", U64, segments)
        self._seg_steps = load("seg_steps", U32, segments)
        self._seg_offset = load("seg_offset", U64, segments)
        self._seg_length = load("seg_length", U64, segments)
        self._seg_size = load("seg_size", U32, segments)
        self._checkpoints = load("checkpoints", U64, segments * nregs)
        self._checkpoint_known = load("checkpoint_known", U64, segments)
        expected = 0
        for number in range(segments):
            # A segment holds at most the step count the writer closes segments at, and its
            # blob is never inflated past MAX_SEGMENT_BLOB_BYTES: both checked before any decoding.
            if (self._seg_first[number] != expected or self._seg_steps[number] < 1
                    or self._seg_steps[number] > segment_steps or self._seg_size[number] > MAX_SEGMENT_BLOB_BYTES):
                raise CacheError("the cache segment table is inconsistent")
            expected += self._seg_steps[number]
            reader.ref([self._seg_offset[number], self._seg_length[number], self._seg_size[number]], f"segment {number}")
            if self._checkpoint_known[number] >> nregs:
                raise CacheError("the cache checkpoint table is inconsistent")
        if expected != self.step_count:
            raise CacheError("the cache segments do not add up to the step count")
        exec_pages = _checked_int(index.get("exec_pages"), "index size")
        exec_entries = _checked_int(index.get("exec_entries"), "index size")
        mem_pages = _checked_int(index.get("mem_pages"), "index size")
        mem_entries = _checked_int(index.get("mem_entries"), "index size")
        self._executions = PageIndex(
            load("exec_pages", U64, exec_pages),
            load("exec_starts", U64, exec_pages + 1),
            load("exec_segs", U32, exec_entries),
            (load("exec_masks", U64, exec_entries),),
        )
        self._memory = PageIndex(
            load("mem_pages", U64, mem_pages),
            load("mem_starts", U64, mem_pages + 1),
            load("mem_segs", U32, mem_entries),
            (load("mem_reads", U64, mem_entries), load("mem_writes", U64, mem_entries)),
        )
        self._executions.check(segments)
        self._memory.check(segments)

    # -- opening ------------------------------------------------------------------

    @classmethod
    def from_file(cls, handle: BinaryIO, owns: bool = False, cache_bytes: int = DEFAULT_CACHE_BYTES) -> "TraceDB":
        """Read a cache from an open, seekable binary file (closed by :meth:`close` with ``owns``).

        :func:`trace_replay.files.open_cache` opens a cache file by name.
        """
        return cls(CacheReader(handle), handle if owns else None, cache_bytes)

    def close(self) -> None:
        """Release the decoded segments and the owned file.

        A query that is still running in another thread (a background search) then ends
        with :class:`Cancelled` instead of an error about the closed file.
        """
        with self._lock:
            self._closed = True
            self._cache.clear()
            self._cache_sizes.clear()
            self._recent = None
            self._cache_bytes = 0
            self._touched.clear()
            if self._owned is not None:
                self._owned.close()
                self._owned = None

    def __enter__(self) -> "TraceDB":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -- segments -------------------------------------------------------------------

    def segment_of(self, step: int) -> int:
        """The number of the segment holding ``step``."""
        return bisect.bisect_right(self._seg_first, step) - 1

    def segment_span(self, number: int) -> tuple:
        """``(first step, step count)`` of segment ``number``."""
        return self._seg_first[number], self._seg_steps[number]

    def _segment(self, number: int) -> SegmentData:
        """Segment ``number``, from the cache or decoded.

        Inside :meth:`_scan_segment` (on this thread) a segment that is not cached yet is
        cached behind all the others, so it is the first to go when room is needed.
        """
        with self._lock:
            if self._closed:
                raise Cancelled("the trace was closed")
            data = self._cache.get(number)
            cached = data is not None
            if cached:
                self._cache.move_to_end(number)
            else:
                ref = BlobRef(self._seg_offset[number], self._seg_length[number], self._seg_size[number])
                raw = self._reader.blob(ref, f"segment {number}")
                data = decode_segment(raw, number, self._seg_first[number], self._seg_steps[number],
                                      len(self.register_names), self.pc_index)
            # The segment handed out last has usually just built a lookup table: count it
            # now, so a search over many segments does not keep them all at their decoded size.
            recent, self._recent = self._recent, number
            if recent is not None and recent != number and recent in self._cache:
                self._account(recent, self._cache[recent])
            if not cached:
                self._cache[number] = data
                if getattr(self._scanning, "active", False):
                    self._cache.move_to_end(number, last=False)
            self._account(number, data)
            if number not in self._cache:
                self.transient_decodes += 1  # a scanned segment there was no room for: used once and dropped
            return data

    def _scan_segment(self, number: int) -> SegmentData:
        """Segment ``number`` for a scan that looks at many segments once.

        The scans behind a redraw (timeline markers, the memory view) must not push the
        segments being worked with out of the cache: a segment they decode is cached as the
        least recently used one, so it stays only while there is room (a scan repeated on
        the next redraw then finds the same segments cached) and is otherwise dropped after
        use, never evicting another.
        """
        scanning = self._scanning
        scanning.active = True
        try:
            return self._segment(number)
        finally:
            scanning.active = False

    def _account(self, number: int, data: SegmentData) -> None:
        """Count what segment ``number`` holds now (its lookup tables are built lazily) and evict the oldest.

        Called with the lock held; the most recently used segment is never evicted.
        """
        grown = data.nbytes - self._cache_sizes.get(number, 0)
        if not grown:
            return
        self._cache_sizes[number] = data.nbytes
        self._cache_bytes += grown
        while self._cache_bytes > self._cache_limit and len(self._cache) > 1:
            evicted, _ = self._cache.popitem(last=False)
            self._cache_bytes -= self._cache_sizes.pop(evicted, 0)

    def _locate(self, step: int) -> tuple:
        self.check_step(step)
        number = self.segment_of(step)
        data = self._segment(number)
        return data, step - data.first

    def check_step(self, step: int) -> int:
        """``step`` if it is a step of the trace (:class:`ValueError` otherwise)."""
        if type(step) is not int or not 0 <= step < self.step_count:
            raise ValueError(f"step {step!r} is outside the trace (0..{self.step_count - 1})")
        return step

    # -- registers --------------------------------------------------------------------

    def pc(self, step: int) -> Optional[int]:
        """The address of the instruction of ``step`` (None before the trace gives one)."""
        data, offset = self._locate(step)
        return data.pcs[offset] if step >= self.pc_known_from else None

    def registers(self, step: int) -> RegisterState:
        """The register state at ``step``."""
        data, offset = self._locate(step)
        nregs = len(self.register_names)
        base = data.index * nregs
        checkpoint = list(self._checkpoints[base:base + nregs])
        values, known = data.registers_at(offset, checkpoint, self._checkpoint_known[data.index])
        result: list = [value if known >> index & 1 else None for index, value in enumerate(values)]
        result[self.pc_index] = data.pcs[offset] if step >= self.pc_known_from else None
        return RegisterState(step, self.register_names, tuple(result), data.masks[offset], self.pc_index)

    def register(self, step: int, name: str) -> Optional[int]:
        """The value of register ``name`` at ``step`` (None when not known yet)."""
        return self.registers(step).value(name)

    # -- accesses ---------------------------------------------------------------------

    def accesses(self, step: int) -> tuple:
        """The memory accesses the instruction of ``step`` makes, in trace order."""
        data, offset = self._locate(step)
        start, stop = data.access_range(offset)
        return tuple(
            Access(step, data.akind[index], data.aaddr[index], data.access_data(index)) for index in range(start, stop)
        )

    def next_access(self, address: int, step: int, kinds: int = READ_WRITE, length: int = 1,
                    cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The first step after ``step`` whose instruction accesses ``length`` bytes at ``address``.

        ``kinds`` selects reads (:data:`READ`), writes (:data:`WRITE`) or both; a
        read-and-write access matches either.  ``step`` may be -1 to search from the start.
        ``cancelled()`` is polled before each segment is decoded (:class:`Cancelled`).
        """
        start = step + 1
        if not self._valid_range(address, length) or not kinds & READ_WRITE or start >= self.step_count:
            return None
        start = max(start, 0)
        first_seg = self.segment_of(start)
        end = address + length
        best: Optional[int] = None
        for page, lines in page_line_masks(address, length):
            entry, stop = self._memory.first_at_or_after(page, first_seg)
            for position in range(entry, stop):
                number = self._memory.segs[position]
                if best is not None and self._seg_first[number] > best:
                    break
                if not self._memory.mask(position, kinds) & lines:
                    continue
                _poll(cancelled)
                found = self._scan_accesses(number, page, address, end, kinds, start, None)
                if found is not None:
                    if best is None or found < best:
                        best = found
                    break
        return best

    def prev_access(self, address: int, step: int, kinds: int = READ_WRITE, length: int = 1,
                    cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The last step before ``step`` whose instruction accesses ``length`` bytes at ``address``.

        ``step`` may be the step count to search from the end; see :meth:`next_access`.
        """
        last = step - 1
        if not self._valid_range(address, length) or not kinds & READ_WRITE or last < 0:
            return None
        last = min(last, self.step_count - 1)
        last_seg = self.segment_of(last)
        end = address + length
        best: Optional[int] = None
        for page, lines in page_line_masks(address, length):
            entry, start = self._memory.last_at_or_before(page, last_seg)
            for position in range(entry, start - 1, -1):
                number = self._memory.segs[position]
                if best is not None and self._seg_first[number] + self._seg_steps[number] - 1 < best:
                    break
                if not self._memory.mask(position, kinds) & lines:
                    continue
                _poll(cancelled)
                found = self._scan_accesses(number, page, address, end, kinds, None, last)
                if found is not None:
                    if best is None or found > best:
                        best = found
                    break
        return best

    @staticmethod
    def _valid_range(address: int, length: int) -> bool:
        return (
            type(address) is int and type(length) is int and 0 <= address <= MAX_VALUE
            and 1 <= length <= MAX_QUERY_LENGTH and address + length - 1 <= MAX_VALUE
        )

    def _scan_accesses(self, number: int, page: int, address: int, end: int, kinds: int,
                       after: Optional[int], before: Optional[int]) -> Optional[int]:
        """The first (``after`` given) or last (``before`` given) matching access step in a segment."""
        data = self._segment(number)
        indices = data.accesses_on_page(page)
        astep, akind, aaddr, alen = data.astep, data.akind, data.aaddr, data.alen
        if after is not None:
            low = after - data.first
            for index in indices:
                offset = astep[index]
                if offset < low or not akind[index] & kinds:
                    continue
                start = aaddr[index]
                if start < end and start + alen[index] > address:
                    return data.first + offset
            return None
        assert before is not None
        high = before - data.first
        for index in reversed(indices):
            offset = astep[index]
            if offset > high or not akind[index] & kinds:
                continue
            start = aaddr[index]
            if start < end and start + alen[index] > address:
                return data.first + offset
        return None

    # -- executions -------------------------------------------------------------------

    def next_execution(self, address: int, step: int,
                       cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The first step after ``step`` (-1: from the start) whose instruction is at ``address``.

        ``cancelled()`` is polled before each segment is decoded (:class:`Cancelled`).
        """
        start = max(step + 1, self.pc_known_from)
        if type(address) is not int or not 0 <= address <= MAX_VALUE or start >= self.step_count:
            return None
        page, bit = address >> PAGE_SHIFT, 1 << ((address >> LINE_SHIFT) & 63)
        entry, stop = self._executions.first_at_or_after(page, self.segment_of(start))
        masks = self._executions.masks[0]
        for position in range(entry, stop):
            if not masks[position] & bit:
                continue
            _poll(cancelled)
            data = self._segment(self._executions.segs[position])
            offsets = data.pc_offsets(address)
            found = bisect.bisect_left(offsets, start - data.first)
            if found < len(offsets):
                return data.first + offsets[found]
        return None

    def prev_execution(self, address: int, step: int,
                       cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """The last step before ``step`` (the step count: from the end) whose instruction is at ``address``.

        ``cancelled()`` is polled before each segment is decoded (:class:`Cancelled`).
        """
        last = min(step - 1, self.step_count - 1)
        if type(address) is not int or not 0 <= address <= MAX_VALUE or last < self.pc_known_from:
            return None
        page, bit = address >> PAGE_SHIFT, 1 << ((address >> LINE_SHIFT) & 63)
        entry, start = self._executions.last_at_or_before(page, self.segment_of(last))
        masks = self._executions.masks[0]
        for position in range(entry, start - 1, -1):
            if not masks[position] & bit:
                continue
            _poll(cancelled)
            data = self._segment(self._executions.segs[position])
            offsets = data.pc_offsets(address)
            found = bisect.bisect_right(offsets, last - data.first) - 1
            if found >= 0 and data.first + offsets[found] >= self.pc_known_from:
                return data.first + offsets[found]
        return None

    def execution_count(self, address: int, max_segments: int = 256) -> tuple:
        """``(count, exact)``: how many steps execute the instruction at ``address``.

        At most ``max_segments`` segments are decoded; past that the count covers only
        those and ``exact`` is False.
        """
        if type(address) is not int or not 0 <= address <= MAX_VALUE:
            return 0, True
        page, bit = address >> PAGE_SHIFT, 1 << ((address >> LINE_SHIFT) & 63)
        start, stop = self._executions.span(page)
        masks = self._executions.masks[0]
        total = 0
        decoded = 0
        for position in range(start, stop):
            if masks[position] & bit:
                if decoded >= max_segments:
                    return total, False
                decoded += 1
                data = self._segment(self._executions.segs[position])
                total += sum(1 for offset in data.pc_offsets(address) if data.first + offset >= self.pc_known_from)
        return total, True

    # -- memory ---------------------------------------------------------------------------

    def memory(self, step: int, address: int, length: int, infer: bool = True,
               budget: int = MEMORY_SCAN_SEGMENTS) -> MemorySnapshot:
        """The ``length`` bytes at ``address`` as the trace shows them at ``step``.

        A byte is known when an earlier instruction read or wrote it (its content after
        that instruction is in the trace) or when the step's own instruction reads it
        without writing it.  With ``infer``, a byte not known yet whose next access is a
        read is filled from that read and marked :data:`~.model.INFERRED`.
        """
        self.check_step(step)
        if type(length) is not int or not 1 <= length <= MAX_MEMORY_WINDOW:
            raise ValueError(f"the memory window must be 1..{MAX_MEMORY_WINDOW} bytes")
        if type(address) is not int or address < 0 or address + length - 1 > MAX_VALUE:
            raise ValueError("the memory window lies outside the 64-bit address space")
        end = address + length
        values = bytearray(length)
        known = bytearray(length)
        access = bytearray(length)
        after = bytearray(length)
        written = bytearray(length)
        current_seg = self.segment_of(step)
        current = self._segment(current_seg)
        offset = step - current.first
        first, last = current.access_range(offset)
        for index in range(first, last):
            low, high = max(current.aaddr[index], address), min(current.aaddr[index] + current.alen[index], end)
            if low >= high:
                continue
            kind = current.akind[index]
            content = current.access_data(index)
            base = current.aaddr[index]
            for byte in range(low, high):
                position = byte - address
                access[position] |= kind
                if kind & WRITE:
                    written[position] = 1
                    after[position] = content[byte - base]
        missing = length
        # Step 0's leading accesses may be the memory shown on the first line, before any
        # instruction ran: those bytes are known at step 0 even where instruction 0 writes them.
        snapshot = first + (min(self.snapshot_accesses, last - first) if step == 0 else 0)
        for index in range(first, snapshot):
            missing -= self._fill(current, index, address, end, values, known, None, KNOWN)
        for index in range(snapshot, last):
            if current.akind[index] != READ:
                continue
            missing -= self._fill(current, index, address, end, values, known, written, KNOWN)
        complete = True
        pages = page_line_masks(address, length)
        if missing:
            complete, missing = self._fill_earlier(pages, current_seg, current, offset, address, end, values, known,
                                                   missing, budget)
        if missing and infer:
            settled = bytearray(known)
            for position in range(length):
                if written[position]:
                    settled[position] = 1
            unsettled = length - sum(1 for flag in settled if flag)
            if unsettled:
                complete = self._infer(pages, current_seg, current, offset, address, end, values, known, settled,
                                       unsettled, budget) and complete
        return MemorySnapshot(step, address, bytes(values), bytes(known), bytes(access), bytes(after), complete)

    def _fill_earlier(self, pages: list, current_seg: int, current: SegmentData, offset: int, address: int, end: int,
                      values: bytearray, known: bytearray, missing: int, budget: int) -> tuple:
        """Fill unknown bytes from the latest earlier accesses: ``(complete, bytes still missing)``.

        At most ``budget`` candidate segments are examined, nearest first; ``complete`` is
        False when bytes are still missing and more candidates were left unexamined.
        """
        candidates, truncated = self._candidates(pages, current_seg, True, budget)
        unknown = self._unset_by_page(pages, address, end, known)
        for scanned, number in enumerate(candidates):
            if scanned >= budget:
                return False, missing
            if self._untouched(number, unknown):
                continue
            data = current if number == current_seg else self._scan_segment(number)
            if not self._touches(number, data, unknown):
                continue
            limit = offset if number == current_seg else data.count
            filled = self._fill_latest(data, self._indices(data, pages), limit, address, end, values, known, missing)
            if filled:
                missing -= filled
                if not missing:
                    return True, 0
                unknown = self._unset_by_page(pages, address, end, known)
        return not truncated, missing

    def _candidates(self, pages: list, segment: int, backward: bool, limit: int) -> tuple:
        """``(segments, truncated)``: segments, nearest first, whose index entries overlap the lines of ``pages``.

        At most ``limit`` are taken for each page (the nearest ``limit`` overall are among
        them); ``truncated`` says that a page had more.
        """
        found: set = set()
        truncated = False
        for page, lines in pages:
            if backward:
                entry, start = self._memory.last_at_or_before(page, segment)
                positions = range(entry, start - 1, -1)
            else:
                entry, stop = self._memory.first_at_or_after(page, segment)
                positions = range(entry, stop)
            taken = 0
            for position in positions:
                if self._memory.mask(position, READ_WRITE) & lines:
                    if taken >= limit:
                        truncated = True
                        break
                    found.add(self._memory.segs[position])
                    taken += 1
        return sorted(found, reverse=backward), truncated

    @staticmethod
    def _unset_by_page(pages: list, address: int, end: int, flags: bytearray) -> dict:
        """``page -> bit mask`` (bit *i*: byte *i* of the page) of the window bytes whose flag is 0."""
        result = {}
        for page, _ in pages:
            base = page << PAGE_SHIFT
            low, high = max(base, address), min(base + PAGE_BYTES, end)
            digits = bytes(flags[low - address:high - address]).translate(_UNSET_DIGITS)[::-1]
            result[page] = int(digits, 2) << (low - base)
        return result

    def _page_touches(self, number: int, data: SegmentData, page: int) -> int:
        """The bytes of ``page`` (bit *i*: byte *i*) that any access of segment ``number`` touches; memoized."""
        key = (number, page)
        with self._lock:
            found = self._touched.get(key)
            if found is not None:
                self._touched.move_to_end(key)
                return found
        base = page << PAGE_SHIFT
        mask = 0
        for index in data.accesses_on_page(page):
            start = data.aaddr[index]
            low = max(start, base) - base
            high = min(start + data.alen[index], base + PAGE_BYTES) - base
            mask |= ((1 << (high - low)) - 1) << low
        with self._lock:
            self._touched[key] = mask
            while len(self._touched) > TOUCHED_ENTRIES:
                self._touched.popitem(last=False)
        return mask

    def _untouched(self, number: int, unset: dict) -> bool:
        """True when the memo already shows that segment ``number`` touches none of the ``unset`` bytes."""
        with self._lock:
            for page, mask in unset.items():
                if mask:
                    touched = self._touched.get((number, page))
                    if touched is None or touched & mask:
                        return False
                    self._touched.move_to_end((number, page))
        return True

    def _touches(self, number: int, data: SegmentData, unset: dict) -> bool:
        """Whether an access of segment ``number`` (decoded as ``data``) touches one of the ``unset`` bytes."""
        return any(mask and self._page_touches(number, data, page) & mask for page, mask in unset.items())

    @staticmethod
    def _indices(data: SegmentData, pages: list) -> list:
        if len(pages) == 1:
            return data.accesses_on_page(pages[0][0])
        merged: set = set()
        for page, _ in pages:
            merged.update(data.accesses_on_page(page))
        return sorted(merged)

    @classmethod
    def _fill_latest(cls, data: SegmentData, indices: list, limit: int, address: int, end: int, values: bytearray,
                     known: bytearray, missing: int) -> int:
        """Fill unknown bytes from the latest accesses before step offset ``limit``; returns how many were filled.

        ``indices`` are access indices of ``data`` in ascending order.  Steps are taken
        from the latest back.  Within one step a write wins over a read of the same byte,
        whatever their order on the line: a read-modify-write instruction logs the old
        value it read and the new value it wrote, and the memory after the instruction
        holds the new one.
        """
        filled = 0
        position = len(indices)
        while position and data.astep[indices[position - 1]] >= limit:
            position -= 1
        while position and filled < missing:
            step_offset = data.astep[indices[position - 1]]
            start = position - 1
            while start and data.astep[indices[start - 1]] == step_offset:
                start -= 1
            group = indices[start:position]
            for writes in (True, False):
                for index in reversed(group):
                    if bool(data.akind[index] & WRITE) == writes:
                        filled += cls._fill(data, index, address, end, values, known, None, KNOWN)
            position = start
        return filled

    @staticmethod
    def _fill(data: SegmentData, index: int, address: int, end: int, values: bytearray, known: bytearray,
              skip: Optional[bytearray], flag: int) -> int:
        """Copy the bytes of access ``index`` that are still unknown; returns how many were filled."""
        base = data.aaddr[index]
        low, high = max(base, address), min(base + data.alen[index], end)
        filled = 0
        if low < high:
            content = data.access_data(index)
            for byte in range(low, high):
                position = byte - address
                if known[position] or (skip is not None and skip[position]):
                    continue
                values[position] = content[byte - base]
                known[position] = flag
                filled += 1
        return filled

    def _infer(self, pages: list, current_seg: int, current: SegmentData, offset: int, address: int, end: int,
               values: bytearray, known: bytearray, settled: bytearray, unsettled: int, budget: int) -> bool:
        """Fill unsettled bytes from the first later access when it is a read (False: budget ran out)."""
        candidates, truncated = self._candidates(pages, current_seg, False, budget)
        open_bytes = self._unset_by_page(pages, address, end, settled)
        for scanned, number in enumerate(candidates):
            if scanned >= budget:
                return False
            if self._untouched(number, open_bytes):
                continue
            data = current if number == current_seg else self._scan_segment(number)
            if not self._touches(number, data, open_bytes):
                continue
            floor = offset if number == current_seg else -1
            indices = [index for index in self._indices(data, pages) if data.astep[index] > floor]
            position = 0
            while position < len(indices):
                step_offset = data.astep[indices[position]]
                group_end = position
                while group_end < len(indices) and data.astep[indices[group_end]] == step_offset:
                    group_end += 1
                group = indices[position:group_end]
                writes: set = set()
                for index in group:
                    if data.akind[index] & WRITE:
                        base = data.aaddr[index]
                        writes.update(range(max(base, address) - address, min(base + data.alen[index], end) - address))
                for index in group:
                    base = data.aaddr[index]
                    low, high = max(base, address), min(base + data.alen[index], end)
                    if low >= high:
                        continue
                    content = data.access_data(index)
                    pure_read = data.akind[index] == READ
                    for byte in range(low, high):
                        slot = byte - address
                        if settled[slot]:
                            continue
                        settled[slot] = 1
                        unsettled -= 1
                        if pure_read and slot not in writes:
                            values[slot] = content[byte - base]
                            known[slot] = INFERRED
                if not unsettled:
                    return True
                position = group_end
            open_bytes = self._unset_by_page(pages, address, end, settled)
        return not truncated

    # -- timeline -------------------------------------------------------------------------

    def _bucket(self, step: int, buckets: int) -> int:
        return min(buckets - 1, step * buckets // self.step_count)

    def _mark_segment(self, counts: list, number: int, buckets: int) -> None:
        first, count = self._seg_first[number], self._seg_steps[number]
        for bucket in range(self._bucket(first, buckets), self._bucket(first + count - 1, buckets) + 1):
            counts[bucket] += 1

    def execution_density(self, address: int, buckets: int, exact_segments: int = 64) -> Density:
        """Executions of ``address`` per timeline bucket.

        Exact when at most ``exact_segments`` segments may hold it; otherwise every bucket
        overlapping such a segment counts one (the 64-byte line is checked, not the address).
        """
        if type(buckets) is not int or buckets < 1:
            raise ValueError("the bucket count must be positive")
        counts = [0] * buckets
        if type(address) is not int or not 0 <= address <= MAX_VALUE:
            return Density(tuple(counts), True)
        page, bit = address >> PAGE_SHIFT, 1 << ((address >> LINE_SHIFT) & 63)
        start, stop = self._executions.span(page)
        masks = self._executions.masks[0]
        segments = [self._executions.segs[position] for position in range(start, stop) if masks[position] & bit]
        if len(segments) > exact_segments:
            for number in segments:
                self._mark_segment(counts, number, buckets)
            return Density(tuple(counts), False)
        for number in segments:
            data = self._scan_segment(number)
            for offset in data.pc_offsets(address):
                if data.first + offset >= self.pc_known_from:
                    counts[self._bucket(data.first + offset, buckets)] += 1
        return Density(tuple(counts), True)

    def access_density(self, address: int, length: int, kinds: int, buckets: int,
                       exact_segments: int = 64) -> Density:
        """Accesses of ``kinds`` to ``length`` bytes at ``address`` per timeline bucket (see :meth:`execution_density`)."""
        if type(buckets) is not int or buckets < 1:
            raise ValueError("the bucket count must be positive")
        counts = [0] * buckets
        if not self._valid_range(address, length) or not kinds & READ_WRITE:
            return Density(tuple(counts), True)
        pages = page_line_masks(address, length)
        segments: set = set()
        for page, lines in pages:
            start, stop = self._memory.span(page)
            for position in range(start, stop):
                if self._memory.mask(position, kinds) & lines:
                    segments.add(self._memory.segs[position])
        if len(segments) > exact_segments:
            for number in sorted(segments):
                self._mark_segment(counts, number, buckets)
            return Density(tuple(counts), False)
        end = address + length
        for number in sorted(segments):
            data = self._scan_segment(number)
            seen = set()
            for index in self._indices(data, pages):
                if not data.akind[index] & kinds:
                    continue
                base = data.aaddr[index]
                step = data.first + data.astep[index]
                if base < end and base + data.alen[index] > address and step not in seen:
                    seen.add(step)
                    counts[self._bucket(step, buckets)] += 1
        return Density(tuple(counts), True)

    def segment_pcs(self, number: int) -> list:
        """The program counters of segment ``number``'s steps (None where not known yet)."""
        data = self._segment(number)
        known = self.pc_known_from - data.first
        return [pc if offset >= known else None for offset, pc in enumerate(data.pcs)]

    def executed_pages(self) -> list:
        """``(page address, segments that execute in it)`` for every executed 4 KiB page."""
        result = []
        pages, starts = self._executions.pages, self._executions.starts
        for index in range(len(pages)):
            result.append((pages[index] << PAGE_SHIFT, starts[index + 1] - starts[index]))
        return result

    def segment_flags(self, predicate: Any) -> bytearray:
        """One flag per segment: 1 when it executes an instruction in a page ``predicate(page address)`` accepts."""
        flags = bytearray(self.segment_count)
        pages, starts, segs = self._executions.pages, self._executions.starts, self._executions.segs
        for index in range(len(pages)):
            if predicate(pages[index] << PAGE_SHIFT):
                for position in range(starts[index], starts[index + 1]):
                    flags[segs[position]] = 1
        return flags

    def sample(self, segments: int = 8, limit: int = 4096) -> tuple:
        """``(pc counts, instruction lengths)`` from up to ``segments`` segments spread over the trace.

        ``pc counts`` maps an instruction address to how often it runs in the sample;
        ``instruction lengths`` lists ``(address, length)`` where the next step's program
        counter is 1..15 bytes further (straight-line code), at most ``limit`` of them.
        """
        count = min(max(1, segments), self.segment_count)
        chosen = sorted({number * self.segment_count // count for number in range(count)})
        pcs: dict = {}
        lengths: dict = {}
        for number in chosen:
            data = self._segment(number)
            begin = max(0, self.pc_known_from - data.first)
            previous = None
            for offset in range(begin, data.count):
                pc = data.pcs[offset]
                pcs[pc] = pcs.get(pc, 0) + 1
                if previous is not None and 0 < pc - previous <= 15:
                    # The fall-through distance is the instruction length; a short taken
                    # jump lands further, so the smallest distance seen is kept.
                    distance = pc - previous
                    if previous in lengths:
                        lengths[previous] = min(lengths[previous], distance)
                    elif len(lengths) < limit:
                        lengths[previous] = distance
                previous = pc
        return pcs, sorted(lengths.items())
