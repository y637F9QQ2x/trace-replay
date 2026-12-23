"""Hostile and oversized input: bounded memory, no crash, only the core's own errors.

These are regression tests for resource bugs: a trace for an unlisted architecture
with more than 64 register names used to crash the indexer (``OverflowError`` from a
64-bit change mask), invented register names were remembered without limit, names
padded with whitespace were remembered at full length, and the lines held while the
architecture is undecided were bounded only by their count.
"""

from __future__ import annotations

import gzip
import io
import json
import struct
import tempfile
import tracemalloc
import zlib
from array import array

import pytest

from helpers import cache_bytes, fixture_text, open_text, read_toc, rewrite_toc
from trace_replay.core import indexer, store
from trace_replay.core import tracedb as tracedb_module
from trace_replay.core.arch import generic_architecture
from trace_replay.core.errors import CacheError, Cancelled, ParseError
from trace_replay.core.indexer import (
    MAX_SEGMENT_BYTES,
    MAX_SPELLING_LENGTH,
    PENDING_BYTES,
    PENDING_FIELDS,
    PENDING_NAMES,
    SPELLING_LIMIT,
    IndexOptions,
    index_trace,
)
from trace_replay.core.parser import MAX_LINE_BYTES, MAX_LINE_FIELDS, ParseLimits, parse_line
from trace_replay.core.source import TraceSource
from trace_replay.core.store import CacheReader, CacheWriter, array_to_le
from trace_replay.core.tracedb import MAX_SEGMENT_BLOB_BYTES, TraceDB
from trace_replay.files import build_cache_file, open_cache


def _builder(**options) -> "indexer._Builder":
    return indexer._Builder(CacheWriter(io.BytesIO()), IndexOptions(**options))


def _peak(text: str, **options) -> int:
    """Peak traced memory while indexing ``text`` into a file (the cache itself is not in memory).

    Memory is bounded by the segment being built (``segment_bytes``, 8 MiB by default)
    plus the small index, so inputs are compared at sizes past one segment.
    """
    source = TraceSource(io.BytesIO(text.encode("ascii")), "hostile.trace")
    with tempfile.TemporaryFile() as sink:
        tracemalloc.start()
        try:
            index_trace(source, sink, IndexOptions(**options))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return peak


# -- many registers ---------------------------------------------------------------------


@pytest.mark.parametrize("count", [70, 5000])
def test_an_unlisted_architecture_with_many_registers_keeps_64(count):
    """PowerPC-like traces (r0-r31, f0-f31, lr, ctr, ...) name more registers than a change mask holds."""
    names = [f"n{index}" for index in range(count)]
    first = ",".join(f"{name}={index:#x}" for index, name in enumerate(names))
    db = open_text(f"{first},pc=0x1000,sp=0x8000\npc=0x1004,n1=0x99\npc=0x1008\n")
    assert db.arch.name == "generic" and len(db.register_names) == 64
    assert "pc" in db.register_names and "sp" in db.register_names  # named last, kept anyway
    assert db.register_names[:3] == ("n0", "n1", "n2")
    assert db.pc(2) == 0x1008 and db.register(1, "n1") == 0x99 and db.register(0, "n61") == 61
    assert db.stats.dropped_registers == count - 62


def test_generic_architecture_limit():
    spec = generic_architecture([f"a{index}" for index in range(10)] + ["sp", "pc"], limit=4)
    assert spec.registers == ("a0", "a1", "sp", "pc")
    assert generic_architecture(["a", "b", "ip"], limit=1).registers == ("a", "ip")  # never below two
    assert generic_architecture(["pc", "a", "b"], limit=2).registers == ("pc", "a")


def test_invented_register_names_are_not_remembered_without_limit():
    builder = _builder(architecture="x86_64")
    builder.feed("rax=0x1,rip=0x10")
    for index in range(3 * SPELLING_LIMIT):
        builder.feed(f"rip=0x10,q{index}=0x1,Q{index}=0x2")
    assert len(builder.index_of) <= SPELLING_LIMIT
    assert len(builder.names) == 64
    free = 64 - 17  # x86-64 has 17 table registers: q0..q46 (each also spelled Q) fill the free slots
    assert builder.dropped == 2 * (3 * SPELLING_LIMIT - free)


def test_indexing_memory_stays_flat_with_invented_register_names():
    def text(count: int) -> str:
        return "rax=0x1,rip=0x10\n" + "".join(f"rip=0x10,q{index}=0x1\n" for index in range(count))

    small, large = _peak(text(10_000)), _peak(text(40_000))
    assert large < small + (512 << 10), (small, large)


def _gzip_peak(text: str) -> int:
    """Peak traced memory while indexing ``text`` from a gzip file into a file.

    A few kilobytes of gzip expand to megabytes of text, so only what the indexer
    keeps from line to line can grow with the number of lines.
    """
    source = TraceSource(io.BytesIO(gzip.compress(text.encode("ascii"))), "hostile.trace.gz")
    with tempfile.TemporaryFile() as sink:
        tracemalloc.start()
        try:
            index_trace(source, sink, IndexOptions())
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    return peak


def test_whitespace_padded_spellings_are_read_but_not_remembered_at_full_length():
    """Every new spelling of a register used to be remembered for the fast path, padding included."""
    builder = _builder(architecture="x86_64")
    builder.feed("rax=0x1,rip=0x10")
    tab = "\t"
    for index in range(64):
        spaces = " " * (4096 + index)
        tabs = tab * (4096 + index)
        builder.feed(f"rip=0x10,{spaces}rax={index:#x},rbx{tabs}=0x2")
    assert max(len(key) for key in builder.index_of) <= MAX_SPELLING_LENGTH
    assert builder.values[builder.index_of["rax"]] == 63
    assert builder.values[builder.index_of["rbx"]] == 2
    assert builder.dropped == 0 and builder.bad_fields == 0 and builder.steps == 65
    builder.feed("rip=0x10, rax=0x7")
    assert " rax" in builder.index_of  # a short spelling keeps its fast path
    assert builder.values[builder.index_of["rax"]] == 7


def test_indexing_memory_stays_flat_with_whitespace_padded_names():
    """A gzip trace of names padded with a megabyte of spaces each used to keep every padded spelling."""
    def text(count: int) -> str:
        return "rax=0x1,rip=0x10\n" + "".join(
            "rip=0x10," + " " * ((1 << 20) + index) + "rax=0x1\n" for index in range(count)
        )

    small, large = _gzip_peak(text(4)), _gzip_peak(text(32))
    assert large < small + (2 << 20), (small, large)


# -- the undecided architecture ---------------------------------------------------------------


def test_the_architecture_is_decided_once_the_held_fields_pass_the_budget():
    builder = _builder()
    line = "pc=0x10," + ",".join(f"mr={index:#x}:00" for index in range(1000))
    lines = 0
    while builder.arch is None:
        builder.feed(line)
        lines += 1
    assert lines == -(-PENDING_FIELDS // 1001) < builder.options.detect_lines
    assert builder.pending == [] and builder.pending_fields == 0 and builder.arch.name == "generic"


def test_the_architecture_is_decided_once_the_held_bytes_pass_the_budget():
    builder = _builder()
    line = "pc=0x10,mr=0x1000:" + "ab" * (1 << 20)
    lines = 0
    while builder.arch is None:
        builder.feed(line)
        lines += 1
    assert lines == PENDING_BYTES >> 20 and builder.pending_bytes == 0


def test_detection_names_are_capped_but_the_program_counter_always_counts():
    builder = _builder()
    builder.feed(",".join(f"z{index}=0x1" for index in range(PENDING_NAMES + 10)) + ",ip=0x40")
    assert builder.arch is None and len(builder.pending_names) == PENDING_NAMES + 1 and "ip" in builder.pending_names
    builder.feed("ip=0x44")
    builder.finish({})
    assert builder.arch.pc == "ip" and builder.steps == 2


def test_an_undecided_architecture_holds_bounded_memory():
    line = "pc=0x10," + ",".join(f"mr={index:#x}:00" for index in range(2000)) + "\n"
    small = _peak(line * 30, segment_bytes=256 << 10)
    large = _peak(line * 120, segment_bytes=256 << 10)
    assert large < small * 1.25 + (1 << 20), (small, large)


def test_one_undecided_line_with_twenty_thousand_names():
    """Collecting names used to scan a list per name: 20,000 names on one line took seconds."""
    builder = _builder()
    builder.feed("pc=0x10," + ",".join(f"n{index}=0x1" for index in range(20_000)))
    builder.finish({})
    assert builder.arch.name == "generic" and len(builder.names) == 64


# -- segments and caches ----------------------------------------------------------------------


def test_segments_close_by_encoded_size_including_access_records():
    tiny = ",".join(f"mr={0x1000 + index:#x}:00" for index in range(100))  # 100 one-byte accesses per line
    text = "eax=0x0,eip=0x10\n" + "".join(f"eip={0x10 + step:#x},{tiny}\n" for step in range(40))
    db = open_text(text, segment_bytes=4096)
    # each line adds 100 x (17 + 1) encoded bytes: a segment closes after its third line
    assert [db.segment_span(number)[1] for number in range(db.segment_count)][:3] == [3, 3, 3]
    assert sum(db.segment_span(number)[1] for number in range(db.segment_count)) == 41
    assert db.next_access(0x1000 + 99, 20, 1) == 21
    with pytest.raises(ValueError):
        IndexOptions(segment_bytes=MAX_SEGMENT_BYTES + 1)
    IndexOptions(segment_bytes=MAX_SEGMENT_BYTES)


def test_a_table_is_size_checked_before_it_is_decompressed(monkeypatch):
    sink = io.BytesIO()
    writer = CacheWriter(sink)
    bomb = writer.blob(bytes(32 << 20))  # 32 MiB of zeros in a few dozen kilobytes
    writer.finish({"table": bomb.to_json()})
    reader = CacheReader(io.BytesIO(sink.getvalue()))
    calls = []
    monkeypatch.setattr(store, "_inflate", lambda *args: calls.append(args))
    with pytest.raises(CacheError, match="entries instead of 4"):
        reader.array(reader.toc["table"], store.U64, 4, "table")
    assert calls == []


def _padded_cache(segments: int, padding: int, mutate) -> bytes:
    """A cache for a 64-register trace whose table of contents claims ``segments`` one-step segments.

    The segment tables point at zero blobs of the right size and ``padding`` zero bytes
    follow them, so the file is a few megabytes: zero padding between blobs used to raise
    the reader's table budget with the file size.
    """
    names = ",".join(f"n{index}=0x{index:x}" for index in range(62))
    raw = cache_bytes(f"{names},pc=0x1000,sp=0x8000\npc=0x1004\npc=0x1008\n")
    toc, offset = read_toc(raw)
    assert len(toc["registers"]) == 64
    # A consistent segment table: one step each, every segment an empty blob at the file's start.
    tables = {
        "seg_first": array(store.U64, range(segments)),
        "seg_steps": array(store.U32, [1]) * segments,
        "seg_offset": array(store.U64, [16]) * segments,
        "seg_length": array(store.U64, [8]) * segments,
        "seg_size": array(store.U32, [0]) * segments,
        "checkpoint_known": array(store.U64, [0]) * segments,
    }
    if segments <= 4096:  # the checkpoint table (64 registers per segment) is built only when it is small
        tables["checkpoints"] = array(store.U64, [0]) * (64 * segments)
    data = raw[:offset]
    for name, values in tables.items():
        raw_table = array_to_le(values)
        packed_table = zlib.compress(raw_table, 9)
        toc["arrays"][name] = [len(data), len(packed_table), len(raw_table)]
        data += packed_table
    data += bytes(padding)
    toc.update(segments=segments, steps=segments, segment_steps=1, pc_known_from=0)
    wide_ref = toc["arrays"]["checkpoint_known"]
    mutate(toc, wide_ref)
    packed = zlib.compress(json.dumps(toc).encode("utf-8"))
    return data + packed + struct.pack("<8sQII", b"TRRTOC01", len(data), len(packed), zlib.crc32(packed))


def test_a_small_padded_cache_cannot_inflate_a_huge_table(monkeypatch):
    """A 5 MB cache of 614,400 one-step segments claimed a 300 MiB checkpoint table, and the reader
    inflated it (1 GiB from 17 MB), before the cache was even compared with its trace."""
    segments = 614_400
    inflated = []
    original = store._inflate
    monkeypatch.setattr(store, "_inflate", lambda packed, size, what: inflated.append(size) or original(packed, size, what))

    def checkpoints(toc, wide_ref):
        toc["arrays"]["checkpoints"] = [wide_ref[0], wide_ref[1], segments * 64 * 8]  # 314,572,800 bytes

    raw = _padded_cache(segments, 6 << 20, checkpoints)
    assert len(raw) < 12 << 20
    with pytest.raises(CacheError, match="implausible size"):
        TraceDB.from_file(io.BytesIO(raw))
    assert inflated and max(inflated) <= store.MAX_BLOB_BYTES and sum(inflated) < 64 << 20
    assert store.MAX_BLOB_BYTES == 256 << 20


def test_the_tables_of_a_cache_have_a_fixed_budget_whatever_the_padding(monkeypatch):
    """8 MiB of padding used to allow 64 MiB + 64 x 8 MiB of tables: the budget is MAX_TABLE_BYTES, refused first."""
    inflated = []
    original = store._inflate
    monkeypatch.setattr(store, "_inflate", lambda packed, size, what: inflated.append(size) or original(packed, size, what))

    def huge_index(toc, wide_ref):
        toc["index"]["exec_entries"] = (530 << 20) // 4  # a 530 MiB table of segment numbers

    raw = _padded_cache(1024, 8 << 20, huge_index)
    assert 64 + 64 * (len(raw) >> 20) > 530  # what the old budget allowed for this file
    with pytest.raises(CacheError, match="larger than the file can account for"):
        TraceDB.from_file(io.BytesIO(raw))
    assert max(inflated) <= 8 * 64 * 1024  # only the small segment and checkpoint tables were read


def test_tables_too_large_for_a_cache_are_refused_while_indexing(tmp_path, monkeypatch):
    """The indexer stops with its own ParseError, not the writer's ValueError, and leaves no cache behind."""
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", 64)
    trace = tmp_path / "wide.trace"
    trace.write_text("eax=0x0,eip=0x10\n" + "".join(f"eip={0x10 + i:#x}\n" for i in range(1, 30)), encoding="ascii")
    cache = tmp_path / "wide.trcache"
    with pytest.raises(ParseError, match="too large to index"):
        build_cache_file(str(trace), str(cache), IndexOptions(segment_steps=1))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["wide.trace"]
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", store.MAX_TABLE_BYTES)
    monkeypatch.setattr(indexer, "MAX_BLOB_BYTES", 100)
    with pytest.raises(ParseError, match="too large to index"):
        build_cache_file(str(trace), str(cache), IndexOptions(segment_steps=1))


def test_tables_over_budget_are_refused_as_soon_as_a_segment_shows_it(monkeypatch):
    """The byte budget is checked while segments are sealed, not only at the end of the pass:
    the refusal comes from _seal, with the same message, long before the last line is read."""
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", 2048)
    sealed = []
    original = indexer._Builder._seal
    monkeypatch.setattr(indexer._Builder, "_seal", lambda self: sealed.append(1) or original(self))
    finished = []
    original_finish = indexer._Builder.finish
    monkeypatch.setattr(indexer._Builder, "finish",
                        lambda self, *args, **kwargs: finished.append(1) or original_finish(self, *args, **kwargs))
    text = "eax=0x0,eip=0x10\n" + "".join(f"eip={0x1000 * i:#x},mw={0x2000 * i:#x}:00\n" for i in range(1, 2000))
    with pytest.raises(ParseError, match="too large to index: its index tables would take more than a cache may hold"):
        open_text(text, segment_steps=1)
    assert finished == []  # refused during the pass
    assert 0 < len(sealed) < 200
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", store.MAX_TABLE_BYTES)
    monkeypatch.setattr(indexer, "MAX_BLOB_BYTES", 256)
    sealed.clear()
    with pytest.raises(ParseError, match="too large to index"):
        open_text(text, segment_steps=1)
    assert finished == [] and 0 < len(sealed) < 200


def test_a_trace_without_a_program_counter_is_refused_for_that_whatever_its_size(monkeypatch):
    """The early budget check in _seal ran before finish() asked for the program counter, so a large
    trace that never gives it was refused as 'too large to index' instead of for the missing pc."""
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", 2048)
    text = "".join(f"eax={i:#x},mw={0x1000 * i:#x}:00\n" for i in range(1, 400))
    with pytest.raises(ParseError, match="never gives the program counter"):
        open_text(text, segment_steps=1, architecture="x86")
    with_pc = "eax=0x0,eip=0x10\n" + text
    with pytest.raises(ParseError, match="too large to index"):  # the budget still holds once the pc is known
        open_text(with_pc, segment_steps=1, architecture="x86")


def test_a_trace_without_a_program_counter_over_the_budget_is_refused_early(monkeypatch):
    """Round-2 regression: while the pc was unknown _seal skipped the budget check, so a no-pc trace
    over the budget was read in full (every segment sealed and written) before finish() refused it."""
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", 2048)
    sealed = []
    original = indexer._Builder._seal
    monkeypatch.setattr(indexer._Builder, "_seal", lambda self: sealed.append(1) or original(self))
    finished = []
    original_finish = indexer._Builder.finish
    monkeypatch.setattr(indexer._Builder, "finish",
                        lambda self, *args, **kwargs: finished.append(1) or original_finish(self, *args, **kwargs))
    text = "".join(f"eax={i:#x},mw={0x2000 * i:#x}:00\n" for i in range(1, 2000))
    with pytest.raises(ParseError, match=r"never gives the program counter \(eip\) in its first .* steps, "
                                         r"and the trace is too large to index"):
        open_text(text, segment_steps=1, architecture="x86")
    assert finished == []  # refused during the pass
    assert 0 < len(sealed) < 200
    # A pc that shows up only after the budget is exceeded does not save the trace: it is refused just as early.
    sealed.clear()
    with pytest.raises(ParseError, match="never gives the program counter .* too large to index"):
        open_text(text + "eip=0x10\n", segment_steps=1, architecture="x86")
    assert finished == [] and 0 < len(sealed) < 200
    # A small trace without a pc is still refused in finish() with the plain message.
    monkeypatch.setattr(indexer, "MAX_TABLE_BYTES", store.MAX_TABLE_BYTES)
    with pytest.raises(ParseError, match=r"never gives the program counter \(eip\)$"):
        open_text("eax=0x1\neax=0x2\n", segment_steps=1, architecture="x86")
    assert finished == [1]


@pytest.mark.parametrize("name", ["x86_frame.trace", "x64_wtf.trace", "aarch64_frida.trace", "arm_thumb.trace",
                                  "x86_damaged.trace"])
@pytest.mark.parametrize("segment_steps", [1, 3, 64])
def test_the_early_table_estimate_never_exceeds_what_finish_measures(monkeypatch, name, segment_steps):
    """The running estimate is a lower bound of every table finish() writes, so no trace that
    finish() accepts is ever refused earlier."""
    calls = []
    original = indexer._check_table_budget
    monkeypatch.setattr(indexer, "_check_table_budget", lambda sizes: calls.append(list(sizes)) or original(calls[-1]))
    open_text(fixture_text(name), segment_steps=segment_steps)
    assert len(calls) >= 2
    *floors, actual = calls
    for floor in floors:
        assert len(floor) == len(actual)
        assert all(low <= high for low, high in zip(floor, actual)), (floor, actual)
    assert sum(floors[-1]) <= sum(actual)


def test_the_early_table_estimate_counts_every_table(monkeypatch):
    """Registers named after the first segment widen the checkpoints of earlier segments too."""
    calls = []
    original = indexer._check_table_budget
    monkeypatch.setattr(indexer, "_check_table_budget", lambda sizes: calls.append(list(sizes)) or original(calls[-1]))
    text = ("eax=0x0,eip=0x10,mr=0x1000:00\n" + "eip=0x11,mw=0x3000:01\n" + "eip=0x2000,ebx=0x1\n"
            + "eip=0x2001,custom7=0x5,mr=0x5000:02\n")
    open_text(text, segment_steps=1)
    *floors, actual = calls
    assert len(actual) == 16
    for floor in floors:
        assert all(low <= high for low, high in zip(floor, actual))
    assert floors[-1][7] >= 8 and floors[-1][11] >= 8  # at least one distinct page of each kind


def test_a_table_of_contents_cannot_claim_more_than_the_file_holds():
    raw = cache_bytes(fixture_text("x86_frame.trace"), segment_steps=5)

    def many_segments(toc: dict) -> None:
        toc["segments"] = toc["steps"] = 1 << 40

    def huge_index(toc: dict) -> None:
        toc["index"]["mem_entries"] = 1 << 40

    with pytest.raises(CacheError, match="more segments than the file can hold"):
        TraceDB.from_file(io.BytesIO(rewrite_toc(raw, many_segments)))
    with pytest.raises(CacheError, match="larger than the file can account for"):
        TraceDB.from_file(io.BytesIO(rewrite_toc(raw, huge_index)))


def test_the_writer_limits_keep_every_segment_under_the_reader_limit():
    """The largest segment: segment_bytes of data, plus one line of minimal 'mr=0:00,' fields
    (8 characters for a 17-byte record and one data byte), plus a little for the header."""
    assert MAX_SEGMENT_BYTES + MAX_LINE_BYTES * 18 // 8 + 4096 <= MAX_SEGMENT_BLOB_BYTES


def _with_seg_size(raw: bytes, number: int, size: int) -> bytes:
    """The cache with segment ``number``'s recorded decoded size changed: a new seg_size table is
    written where the table of contents was, followed by the changed table of contents."""
    sizes = array(store.U32, TraceDB.from_file(io.BytesIO(raw))._seg_size)
    sizes[number] = size
    toc, offset = read_toc(raw)
    table = array_to_le(sizes)
    packed_table = zlib.compress(table)
    toc["arrays"]["seg_size"] = [offset, len(packed_table), len(table)]
    data = raw[:offset] + packed_table
    packed_toc = zlib.compress(json.dumps(toc).encode("utf-8"))
    return data + packed_toc + struct.pack("<8sQII", b"TRRTOC01", len(data), len(packed_toc), zlib.crc32(packed_toc))


def test_oversized_cache_segments_are_refused_before_anything_is_inflated(monkeypatch):
    raw = cache_bytes(fixture_text("x86_frame.trace"), segment_steps=5)
    assert TraceDB.from_file(io.BytesIO(_with_seg_size(raw, 2, TraceDB.from_file(io.BytesIO(raw))._seg_size[2])))
    decoded = []
    monkeypatch.setattr(tracedb_module, "decode_segment", lambda *args: decoded.append(args))

    def fewer_steps(toc: dict) -> None:
        toc["segment_steps"] = 4  # the segments hold 5 steps

    with pytest.raises(CacheError, match="segment table is inconsistent"):
        TraceDB.from_file(io.BytesIO(rewrite_toc(raw, fewer_steps)))
    for bad in (0, 1 << 21, "5", None):
        with pytest.raises(CacheError):
            TraceDB.from_file(io.BytesIO(rewrite_toc(raw, lambda toc: toc.update(segment_steps=bad))))
    with pytest.raises(CacheError, match="segment table is inconsistent"):
        TraceDB.from_file(io.BytesIO(_with_seg_size(raw, 2, MAX_SEGMENT_BLOB_BYTES + 1)))
    assert decoded == []


def test_a_segment_over_the_blob_limit_is_never_written(monkeypatch):
    monkeypatch.setattr(indexer, "MAX_SEGMENT_BLOB_BYTES", 200)
    with pytest.raises(ParseError, match="more than a cache segment may hold"):
        open_text("eax=0x0,eip=0x10\n" + "".join(f"eip={0x10 + i:#x},mw=0x1000:{'00' * 32}\n" for i in range(1, 20)))


def test_a_trace_with_too_many_index_entries_is_refused(tmp_path, monkeypatch):
    """Each (segment, page) pair costs memory until the end: past the limit the trace is refused with ParseError."""
    monkeypatch.setattr(indexer, "MAX_INDEX_ENTRIES", 50)
    trace = tmp_path / "pages.trace"
    trace.write_bytes(("eax=0x0,eip=0x10\n" + "".join(
        f"eip={0x10 + i:#x},mw={0x1000 * i:#x}:00\n" for i in range(1, 101))).encode("ascii"))
    cache = tmp_path / "pages.trcache"
    with pytest.raises(ParseError, match="more than 50 \\(segment, page\\) pairs"):
        build_cache_file(str(trace), str(cache))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pages.trace"]  # no cache, no partial file
    monkeypatch.setattr(indexer, "MAX_INDEX_ENTRIES", 100)
    build_cache_file(str(trace), str(cache))  # exactly at the limit
    with open_cache(str(cache)) as db:
        assert db.step_count == 101


# -- long lines -------------------------------------------------------------------------------


def test_one_huge_line_is_read_up_to_the_field_limit():
    """A whole-line split of 8 MiB of 'ab,' built 2.8 million strings and held the interpreter for seconds."""
    builder = _builder(architecture="x86_64")
    line = "rip=0x10," + "ab," * ((8 << 20) // 3)
    tracemalloc.start()
    try:
        registers, accesses, bad = builder._tokenize(line)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # the program counter and 65,535 junk fields are read; the rest of the line counts as one bad field
    assert len(registers) == 1 and accesses == [] and bad == MAX_LINE_FIELDS
    assert peak < 4 * len(line), peak
    assert any(f"more than {MAX_LINE_FIELDS} fields" in warning for warning in builder.warnings)
    reference = parse_line(line)
    assert (len(reference[0]), reference[1], reference[2]) == (1, [], bad)
    undecided = _builder()
    undecided.feed(line)
    assert any(f"more than {MAX_LINE_FIELDS} fields" in warning for warning in undecided.warnings)


def test_a_line_of_empty_fields_is_scanned_up_to_a_bound(monkeypatch):
    """Empty fields did not count towards MAX_LINE_FIELDS: a 64 MiB line of commas was walked one
    empty field at a time (seconds per line, with no cancellation poll)."""
    from trace_replay.core import parser
    from trace_replay.core.parser import MAX_LINE_SCAN, SPLIT_WINDOW

    scanned = [0]
    original = parser._field_iterator

    def counting(line):
        for field in original(line):
            scanned[0] += 1
            yield field

    monkeypatch.setattr(parser, "_field_iterator", counting)
    for filler in (",", ", ", ",\t,"):
        line = "rip=0x10," + filler * (4 * MAX_LINE_SCAN) + "rax=0x1"
        assert len(line) > SPLIT_WINDOW
        scanned[0] = 0
        registers, accesses, bad = parse_line(line)
        assert registers == [("rip", 0x10)] and accesses == [] and bad == 1  # the rest of the line counts as one
        assert scanned[0] <= MAX_LINE_SCAN + 1, scanned[0]
        scanned[0] = 0
        builder = _builder(architecture="x86_64")
        fast_registers, fast_accesses, fast_bad = builder._tokenize(line)
        assert len(fast_registers) == 1 and fast_bad == 1 and scanned[0] <= MAX_LINE_SCAN + 1
        assert any("fields, the rest skipped" in warning for warning in builder.warnings)
    assert MAX_LINE_SCAN == 4 * MAX_LINE_FIELDS
    sparse = ",".join(["rax=0x1"] + [""] * 1000) * 50  # empty fields between real ones are still read
    assert len(parse_line(sparse)[0]) == 50 and parse_line(sparse)[2] == 0


def test_cancellation_is_polled_between_long_lines(monkeypatch):
    long_line = "rip=0x10," + "ab," * ((8 << 20) // 3)
    data = ("rax=0x1,rip=0x10\n" + (long_line + "\n") * 3).encode("ascii")
    polls = []

    def never() -> bool:
        polls.append(1)
        return False

    index_trace(TraceSource(io.BytesIO(data), "long.trace"), io.BytesIO(), IndexOptions(), None, never)
    # once per PROGRESS_BYTES (4 MiB) at most a line later: here after each 8 MiB line, not once per 16,384 lines
    assert len(polls) >= len(data) // (8 << 20) == 3
    fed = []
    original = indexer._Builder.feed

    def counting(self, text):
        fed.append(len(text))
        return original(self, text)

    monkeypatch.setattr(indexer._Builder, "feed", counting)
    with pytest.raises(Cancelled):
        index_trace(TraceSource(io.BytesIO(data), "long.trace"), io.BytesIO(), IndexOptions(), None, lambda: True)
    assert len(fed) == 2  # the short line and the first long one: cancelled long before the end


def test_skipping_a_line_without_an_end_can_be_cancelled():
    """20 MiB without a line break, 1 MiB allowed: the skip loop itself polls cancelled()."""
    source = TraceSource(io.BytesIO(b"x" * (20 << 20)), "endless.trace")
    calls = []

    def cancelled() -> bool:
        calls.append(1)
        return True

    options = IndexOptions(limits=ParseLimits(max_line_bytes=1 << 20))
    with pytest.raises(Cancelled):
        index_trace(source, io.BytesIO(), options, None, cancelled)
    assert calls == [1] and source.position() < 2 << 20


def test_a_corrupt_segment_inside_a_valid_cache_is_a_cache_error():
    raw = bytearray(cache_bytes(fixture_text("x86_frame.trace"), segment_steps=5))
    db = TraceDB.from_file(io.BytesIO(bytes(raw)))
    start = db._seg_offset[3]
    raw[start:start + db._seg_length[3]] = zlib.compress(b"\x00" * db._seg_size[3])[:db._seg_length[3]].ljust(
        db._seg_length[3], b"\x00")
    damaged = TraceDB.from_file(io.BytesIO(bytes(raw)))
    with pytest.raises(CacheError):
        damaged.registers(16)
    assert damaged.registers(0).pc == 0x401000  # other segments still answer
