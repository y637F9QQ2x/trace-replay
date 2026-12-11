"""Hostile and oversized input: bounded memory, no crash, only the core's own errors.

These are regression tests for resource bugs: a trace for an unlisted architecture
with more than 64 register names used to crash the indexer (``OverflowError`` from a
64-bit change mask), invented register names were remembered without limit, and the
lines held while the architecture is undecided were bounded only by their count.
"""

from __future__ import annotations

import io
import tempfile
import tracemalloc
import zlib

import pytest

from helpers import cache_bytes, fixture_text, open_text, rewrite_toc
from trace_replay.core import indexer, store
from trace_replay.core.arch import generic_architecture
from trace_replay.core.errors import CacheError
from trace_replay.core.indexer import (
    MAX_SEGMENT_BYTES,
    PENDING_BYTES,
    PENDING_FIELDS,
    PENDING_NAMES,
    SPELLING_LIMIT,
    IndexOptions,
    index_trace,
)
from trace_replay.core.source import TraceSource
from trace_replay.core.store import CacheReader, CacheWriter
from trace_replay.core.tracedb import TraceDB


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
