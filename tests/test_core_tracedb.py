"""TraceDB queries: compared with a brute-force reference, plus the cache checks on opening."""

from __future__ import annotations

import io
import random

import pytest

import tracegen
from helpers import cache_bytes, fixture_text, open_fixture, open_text, rewrite_toc
from trace_replay.core.errors import CacheError, Cancelled
from trace_replay.core.model import INFERRED, KNOWN, UNKNOWN
from trace_replay.core.parser import READ, READ_WRITE, WRITE
from trace_replay.core import tracedb as tracedb_module
from trace_replay.core.tracedb import MAX_MEMORY_WINDOW, TraceDB


def _compare(arch: str, seed: int, segment_steps: int, steps: int = 300, **generate) -> None:
    generated = tracegen.generate(arch, steps, seed, **generate)
    reference = tracegen.Reference(generated.text, generated.arch)
    db = open_text(generated.text, segment_steps=segment_steps, cache_size=1 << 16)
    assert db.step_count == reference.steps
    rng = random.Random(seed * 31 + segment_steps)
    for step in range(db.step_count):
        state = db.registers(step)
        assert state.pc == reference.pcs[step]
        for name, value in reference.states[step].items():
            assert state.value(name) == value, (step, name)
        assert set(state.changed_names()) == reference.changed[step]
        assert [(a.kind, a.address, a.data) for a in db.accesses(step)] == reference.accesses[step]
    touched = sorted({point for accesses in reference.accesses for _, start, data in accesses
                      for point in (start, start + len(data) - 1, start + len(data))})
    for _ in range(250):
        address = rng.choice(touched) + rng.choice((0, 0, 1, -1, 3))
        step = rng.randrange(-1, db.step_count + 1)
        kinds = rng.choice((READ, WRITE, READ_WRITE))
        length = rng.choice((1, 1, 2, 8, 64))
        assert db.next_access(address, step, kinds, length) == reference.next_access(address, step, kinds, length)
        assert db.prev_access(address, step, kinds, length) == reference.prev_access(address, step, kinds, length)
    pcs = sorted({pc for pc in reference.pcs if pc is not None})
    for _ in range(150):
        address, step = rng.choice(pcs), rng.randrange(-1, db.step_count + 1)
        assert db.next_execution(address, step) == reference.next_execution(address, step)
        assert db.prev_execution(address, step) == reference.prev_execution(address, step)
    for _ in range(40):
        step = rng.randrange(db.step_count)
        address = max(0, rng.choice(touched) - rng.randrange(0, 16))
        length = rng.choice((1, 16, 64, 256))
        snapshot = db.memory(step, address, length)
        values, states = reference.memory(step, address, length)
        assert list(snapshot.known) == states, (step, hex(address), length)
        assert [snapshot.data[i] if states[i] else 0 for i in range(length)] == [
            values[i] if states[i] else 0 for i in range(length)]
        assert snapshot.complete


@pytest.mark.parametrize("arch", ["x86", "x86_64", "arm", "aarch64"])
@pytest.mark.parametrize("segment_steps", [1, 3, 64, 4096])
def test_queries_match_the_reference(arch, segment_steps):
    _compare(arch, 11, segment_steps)


@pytest.mark.parametrize("seed", [2, 3])
def test_queries_match_the_reference_with_noise_and_upper_case(seed):
    _compare("x86_64", seed, 7, noise=True, upper_data=True)


# -- the hand-written fixtures --------------------------------------------------------


def test_x86_frame_fixture():
    db = open_fixture("x86_frame.trace", segment_steps=5)
    assert db.arch.name == "x86" and db.step_count == 21 and db.segment_count == 5
    assert db.pc(0) == 0x401000 and db.pc(7) == 0x401030 and db.pc(18) == 0x77001234
    assert db.register(11, "eax") == 0x7D0
    assert db.registers(11).changed_names() == ("eax", "eip")
    assert db.register(16, "ecx") == 0x2A
    assert db.next_access(0x19FF6C, -1, WRITE) == 3
    assert db.prev_access(0x19FF6C, db.step_count, READ) == 15
    assert db.next_access(0x19FF6C, 3, READ_WRITE) == 15
    assert db.next_execution(0x401000, -1) == 0 and db.next_execution(0x401000, 0) is None
    snapshot = db.memory(15, 0x19FF68, 8)
    assert snapshot.data == bytes.fromhex("d00700002a000000")
    assert list(snapshot.known) == [KNOWN] * 8
    assert list(snapshot.access) == [0] * 4 + [READ] * 4
    before = db.memory(14, 0x19FF68, 4)
    assert list(before.known) == [UNKNOWN] * 4  # first written by this very step
    assert list(before.access) == [WRITE] * 4 and before.after == bytes.fromhex("d0070000")
    assert snapshot.value(0, 4) == 0x7D0 and snapshot.byte(4) == 0x2A
    assert before.byte(0) is None and before.value(0, 4) is None
    assert snapshot.value(6, 4) is None and snapshot.value(-1, 1) is None
    ret = db.memory(6, 0x19FF60, 4)
    assert list(ret.known) == [UNKNOWN] * 4 and list(ret.access) == [WRITE] * 4
    global_read = db.memory(0, 0x404000, 4)
    assert list(global_read.known) == [INFERRED] * 4 and global_read.data == bytes.fromhex("e8030000")
    assert list(db.memory(0, 0x404000, 4, infer=False).known) == [UNKNOWN] * 4


def test_x64_wtf_fixture():
    db = open_fixture("x64_wtf.trace", segment_steps=3)
    assert db.arch.name == "x86_64" and db.step_count == 13
    assert [db.next_execution(0x140001010, step) for step in (-1, 4, 5, 6)] == [4, 5, 6, None]
    assert db.prev_execution(0x140001010, 13) == 6
    assert db.register(9, "rax") == 0x1122334455667788
    assert db.stats.bad_fields == 0 and db.stats.blank_lines == 0
    middle = db.memory(5, 0x14FF10, 3)
    assert list(middle.known) == [KNOWN, UNKNOWN, UNKNOWN]
    assert list(middle.access) == [0, WRITE, 0] and middle.after[1] == 0
    assert list(db.memory(7, 0x14FF10, 3).known) == [KNOWN] * 3
    assert db.execution_count(0x140001010) == (3, True)
    assert db.execution_count(0x140001010, max_segments=1) == (0, False)  # segment 0 shares the 64-byte line
    assert db.execution_count(0x140001010, max_segments=2) == (2, False)
    assert db.execution_count(-1) == (0, True)


def test_arm_and_aarch64_fixtures():
    arm = open_fixture("arm_thumb.trace")
    assert arm.arch.name == "arm" and arm.step_count == 9
    assert arm.register(3, "lr") == 0x10409 and arm.registers(3).changed_names() == ("lr", "pc")
    assert arm.register(2, "cpsr") == 0x20000030
    assert arm.next_access(0x20004, -1, READ) == 6
    a64 = open_fixture("aarch64_frida.trace")
    assert a64.arch.name == "aarch64" and a64.step_count == 10
    assert a64.register(8, "fp") == 0x7FFFFFF100  # written as x29 in the trace
    assert a64.register(8, "lr") == 0x7F80012340
    assert set(a64.registers(8).changed_names()) == {"fp", "lr", "sp", "pc"}
    assert a64.memory(7, 0x420008, 8).data == bytes.fromhex("efbeaddeefbeadde")


# -- query arguments ----------------------------------------------------------------------


def test_steps_are_checked():
    db = open_fixture("x86_frame.trace")
    for bad in (-1, 21, 1.5, "1", True):
        with pytest.raises(ValueError):
            db.registers(bad)
    assert db.check_step(20) == 20


def test_queries_with_odd_arguments_return_none():
    db = open_fixture("x86_frame.trace")
    assert db.next_access(-1, 0) is None
    assert db.next_access(1 << 64, 0) is None
    assert db.next_access(0x19FF6C, 0, 0) is None
    assert db.next_access(0x19FF6C, 0, READ, 0) is None
    assert db.next_access(0x19FF6C, 20) is None
    assert db.prev_access(0x19FF6C, 0) is None
    assert db.prev_access(0x19FF6C, 100, READ) == 15
    assert db.next_access(0x19FF6C, -50, WRITE) == 3
    assert db.next_execution("x", 0) is None and db.prev_execution(-5, 3) is None
    assert db.next_execution(0x401000, 20) is None and db.prev_execution(0x401000, 0) is None
    assert db.next_access(0xDEAD0000, -1) is None


def test_memory_window_arguments():
    db = open_fixture("x86_frame.trace")
    with pytest.raises(ValueError):
        db.memory(0, 0, 0)
    with pytest.raises(ValueError):
        db.memory(0, 0, MAX_MEMORY_WINDOW + 1)
    with pytest.raises(ValueError):
        db.memory(0, (1 << 64) - 1, 2)
    with pytest.raises(ValueError):
        db.memory(0, -1, 2)
    assert len(db.memory(0, (1 << 64) - 1, 1)) == 1


def test_memory_budget_marks_incomplete_windows():
    text = "eax=0x0,eip=0x10\n" + "".join(f"eip={0x10 + i:#x},mw=0x1000:{i & 0xff:02x}\n" for i in range(1, 60))
    db = open_text(text, segment_steps=4)
    snapshot = db.memory(59, 0x1000, 2, budget=3)  # byte 1 never written: the search runs out
    assert snapshot.known[0] == KNOWN and snapshot.known[1] == UNKNOWN and not snapshot.complete
    forward = db.memory(0, 0x1000, 1, budget=1)
    assert not forward.complete or forward.known[0] == UNKNOWN


def test_memory_budget_counts_the_segments_of_every_page(monkeypatch):
    # odd steps write the last byte of one page, even steps the first byte of the next
    text = "eax=0x0,eip=0x10\n" + "".join(
        f"eip={0x10 + i:#x},mw={0x1FFF if i % 2 else 0x2000:#x}:{i & 0xFF:02x}\n" for i in range(1, 40))
    db = open_text(text, segment_steps=1)
    late = db.memory(30, 0x1FF8, 16, budget=4)  # 4 candidates per page, 8 in all: the budget runs out
    assert not late.complete and late.known[7] == KNOWN and late.known[8] == KNOWN and late.known[0] == UNKNOWN
    early = db.memory(2, 0x1FF8, 16, budget=4)  # the search ahead runs out as well
    assert not early.complete
    full = db.memory(30, 0x1FF8, 16)
    assert full.complete and full.data[7] == 29 and full.data[8] == 30  # by steps 28 and 29
    monkeypatch.setattr(tracedb_module, "TOUCHED_ENTRIES", 2)
    small = open_text(text, segment_steps=1)
    for step in (30, 31, 2, 30):
        assert small.memory(step, 0x1FF8, 16) == db.memory(step, 0x1FF8, 16)
    assert len(small._touched) == 2


def test_densities():
    db = open_fixture("x64_wtf.trace", segment_steps=2)
    exact = db.execution_density(0x140001010, 13)
    assert exact.exact and exact.counts[4:7] == (1, 1, 1) and exact.total == 3
    rough = db.execution_density(0x140001010, 13, exact_segments=0)
    assert not rough.exact and rough.total >= 3
    assert db.execution_density(-1, 4) .total == 0
    writes = db.access_density(0x14FF10, 3, WRITE, 13)
    assert writes.exact and writes.counts[4:7] == (1, 1, 1)
    rough_writes = db.access_density(0x14FF10, 3, WRITE, 13, exact_segments=0)
    assert not rough_writes.exact and rough_writes.total >= 3
    assert db.access_density(0x14FF10, 3, 0, 5).total == 0
    with pytest.raises(ValueError):
        db.execution_density(0x140001010, 0)
    with pytest.raises(ValueError):
        db.access_density(0x14FF10, 1, READ, 0)


def test_pages_flags_and_samples():
    db = open_fixture("x86_frame.trace", segment_steps=5)
    pages = dict(db.executed_pages())
    assert set(pages) == {0x401000, 0x77001000}
    flags = db.segment_flags(lambda page: page == 0x401000)
    assert list(flags) == [1, 1, 1, 1, 0]
    pcs, lengths = db.sample(8)
    assert pcs[0x401000] == 1
    assert (0x401000, 1) in lengths and (0x401001, 2) in lengths
    assert all(0 < length <= 15 for _, length in lengths)


def test_cache_eviction_keeps_answers_right():
    generated = tracegen.generate("x86", 400, 5)
    small = open_text(generated.text, segment_steps=8, cache_size=1)
    large = open_text(generated.text, segment_steps=8)
    for step in range(0, 400, 7):
        assert small.registers(step) == large.registers(step)
    assert len(small._cache) == 1


HOT_LINE = "eax=0x0,eip=0x401000\n" + "".join(
    f"eip={0x401000 + 4 * (i % 8):#x},mw=0x2000:{i & 0xFF:02x}\n" for i in range(1, 40))
"""40 steps whose instructions all lie in the 64-byte line 0x401000 (0x401030 never runs) and
whose accesses all write 0x2000 (0x2030, in the same line, is never touched)."""


def _cancelled_after(calls: int):
    count = [0]

    def cancelled() -> bool:
        count[0] += 1
        return count[0] > calls

    return cancelled


@pytest.mark.parametrize("search", [
    lambda db, cancelled: db.next_execution(0x401030, -1, cancelled),
    lambda db, cancelled: db.prev_execution(0x401030, db.step_count, cancelled),
    lambda db, cancelled: db.next_access(0x2030, -1, READ_WRITE, 1, cancelled),
    lambda db, cancelled: db.prev_access(0x2030, db.step_count, READ_WRITE, 1, cancelled),
], ids=["next_execution", "prev_execution", "next_access", "prev_access"])
def test_a_search_that_finds_nothing_can_be_cancelled(monkeypatch, search):
    """A miss decodes every segment touching the line: the search polls cancelled() before each one."""
    decoded = []
    original = tracedb_module.decode_segment

    def counting(*args, **kwargs):
        decoded.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(tracedb_module, "decode_segment", counting)
    db = open_text(HOT_LINE, segment_steps=4)
    assert db.segment_count == 10
    with pytest.raises(Cancelled):
        search(db, _cancelled_after(3))
    assert len(decoded) <= 3
    decoded.clear()
    fresh = open_text(HOT_LINE, segment_steps=4)
    assert search(fresh, None) is None and len(decoded) == 10  # without cancelling: every segment


def test_cancellable_searches_give_the_same_answers():
    db = open_text(HOT_LINE, segment_steps=4)
    never = lambda: False  # noqa: E731
    for address in range(0x401000, 0x401040, 4):
        for step in range(-1, db.step_count + 1):
            assert db.next_execution(address, step, never) == db.next_execution(address, step)
            assert db.prev_execution(address, step, never) == db.prev_execution(address, step)
    for address in (0x2000, 0x2001, 0x2030):
        for step in range(-1, db.step_count + 1):
            assert db.next_access(address, step, WRITE, 1, never) == db.next_access(address, step, WRITE)
            assert db.prev_access(address, step, READ_WRITE, 2, never) == db.prev_access(address, step, READ_WRITE, 2)
    assert db.next_execution(0x401008, 5, never) == 10 and db.next_access(0x2000, 5, WRITE, 1, never) == 6


def test_the_segment_cache_counts_the_tables_built_after_decoding():
    probe = open_text(HOT_LINE, segment_steps=4)
    data = probe._segment(0)
    decoded = data.nbytes
    data.pc_offsets(0x401000)
    assert data.nbytes > decoded  # the program counter table is counted once it exists
    grown = data.nbytes
    probe._segment(1)
    assert probe._cache_sizes[0] == grown and probe._cache_bytes == sum(probe._cache_sizes.values())
    limit = 2 * decoded
    db = open_text(HOT_LINE, segment_steps=4, cache_size=limit)
    assert db.next_execution(0x401030, -1) is None  # decodes all 10 segments and builds their tables
    assert db.next_execution(0x401004, 30) == 33
    cached = list(db._cache.values())
    assert sum(segment.nbytes for segment in cached) <= limit + max(segment.nbytes for segment in cached)
    assert db._cache_bytes == sum(db._cache_sizes.values()) and set(db._cache_sizes) == set(db._cache)
    db.close()
    assert db._cache_sizes == {} and db._cache_bytes == 0


def test_scans_for_a_redraw_never_push_the_working_segments_out_of_the_cache():
    """The timeline markers and the memory view look at many segments once: the segments being
    stepped through stay cached (a full LRU used to decode all of them again on every step)."""
    probe = open_text(HOT_LINE, segment_steps=4)
    first = probe._segment(0)
    first.pc_offsets(0x401000)
    size = first.nbytes
    db = open_text(HOT_LINE, segment_steps=4, cache_size=3 * size)
    db.registers(37)
    db.registers(38)  # the step being looked at: its segment is the working set
    working = db.segment_of(38)
    assert working in db._cache
    exact = db.execution_density(0x401000, 10, exact_segments=100)  # every one of the 10 segments
    assert exact.exact and exact.total == 5
    assert working in db._cache and db.transient_decodes > 0
    assert db._cache_bytes == sum(db._cache_sizes.values()) and set(db._cache_sizes) == set(db._cache)
    density = db.access_density(0x2000, 1, WRITE, 10, exact_segments=100)
    assert density.exact and density.total == 39 and working in db._cache
    snapshot = db.memory(0, 0x2000, 1, budget=100)  # inferred from a later write's neighbours: scans ahead
    assert snapshot.known == b"\x00" and working in db._cache
    # step 36 opens its segment: the latest earlier write (step 35's, logged on line 36) is found by a scan
    assert db.memory(36, 0x2000, 1).data == bytes([36]) and working in db._cache
    again = db.transient_decodes
    db.registers(38)
    assert db.transient_decodes == again  # the working segment was still cached: no decode
    big = open_text(HOT_LINE, segment_steps=4)
    big.execution_density(0x401000, 10, exact_segments=100)
    assert big.transient_decodes == 0 and len(big._cache) == 10  # with room, a scan's segments stay cached


def test_first_line_memory_is_known_at_step_zero_even_when_instruction_zero_writes_it():
    """Some tracers log memory on the first line: those bytes are what the memory held at step 0."""
    db = open_text("rax=0x0,rsp=0x8000,rip=0x1000,mr=0x7ff8:1122334455667788\n"
                   "rsp=0x7ff8,rip=0x2000,mw=0x7ff8:0510000000000000\n"
                   "rip=0x2001\n")
    assert db.snapshot_accesses == 1
    at_zero = db.memory(0, 0x7FF8, 8)
    assert at_zero.known == bytes([KNOWN]) * 8 and at_zero.data == bytes.fromhex("1122334455667788")
    assert at_zero.access == bytes([WRITE | READ]) * 8  # read on the first line, written by instruction 0
    at_one = db.memory(1, 0x7FF8, 8)
    assert at_one.known == bytes([KNOWN]) * 8 and at_one.data == bytes.fromhex("0510000000000000")
    plain = open_text("rax=0x0,rsp=0x8000,rip=0x1000\nrip=0x2000,mw=0x7ff8:0510000000000000\nrip=0x2001\n")
    assert plain.snapshot_accesses == 0 and plain.memory(0, 0x7FF8, 8).known == bytes(8)  # written, never seen
    reads = open_text("rax=0x0,rsp=0x8000,rip=0x1000,mr=0x7ff8:11\nrip=0x2000,mr=0x7ff9:22\nrip=0x2001\n")
    assert reads.snapshot_accesses == 1 and reads.memory(0, 0x7FF8, 2).data == b"\x11\x22"  # both known at step 0


def test_a_cache_without_the_first_line_count_still_opens():
    raw = cache_bytes("rax=0x0,rsp=0x8000,rip=0x1000,mr=0x7ff8:11\nrsp=0x7ff8,rip=0x2000,mw=0x7ff8:05\nrip=0x2001\n")
    older = TraceDB.from_file(io.BytesIO(rewrite_toc(raw, lambda toc: toc.pop("snapshot_accesses"))))
    assert older.snapshot_accesses == 0 and older.memory(0, 0x7FF8, 1).known == b"\x00"  # as before
    for bad in (-1, "1", 1.5, None):
        with pytest.raises(CacheError, match="first-line memory count"):
            TraceDB.from_file(io.BytesIO(rewrite_toc(raw, lambda toc: toc.update(snapshot_accesses=bad))))
    huge = TraceDB.from_file(io.BytesIO(rewrite_toc(raw, lambda toc: toc.update(snapshot_accesses=1 << 40))))
    assert huge.memory(0, 0x7FF8, 1).data == b"\x11"  # capped by the accesses step 0 has


def test_tables_too_large_for_memory_are_a_cache_error(monkeypatch):
    """A MemoryError while loading is not a CacheError: the trace was not indexed again, the load failed."""
    raw = cache_bytes(fixture_text("x86_frame.trace"))

    def exhausted(self, reader):
        raise MemoryError()

    monkeypatch.setattr(TraceDB, "_load", exhausted)
    with pytest.raises(CacheError, match="do not fit in memory"):
        TraceDB.from_file(io.BytesIO(raw))


def test_open_close_and_context_manager():
    raw = cache_bytes(fixture_text("x86_frame.trace"))
    with TraceDB.from_file(io.BytesIO(raw), owns=True) as db:
        assert db.step_count == 21
    assert db._owned is None
    handle = io.BytesIO(raw)
    borrowed = TraceDB.from_file(handle)
    borrowed.close()
    assert not handle.closed
    owned = TraceDB.from_file(handle, owns=True)
    owned.close()
    assert handle.closed
    with pytest.raises(CacheError):
        TraceDB.from_file(io.BytesIO(b"not a cache at all, sorry" * 4))
    assert not hasattr(TraceDB, "open")  # opening a file by name is trace_replay.files.open_cache


def test_closing_during_a_search_cancels_it_instead_of_failing():
    """Close Trace while a background search runs: the search ends as cancelled, not with a cache error."""
    db = TraceDB.from_file(io.BytesIO(cache_bytes(HOT_LINE, segment_steps=4)), owns=True)

    def close_meanwhile():
        db.close()  # what the main thread does while the worker searches
        return False

    with pytest.raises(Cancelled):
        db.next_execution(0x401030, -1, close_meanwhile)
    with pytest.raises(Cancelled):
        db.registers(5)


# -- table of contents checks ------------------------------------------------------------------


def _set(path: str, value):
    def mutate(toc: dict) -> None:
        target = toc
        keys = path.split(".")
        for key in keys[:-1]:
            target = target[key]
        if value is KeyError:
            del target[keys[-1]]
        else:
            target[keys[-1]] = value
    return mutate


BAD_TOCS = [
    ("registers", None),
    ("registers", []),
    ("registers", ["eax", "eax"]),
    ("registers", ["eax", 5]),
    ("registers", ["r%d" % i for i in range(65)]),
    ("architecture", None),
    ("architecture.name", 5),
    ("architecture.pc", "nope"),
    ("steps", 0),
    ("steps", "21"),
    ("pc_known_from", 99),
    ("segments", 0),
    ("stats", None),
    ("source", None),
    ("source.fingerprint", 5),
    ("index", None),
    ("arrays", None),
    ("arrays.seg_first", KeyError),
    ("arrays.seg_steps", [16, 1, 1]),
    ("index.exec_pages", -1),
    ("index.mem_entries", 1 << 70),
]


@pytest.mark.parametrize("path, value", BAD_TOCS, ids=[f"{path}={value!r}"[:40] for path, value in BAD_TOCS])
def test_bad_tables_of_contents_are_rejected(path, value):
    raw = cache_bytes(fixture_text("x86_frame.trace"), segment_steps=5)
    with pytest.raises(CacheError):
        TraceDB.from_file(io.BytesIO(rewrite_toc(raw, _set(path, value))))


def test_generic_architecture_round_trips_and_is_checked():
    text = "zero=0x0,v0=0x5,sp=0x100,pc=0x80001000\npc=0x80001004\n"
    raw = cache_bytes(text, detect_lines=1)
    db = TraceDB.from_file(io.BytesIO(raw))
    assert db.arch.name == "generic" and db.arch.pc == "pc" and db.sp_index == 2
    for path, value in (("architecture.pointer_size", 3), ("architecture.title", None),
                        ("architecture.link_register", 5), ("architecture.pc", "ra")):
        with pytest.raises(CacheError):
            TraceDB.from_file(io.BytesIO(rewrite_toc(raw, _set(path, value))))


def test_inconsistent_tables_are_rejected():
    raw = cache_bytes(fixture_text("x86_frame.trace"), segment_steps=5)

    def swap(first: str, second: str):
        def mutate(toc):
            toc["arrays"][first], toc["arrays"][second] = toc["arrays"][second], toc["arrays"][first]
        return mutate

    for mutate in (swap("seg_first", "seg_offset"), swap("checkpoints", "seg_first"),
                   _set("steps", 22), swap("exec_segs", "mem_segs")):
        with pytest.raises(CacheError):
            TraceDB.from_file(io.BytesIO(rewrite_toc(raw, mutate)))


def test_a_corrupt_segment_surfaces_as_cache_error():
    raw = bytearray(cache_bytes(fixture_text("x86_frame.trace"), segment_steps=5))
    db = TraceDB.from_file(io.BytesIO(bytes(raw)))
    offset = db._seg_offset[2]
    raw[offset + 5] ^= 0x55
    damaged = TraceDB.from_file(io.BytesIO(bytes(raw)))
    damaged.registers(0)
    with pytest.raises(CacheError):
        damaged.registers(12)
