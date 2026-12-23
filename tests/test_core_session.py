"""The session: navigation, listeners, bookmarks, mapping and the view models."""

from __future__ import annotations

import pytest

import tracegen
from helpers import open_fixture, open_text
from trace_replay.core.bookmarks import Bookmarks
from trace_replay.core.model import INFERRED, KNOWN, UNKNOWN
from trace_replay.core.parser import READ, WRITE
from trace_replay.core.rebase import AddressMap
from trace_replay.core.session import (
    CHANGE_BOOKMARKS,
    CHANGE_FOCUS,
    CHANGE_MAPPING,
    CHANGE_STEP,
    CHANGE_WATCH,
    TimelineModel,
    TraceSession,
)

CODE = AddressMap(0, [(0x401000, 0x402000)])


@pytest.fixture
def session():
    return TraceSession(open_fixture("x86_frame.trace", segment_steps=4), CODE, "C:\\t\\frame.trace", "C:\\t\\f.trcache")


@pytest.fixture
def changes(session):
    seen = []
    session.subscribe(seen.append)
    return seen


def test_seek_and_steps_notify(session, changes):
    assert session.step == 0 and session.step_count == 21
    assert session.seek(5) == 5 and changes == [CHANGE_STEP]
    assert session.seek(5) == 5 and changes == [CHANGE_STEP]  # no change, no notice
    assert session.step_forward() == 6 and session.step_forward(3) == 9
    assert session.step_backward(2) == 7 and session.step_backward(0) == 6
    assert session.seek(-10) == 0 and session.seek(10**9) == 20
    assert session.first() == 0 and session.last() == 20
    session.unsubscribe(changes.append)
    session.seek(3)
    assert changes[-1] == CHANGE_STEP and len(changes) == 9


def test_subscribe_twice_and_unsubscribe_unknown(session):
    seen = []
    session.subscribe(seen.append)
    session.subscribe(seen.append)
    session.unsubscribe(len)
    session.seek(1)
    assert seen == [CHANGE_STEP]


def test_step_over_through_the_session(session):
    session.seek(6)
    assert session.step_over_forward() == 13
    assert session.step_over_backward() == 6


def test_executions_and_accesses(session):
    assert session.go_to_execution(0x401018, True) == 13
    assert session.go_to_execution(0x401000, False) == 0
    assert session.go_to_execution(0x401000, True) is None and session.step == 0
    assert session.go_to_access(0x19FF6C, True, WRITE) == 3
    assert session.go_to_access(0x19FF6C, True, READ) == 15
    assert session.go_to_access(0x19FF6C, False) == 3
    assert session.go_to_access(0xDEAD0000, True) is None


def test_executions_use_binary_addresses():
    db = open_fixture("x86_frame.trace")
    slid = TraceSession(db, AddressMap(0x10000000 - 0x400000, [(0x10001000, 0x10002000)]))
    assert slid.go_to_execution(0x10001018, True) == 13
    assert slid.view_pc() == 0x10001018
    assert slid.to_trace(0x10001018) == 0x401018 and slid.to_view(0x401018) == 0x10001018


def test_next_mapped_skips_library_code():
    generated = tracegen.generate("x86_64", 2000, 3, library_share=0.5)
    db = open_text(generated.text, segment_steps=16)
    code = AddressMap(0, [(generated.code_base, generated.code_base + 0x3100)])
    session = TraceSession(db, code)
    library_steps = [step for step in range(db.step_count) if not code.maps(db.pc(step))]
    assert library_steps, "the generated trace should leave the binary"
    session.seek(library_steps[0])
    found = session.next_mapped(True)
    assert found is not None and code.maps(db.pc(found)) and found > library_steps[0]
    assert all(not code.maps(db.pc(step)) for step in range(library_steps[0], found))
    back = session.next_mapped(False)
    assert back is not None and back < found and code.maps(db.pc(back))


def test_next_mapped_at_the_ends(session):
    session.seek(18)
    assert session.next_mapped(True) is None  # only library code follows
    session.seek(0)
    assert session.next_mapped(False) is None
    session.seek(17)
    assert session.next_mapped(False) == 16


def test_mapping_change(session, changes):
    session.set_address_map(AddressMap())
    assert changes == [CHANGE_MAPPING] and session.view_pc() == 0x401000


def test_guess_slide(session):
    guess = session.guess_slide(lambda address, length: True)
    assert guess.slide == 0 and guess.mapped > 0.5
    explicit = session.guess_slide(None, ((0x10001000, 0x10002000),))
    assert (0x401000 + explicit.slide) & ((1 << 64) - 1) == 0x10001000


def test_bookmarks(session, changes):
    session.seek(4)
    assert session.toggle_bookmark("loop start") is True
    assert session.bookmarks.note(4) == "loop start"
    session.seek(10)
    session.toggle_bookmark()
    assert session.go_to_bookmark(False) == 4
    assert session.go_to_bookmark(False) is None
    assert session.go_to_bookmark(True) == 10 and session.go_to_bookmark(True) is None
    assert session.toggle_bookmark() is False and 10 not in session.bookmarks
    assert changes.count(CHANGE_BOOKMARKS) == 3
    session.set_bookmarks(Bookmarks([(1, "a")]))
    assert list(session.bookmarks)[0].step == 1 and changes[-1] == CHANGE_BOOKMARKS


def test_watch_and_focus(session, changes):
    session.set_watch(0x19FF6C, 4)
    assert session.watch == (0x19FF6C, 4) and changes == [CHANGE_WATCH]
    session.set_watch(0x10, 10**9)
    assert session.watch[1] == 1 << 16
    session.set_watch(None)
    assert session.watch is None
    session.set_focus(0x401000)
    session.set_focus(0x401000)
    assert session.focus == 0x401000 and changes.count(CHANGE_WATCH) == 3 and changes[-1] == CHANGE_FOCUS


def test_register_rows(session):
    session.seek(11)
    rows = session.register_rows()
    assert [row.name for row in rows] == ["eax", "ebx", "ecx", "edx", "ebp", "esp", "esi", "edi", "eip"]
    eax = rows[0]
    assert eax.text == "0x000007d0" and eax.changed and eax.value == 0x7D0
    assert rows[8].role == "pc" and rows[5].role == "sp" and rows[1].role == ""
    assert not rows[1].changed


def test_register_rows_with_unknown_values():
    session = TraceSession(open_text("eax=0x1\neax=0x2,eip=0x10\n", architecture="x86"))
    rows = session.register_rows()
    assert rows[8].text == "?" and rows[1].text == "?"


def test_memory_rows(session):
    session.seek(14)
    session.set_watch(0x19FF6C, 2)
    rows = session.memory_rows(0x19FF62, rows=2, width=8)
    assert [row.address for row in rows] == [0x19FF60, 0x19FF68]
    assert rows[0].address_text == "0019ff60"
    written = rows[1].cells[:4]
    assert all(cell.text == "??" and cell.state == UNKNOWN and cell.access == WRITE for cell in written)
    assert [cell.after for cell in written] == [0xD0, 0x07, 0x00, 0x00]
    known = rows[1].cells[4:]
    assert [cell.text for cell in known] == ["2a", "00", "00", "00"] and all(c.state == KNOWN for c in known)
    assert [cell.watched for cell in rows[1].cells] == [False] * 4 + [True, True, False, False]
    assert rows[1].ascii.endswith("*...") and rows[1].ascii.startswith("    ")
    assert rows[0].cells[0].after is None


def test_memory_rows_inferred_and_clamped(session):
    rows = session.memory_rows(0x404000, rows=1, width=4)
    assert [cell.state for cell in rows[0].cells] == [INFERRED] * 4
    top = session.memory_rows((1 << 64) - 4, rows=4, width=16)
    assert len(top) == 1 and len(top[0].cells) == 16 and top[0].address == (1 << 64) - 16
    assert len(session.memory_rows(0, rows=0, width=0)) == 1
    past = session.memory_rows((1 << 64) + 5, rows=2, width=16)  # outside the address space: its nearest end
    assert len(past) == 1 and past[0].address == (1 << 64) - 16
    assert session.memory_rows(-5, rows=1, width=16)[0].address == 0


def busy_line_session() -> TraceSession:
    """600 one-step segments that all write byte 0x1000; bytes 0x1001.. of its 64-byte line are never touched."""
    text = "eax=0x0,eip=0x10\n" + "".join(f"eip={0x10 + i:#x},mw=0x1000:{i & 0xFF:02x}\n" for i in range(1, 600))
    return TraceSession(open_text(text, segment_steps=1))


def test_memory_rows_say_when_the_search_limit_was_reached():
    session = busy_line_session()
    session.seek(300)  # 300 segments back and 299 ahead: within the limit of 512
    (row,) = session.memory_rows(0x1000, rows=1, width=16)
    assert row.complete and row.cells[0].state == KNOWN and row.cells[1].state == UNKNOWN
    session.seek(599)
    (row,) = session.memory_rows(0x1000, rows=1, width=16)
    assert not row.complete and row.cells[0].value == 599 & 0xFF and row.cells[1].text == "??"


def test_untouched_bytes_of_a_busy_line_are_remembered_not_decoded_again():
    session = busy_line_session()
    session.seek(400)
    session.memory_rows(0x1000, rows=1, width=16)
    db = session.db
    decoded = []
    original = db._segment
    db._segment = lambda number: decoded.append(number) or original(number)
    for step in range(401, 411):
        session.seek(step)
        (row,) = session.memory_rows(0x1000, rows=1, width=16)
        assert row.cells[0].value == step & 0xFF and row.cells[1].state == UNKNOWN  # line s, by step s - 1
    assert len(decoded) <= 3 * 10  # each step: its own segment and its neighbours, not hundreds


def test_timeline(session):
    session.set_focus(0x401018)
    session.set_watch(0x19FF6C, 4)
    session.bookmarks.add(20)
    model = session.timeline(21)
    assert isinstance(model, TimelineModel) and model.buckets == 21 and model.exact
    assert model.mapped[:18] == b"\x01" * 18 and model.mapped[19:] == b"\x00\x00"
    assert model.executions[13] == 1 and sum(model.executions) == 1
    assert model.writes[3] == 1 and model.reads[15] == 1
    assert model.bookmarks == (20,)
    assert model.cursor == 0
    assert model.step_at(0.0) == 0 and model.step_at(1.0) == 20 and model.step_at(2.0) == 20
    assert model.step_at(-1) == 0 and model.step_at(0.5) == 10
    session.seek(10)
    moved = session.timeline(21)
    assert moved.cursor == 10 and moved.mapped == model.mapped  # cached apart from the cursor
    assert session.timeline(1000).buckets == 21
    assert session.timeline(0).buckets == 1


def test_timeline_per_segment_for_long_traces(session, monkeypatch):
    from trace_replay.core import session as module

    monkeypatch.setattr(module, "EXACT_TIMELINE_STEPS", 4)
    model = session.timeline(21)
    assert model.mapped[:20] == b"\x01" * 20 and model.mapped[20:] == b"\x00"  # segment 16-19 runs some binary code


def test_timeline_cache_follows_changes(session):
    first = session.timeline(10)
    session.set_focus(0x401000)
    second = session.timeline(10)
    assert first.executions != second.executions


def test_status_text(session):
    assert session.status().startswith("Step 0 of 20  PC 0x401000")
    session.seek(14)
    assert "write 0x19ff68 (4 bytes): d0070000" in session.status()
    session.seek(18)
    assert "(outside the binary)" in session.status()
    session.toggle_bookmark("ret")
    assert "[bookmark: ret]" in session.status()
    session.seek(17)
    session.toggle_bookmark()
    assert session.status().endswith("[bookmark]")
    slid = TraceSession(open_fixture("x86_frame.trace"), AddressMap(0x1000, [(0x402000, 0x403000)]))
    assert "= 0x402000 in the binary" in slid.status()
    unknown = TraceSession(open_text("eax=0x1\neax=0x2,eip=0x10\n", architecture="x86"))
    assert "PC -" in unknown.status()


def test_status_lists_many_accesses():
    text = "eax=0x0,eip=0x10\neip=0x11," + ",".join(f"mr={0x100 + 16 * i:#x}:{'ab' * 20}" for i in range(5)) + "\n"
    session = TraceSession(open_text(text))
    status = session.status()
    assert "2 more" in status and "..." in status


def test_summary_markdown(session):
    session.toggle_bookmark("start")
    text = session.summary_markdown()
    assert text.startswith("# Trace test.trace")
    assert "| Steps | 21 |" in text and "x86" in text
    assert "`C:\\t\\frame.trace`" in text and "`C:\\t\\f.trcache`" in text
    assert "## Most executed pages" in text and "0x401000" in text
    assert "## Bookmarks" in text and "step 0: start" in text
    damaged = TraceSession(open_fixture("x86_damaged.trace"))
    report = damaged.summary_markdown()
    assert "Malformed lines (skipped) | 3" in report and "## Input problems" in report


def test_close_closes_the_trace(session):
    session.close()
    assert session.db._cache == {} or len(session.db._cache) == 0


def test_a_failing_listener_is_unsubscribed(session):
    seen = []

    def broken(change):
        raise RuntimeError("widget deleted")

    session.subscribe(broken)
    session.subscribe(seen.append)
    session.seek(1)
    session.seek(2)
    assert seen == [CHANGE_STEP, CHANGE_STEP]
    assert session.listener_errors == ["RuntimeError: widget deleted"]
    from trace_replay.core import session as module

    for _ in range(module.MAX_LISTENER_ERRORS + 2):
        session.subscribe(broken)
        session.seek(session.step + 1)
    assert len(session.listener_errors) == module.MAX_LISTENER_ERRORS


def test_timeline_layers_are_cached_separately(session, monkeypatch):
    calls = []
    original = session._mapped_buckets

    def counting(buckets):
        calls.append(buckets)
        return original(buckets)

    monkeypatch.setattr(session, "_mapped_buckets", counting)
    session.timeline(21)
    session.set_focus(0x401018)
    session.set_watch(0x19FF6C, 4)
    session.seek(7)
    session.timeline(21)
    assert calls == [21]  # the shading did not change
    session.set_address_map(AddressMap())
    session.timeline(21)
    assert calls == [21, 21]


def test_search_mapped_tells_a_spent_budget_from_no_such_step(monkeypatch):
    """find_mapped returned None both when no later step runs code of the binary and when it gave
    up after MAX_SKIP_SEGMENTS segments: the caller could not tell the two apart."""
    from trace_replay.core import session as module

    text = "eax=0x1,esp=0x1000,eip=0x7000\n" + "eip=0x7001\n" * 39 + "eip=0x401000\n"
    db = open_text(text, segment_steps=4)
    assert db.segment_count == 11
    session = TraceSession(db, CODE)
    assert session.search_mapped(True) == (40, False) and session.find_mapped(True) == 40
    monkeypatch.setattr(module, "MAX_SKIP_SEGMENTS", 3)
    assert session.search_mapped(True) == (None, True) and session.find_mapped(True) is None
    session.seek(40)
    assert session.search_mapped(True) == (None, False)  # the end of the trace: nothing to search
    assert session.search_mapped(False) == (None, True)
    session.seek(39)
    assert session.search_mapped(True) == (40, False)
    monkeypatch.setattr(module, "MAX_SKIP_SEGMENTS", 100)
    session.seek(40)
    assert session.search_mapped(False) == (None, False)  # the whole trace searched


def test_search_mapped_polls_cancelled_once_per_segment():
    """Skip to Binary Code runs in a cancellable background task: the search polls before each segment."""
    from trace_replay.core.errors import Cancelled

    text = "eax=0x1,esp=0x1000,eip=0x7000\n" + "eip=0x7001\n" * 39 + "eip=0x401000\n"
    db = open_text(text, segment_steps=4)
    session = TraceSession(db, CODE)
    polls = []
    assert session.search_mapped(True, lambda: polls.append(1) or False) == (40, False)
    assert len(polls) == db.segment_count  # one poll per segment searched (all 11)
    polls.clear()
    with pytest.raises(Cancelled):
        session.search_mapped(True, lambda: polls.append(1) or len(polls) > 2)
    assert len(polls) == 3
    session.seek(40)
    assert session.search_mapped(False, cancelled=lambda: False) == (None, False)
    with pytest.raises(Cancelled):
        session.search_mapped(False, cancelled=lambda: True)
    assert session.step == 40  # the session does not move


def test_mapped_flags_built_from_a_replaced_map_are_not_kept():
    """A background Skip search builds the per-segment flags from the map it started with; when Set
    Trace Base replaces the map meanwhile, those flags used to be cached and then used for the new map."""
    text = "eax=0x1,esp=0x1000,eip=0x7000\n" + "eip=0x7001\n" * 39 + "eip=0x401000\n"
    db = open_text(text, segment_steps=4)
    session = TraceSession(db, CODE)
    library = AddressMap(0, [(0x7000, 0x8000)])
    original = db.segment_flags
    replaced = []

    def racing_flags(maps_page):
        flags = original(maps_page)
        if not replaced:  # the main thread changes the mapping while the worker builds the flags
            replaced.append(1)
            session.set_address_map(library)
        return flags

    db.segment_flags = racing_flags
    assert session.search_mapped(True) == (40, False)  # the search keeps the map it started with
    assert session.address_map is library
    assert session.search_mapped(True) == (1, False)  # the new map, not the old map's flags
    assert session.search_mapped(True) == (1, False)  # cached for the new map now
    session.seek(40)
    assert session.search_mapped(False) == (39, False)
