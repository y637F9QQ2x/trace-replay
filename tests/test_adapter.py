"""The Binary Ninja glue, against the fake API."""

from __future__ import annotations

import json
import os

import pytest

from helpers import open_fixture
from trace_replay import bn_adapter as adapter
from trace_replay.core.rebase import AddressMap
from trace_replay.core.session import TraceSession


@pytest.fixture
def view(bn):
    bv = bn.BinaryView(start=0x400000, length=0x10000, arch="x86", symbols={"main": 0x401000})
    bv.add_function(0x401000, 0x30)
    bv.add_function(0x401030, 0x20)
    return bv


@pytest.fixture
def session():
    return TraceSession(open_fixture("x86_frame.trace"), AddressMap(0, [(0x400000, 0x410000)]), "/t/frame.trace")


def test_view_key(bn, view):
    other = bn.BinaryView()
    assert adapter.view_key(view) == view.file.session_id != adapter.view_key(other)

    class Bare:
        pass

    bare = Bare()
    assert adapter.view_key(bare) == id(bare)
    bare.file = Bare()
    bare.file.session_id = "x"
    assert adapter.view_key(bare) == id(bare)


def test_view_architecture(bn, view):
    assert adapter.view_architecture(view) == "x86"
    assert adapter.view_architecture(bn.BinaryView(arch=None)) is None

    class Broken:
        @property
        def arch(self):
            raise RuntimeError("closed")

    assert adapter.view_architecture(Broken()) is None


def test_code_ranges(bn):
    segments = [bn.Segment(0x1000, 0x100, bn.SegmentFlag.SegmentExecutable), bn.Segment(0x2000, 0x100),
                bn.Segment(0x3000, 0x80, bn.SegmentFlag.SegmentExecutable | bn.SegmentFlag.SegmentReadable)]
    bv = bn.BinaryView(start=0x1000, length=0x3000, segments=segments)
    assert adapter.code_ranges(bv) == [(0x1000, 0x1100), (0x3000, 0x3080)]
    data_only = bn.BinaryView(start=0x1000, length=0x500, segments=[bn.Segment(0x1000, 0x500)])
    assert adapter.code_ranges(data_only) == [(0x1000, 0x1500)]

    class Broken:
        start, end = 5, 9

        @property
        def segments(self):
            raise RuntimeError("no segments")

    assert adapter.code_ranges(Broken()) == [(5, 9)]

    class Empty:
        segments = []
        start = end = 0

    assert adapter.code_ranges(Empty()) == []

    class Hopeless:
        segments = []

        @property
        def start(self):
            raise RuntimeError("closed")

    assert adapter.code_ranges(Hopeless()) == []


def test_instruction_verifier(bn):
    bv = bn.BinaryView(instruction_lengths={0x401000: 2})
    verify = adapter.instruction_verifier(bv)
    assert verify(0x401000, 2) and not verify(0x401000, 3) and not verify(0x500000, 0 + 1)

    class Broken:
        def get_instruction_length(self, address):
            raise RuntimeError("no arch")

    assert not adapter.instruction_verifier(Broken())(0, 1)


def test_navigate(view):
    assert adapter.navigate(view, 0x401000) and view.navigations == [("Graph:ELF", 0x401000)]
    view.navigable = False
    assert not adapter.navigate(view, 0x401000)
    assert not adapter.navigate(None, 0x401000)


def test_parse_address(view, session):
    assert adapter.parse_address(view, "0x19ff6c") == 0x19FF6C
    assert adapter.parse_address(view, "19ff6c") == 0x19FF6C
    assert adapter.parse_address(view, "main+0x10") == 0x401010
    slid = TraceSession(session.db, AddressMap(0x1000))
    assert adapter.parse_address(view, "main", 0, slid) == 0x400000
    for bad in ("", "   ", "nosuchsymbol", "main+zz"):
        with pytest.raises(ValueError):
            adapter.parse_address(view, bad)

    class Odd:
        def parse_expression(self, text, here=0):
            return -1

    with pytest.raises(ValueError):
        adapter.parse_address(Odd(), "something")


def test_parse_address_rejects_addresses_past_64_bits(view):
    assert adapter.parse_address(view, "0xffffffffffffffff") == (1 << 64) - 1
    with pytest.raises(ValueError, match="outside the 64-bit address space"):
        adapter.parse_address(view, "0x10000000000000000")

    class Wide:
        def parse_expression(self, text, here=0):
            return 1 << 64

    with pytest.raises(ValueError, match="not an address"):
        adapter.parse_address(Wide(), "something")


def test_highlighter(bn, view):
    highlighter = adapter.Highlighter()
    highlighter.show(view, 0x401004)
    first, second = view.functions
    assert first.auto_highlights == {0x401004: bn.HighlightStandardColor.OrangeHighlightColor}
    highlighter.show(view, 0x401034)
    assert first.auto_highlights == {} and second.auto_highlights == {0x401034: bn.HighlightStandardColor.OrangeHighlightColor}
    highlighter.show(view, 0x401034)
    assert second.highlight_calls[-1][1] == bn.HighlightStandardColor.OrangeHighlightColor
    highlighter.clear(view)
    assert second.auto_highlights == {}
    highlighter.show(view, 0x999999)  # outside every function: nothing to paint
    custom = adapter.Highlighter(bn.HighlightStandardColor.BlueHighlightColor)
    custom.show(view, 0x401000)
    assert first.auto_highlights[0x401000] == bn.HighlightStandardColor.BlueHighlightColor


def test_highlighter_survives_api_failures():
    class Function:
        def set_auto_instr_highlight(self, address, color):
            raise RuntimeError("function deleted")

    class View:
        file = None

        def __init__(self, broken):
            self.broken = broken

        def get_functions_containing(self, address):
            if self.broken:
                raise RuntimeError("analysis running")
            return [Function()]

    highlighter = adapter.Highlighter()
    highlighter.show(View(False), 0x10)
    highlighter.show(View(True), 0x10)


def test_cache_path_for(bn, tmp_path):
    trace = str(tmp_path / "run.trace")
    assert adapter.cache_path_for(trace, adapter.CACHE_NEXT_TO_TRACE) == trace + ".trcache"
    assert adapter.cache_path_for(trace, adapter.CACHE_OFF) is None
    assert adapter.cache_path_for(trace, adapter.CACHE_IN_USER_FOLDER) == trace + ".trcache"  # no user folder
    bn.set_user_directory(str(tmp_path / "bnuser"))
    path = adapter.cache_path_for(trace, adapter.CACHE_IN_USER_FOLDER)
    assert path.startswith(os.path.join(str(tmp_path / "bnuser"), adapter.CACHE_FOLDER)) and path.endswith(".trcache")
    assert not os.path.exists(os.path.dirname(path))  # created only when the cache is written
    assert adapter.cache_path_for(trace, adapter.CACHE_IN_USER_FOLDER) == path


def test_cache_path_when_the_user_folder_fails(monkeypatch, tmp_path):
    def broken():
        raise RuntimeError("no license")

    monkeypatch.setattr(adapter.bn, "user_directory", broken)
    trace = str(tmp_path / "a.trace")
    assert adapter.cache_path_for(trace, adapter.CACHE_IN_USER_FOLDER) == trace + ".trcache"


def test_state_round_trip(view, session):
    assert adapter.load_state(view) == {"format": 1, "traces": {}, "last": None}
    assert adapter.last_trace_path(view) is None
    session.set_address_map(session.address_map.with_slide(0x1000))
    session.bookmarks.add(3, "three")
    adapter.remember_trace(view, session)
    key = session.db.source_fingerprint
    assert adapter.remembered(view, key)["slide"] == 0x1000
    assert adapter.last_trace_path(view) == "/t/frame.trace"
    fresh = TraceSession(open_fixture("x86_frame.trace"), AddressMap(0, [(0x400000, 0x410000)]))
    assert adapter.restore_into(view, fresh)
    assert fresh.address_map.slide == 0x1000 and fresh.bookmarks.note(3) == "three"
    assert adapter.remembered(view, "unknown") is None
    other = TraceSession(open_fixture("x64_wtf.trace"))
    assert not adapter.restore_into(view, other)


def test_damaged_state_is_ignored(view, session):
    for raw in ("not json", json.dumps([1]), json.dumps({"format": 9}), json.dumps({"format": 1, "traces": []}), 5):
        view.metadata[adapter.METADATA_KEY] = raw
        assert adapter.load_state(view)["traces"] == {}
    view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {"a": {"path": 5}, "b": "x", "c": {"path": "/x", "slide": "bad"}}, "last": 7})
    state = adapter.load_state(view)
    assert set(state["traces"]) == {"a", "c"} and state["last"] is None
    view.metadata[adapter.METADATA_KEY] = json.dumps({"format": 1, "traces": {"a": {"path": 5}}, "last": "a"})
    assert adapter.last_trace_path(view) is None
    view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {session.db.source_fingerprint: {"slide": -4, "bookmarks": "x"}}, "last": None})
    assert adapter.restore_into(view, session) and session.address_map.slide == 0 and len(session.bookmarks) == 0


def test_deeply_nested_state_is_ignored_not_raised(bn, view, session):
    """json.loads raises RecursionError on deep nesting: crafted metadata must not block every load."""
    view.metadata[adapter.METADATA_KEY] = "[" * 200000
    assert adapter.load_state(view) == {"format": 1, "traces": {}, "last": None}
    assert adapter.last_trace_path(view) is None
    assert not adapter.restore_into(view, session)
    adapter.remember_trace(view, session)  # the unreadable state is replaced
    assert adapter.remembered(view, session.db.source_fingerprint)["path"] == "/t/frame.trace"
    view.metadata[adapter.METADATA_KEY] = '{"format": 1, "traces": ' + "{" * 100000
    assert adapter.load_state(view)["traces"] == {}


def test_crafted_state_never_raises():
    """Seeded structural damage to the saved state, through load_state, restore_into and Bookmarks.from_json."""
    import random

    from trace_replay.core.bookmarks import MAX_BOOKMARKS

    rng = random.Random(3001)
    db = open_fixture("x86_frame.trace")

    def junk(depth: int = 0):
        choice = rng.randrange(9 if depth < 3 else 6)
        if choice == 0:
            return rng.choice((None, True, False, 0, -1, 1 << 70, 2.5, float("nan")))
        if choice == 1:
            return rng.randrange(-(1 << 65), 1 << 65)
        if choice == 2:
            return "x" * rng.choice((0, 5, 600, 5000))
        if choice == 3:
            return rng.randrange(-3, 25)
        if choice == 4:
            return ""
        if choice == 5:
            return "é\x00"
        if choice == 6:
            return [junk(depth + 1) for _ in range(rng.randrange(4))]
        if choice == 7:
            return {str(junk(depth + 1)): junk(depth + 1) for _ in range(rng.randrange(4))}
        return [[rng.randrange(-5, 30), junk(depth + 1)] for _ in range(rng.randrange(20))]

    for _ in range(2000):
        bookmarks = rng.choice((
            {"format": 1, "bookmarks": junk()},
            {"format": 1, "bookmarks": [[rng.randrange(-5, 1 << 40), rng.choice(("n", "x" * 900, 5))]
                                        for _ in range(rng.randrange(30))]},
            junk(),
        ))
        entry = rng.choice(({"path": junk(), "slide": junk(), "bookmarks": bookmarks, "used": junk()}, junk()))
        state = rng.choice((
            {"format": 1, "traces": {db.source_fingerprint: entry, "other": junk()}, "last": junk()},
            {"format": junk(), "traces": junk(), "last": junk()},
            junk(),
        ))
        text = json.dumps(state)
        if rng.random() < 0.3:
            cut = rng.randrange(len(text) + 1)
            text = text[:cut] + rng.choice(("", "[", "{", "]", "\x00", "[" * 5000)) + text[cut:]
        bv = type("View", (), {})()
        bv.metadata = {adapter.METADATA_KEY: text}
        bv.query_metadata = bv.metadata.__getitem__
        bv.store_metadata = bv.metadata.__setitem__
        session = TraceSession(db)
        adapter.load_state(bv)
        adapter.last_trace_path(bv)
        adapter.restore_into(bv, session)
        assert len(session.bookmarks) <= MAX_BOOKMARKS
        assert all(0 <= mark.step < db.step_count for mark in session.bookmarks)


def test_state_from_a_newer_release_is_left_unchanged(bn, view, session):
    newer = json.dumps({"format": 2, "traces": {"abc": {"path": "/x", "markers": [1, 2]}}, "last": "abc"})
    view.metadata[adapter.METADATA_KEY] = newer
    assert adapter.load_state(view)["traces"] == {}
    adapter.remember_trace(view, session)
    assert view.metadata[adapter.METADATA_KEY] == newer
    assert bn.logged("warn", "saved by a newer Tenet Trace Explorer; it is left unchanged")
    session.toggle_bookmark("x")  # nothing attached: just the session
    adapter.remember_trace(view, session)
    assert view.metadata[adapter.METADATA_KEY] == newer
    view.metadata[adapter.METADATA_KEY] = "not json"  # unreadable state is still replaced
    adapter.remember_trace(view, session)
    assert adapter.remembered(view, session.db.source_fingerprint) is not None


def test_pruning_crafted_state_is_linear(view, session):
    """Removing the least recently used entries one min() scan at a time took hours for 100,000 entries."""
    import time

    traces = {f"trace{index:06d}": {"path": f"/t/{index}", "used": index % 997} for index in range(50_000)}
    view.metadata[adapter.METADATA_KEY] = json.dumps({"format": 1, "traces": traces, "last": None})
    started = time.monotonic()
    adapter.remember_trace(view, session)
    assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    kept = adapter.load_state(view)["traces"]
    assert len(kept) == adapter.MAX_REMEMBERED_TRACES and session.db.source_fingerprint in kept
    assert kept[session.db.source_fingerprint]["used"] == 997
    highest = sorted((entry["used"] for name, entry in traces.items()), reverse=True)[:adapter.MAX_REMEMBERED_TRACES - 1]
    assert sorted((entry["used"] for name, entry in kept.items() if name in traces), reverse=True) == highest


def test_remembered_traces_are_capped(view, session, monkeypatch):
    monkeypatch.setattr(adapter, "MAX_REMEMBERED_TRACES", 2)
    state = {"format": 1, "traces": {"zz-old": {"path": "/1", "used": 1}, "aa-newer": {"path": "/2", "used": 2},
                                     "mm": {"path": "/3", "used": "bad"}}, "last": "aa-newer"}
    adapter.save_state(view, state)
    adapter.remember_trace(view, session)
    traces = adapter.load_state(view)["traces"]
    assert set(traces) == {"aa-newer", session.db.source_fingerprint}  # the least recently used ones go
    assert traces[session.db.source_fingerprint]["used"] == 3


def test_saving_state_can_fail(bn, session):
    class Locked:
        def store_metadata(self, key, value):
            raise RuntimeError("read-only database")

        def query_metadata(self, key):
            raise KeyError(key)

    assert not adapter.save_state(Locked(), {})
    adapter.remember_trace(Locked(), session)
    assert bn.logged("warn", "could not save the trace state")


def test_logging_goes_to_the_named_logger(bn):
    adapter.log_info("i")
    adapter.log_warn("w")
    adapter.log_error("e")
    assert [(level, name) for level, name, _ in bn.log_messages] == [
        ("info", adapter.LOGGER_NAME), ("warn", adapter.LOGGER_NAME), ("error", adapter.LOGGER_NAME)]


# -- the controller ----------------------------------------------------------------------------


def test_controller_attach_sync_and_detach(bn, view, session):
    controller = adapter.TraceController()
    seen = []
    controller.add_listener(seen.append)
    controller.add_listener(seen.append)
    controller.attach(view, session)
    assert controller.session(view) is session and seen == [view]
    assert view.navigations[-1] == ("Graph:ELF", 0x401000)
    assert view.functions[0].auto_highlights == {0x401000: bn.HighlightStandardColor.OrangeHighlightColor}
    session.seek(7)
    assert view.navigations[-1][1] == 0x401030
    assert view.functions[0].auto_highlights == {} and 0x401030 in view.functions[1].auto_highlights
    session.toggle_bookmark("call")
    assert adapter.remembered(view, session.db.source_fingerprint)["bookmarks"]["bookmarks"] == [[7, "call"]]
    session.set_address_map(AddressMap(0x1000, [(0x400000, 0x410000)]))
    assert adapter.remembered(view, session.db.source_fingerprint)["slide"] == 0x1000
    assert controller.detach(view) and controller.session(view) is None and seen == [view, view]
    assert not controller.detach(view)
    assert controller.session(None) is None
    controller.remove_listener(seen.append)
    controller.remove_listener(seen.append)


def test_controller_settings(view, session):
    controller = adapter.TraceController(follow=lambda: False, highlight=lambda: False)
    controller.attach(view, session)
    assert view.navigations == [] and all(not f.auto_highlights for f in view.functions)
    assert controller.sync(view) == 0x401000
    assert controller.sync(object()) is None


def test_controller_replaces_and_closes(bn, view, session):
    controller = adapter.TraceController()
    controller.attach(view, session)
    replacement = TraceSession(open_fixture("x64_wtf.trace"))
    controller.attach(view, replacement)
    assert controller.session(view) is replacement
    session.seek(3)  # the old session is no longer followed
    second = bn.BinaryView(start=0x140000000, length=0x10000)
    controller.attach(second, TraceSession(open_fixture("x64_wtf.trace")))
    controller.close_all()
    assert controller.session(view) is None and controller.session(second) is None


def test_controller_ignores_stale_notices(view, session):
    controller = adapter.TraceController()
    controller._changed("missing", "step")


def test_controller_reports_failing_listeners_and_close(bn, view, session, monkeypatch):
    controller = adapter.TraceController()

    def broken(bv):
        raise RuntimeError("widget gone")

    controller.add_listener(broken)
    controller.attach(view, session)
    assert bn.logged("error", "a trace view failed to update")

    def bad_close():
        raise RuntimeError("file locked")

    monkeypatch.setattr(session, "close", bad_close)
    controller.detach(view)
    assert bn.logged("error", "closing the trace failed")


def test_controller_keeps_following_after_a_failure(bn, view, session, monkeypatch):
    """The session drops a listener that raises; the controller must log and stay subscribed."""
    controller = adapter.TraceController()
    controller.attach(view, session)
    original = session.view_pc
    failures = iter([RuntimeError("segment 3 is corrupt")])

    def flaky():
        failure = next(failures, None)
        if failure is not None:
            raise failure
        return original()

    monkeypatch.setattr(session, "view_pc", flaky)
    session.seek(3)
    assert bn.logged("error", "following the trace failed") and session.listener_errors == []
    session.seek(7)
    assert view.navigations[-1][1] == 0x401030


X86_FRAME_LENGTHS = {0x000: 1, 0x001: 2, 0x003: 3, 0x006: 7, 0x00D: 5, 0x012: 1, 0x013: 5, 0x018: 3, 0x01B: 3,
                     0x01E: 3, 0x021: 1, 0x022: 1, 0x030: 1, 0x031: 2, 0x033: 3, 0x036: 2, 0x038: 1, 0x039: 1}


def test_guess_mapping(bn, session):
    lengths = {0x10001000 + offset: length for offset, length in X86_FRAME_LENGTHS.items()}
    bv = bn.BinaryView(start=0x10000000, length=0x2000, instruction_lengths=lengths)
    mapping, guess = adapter.guess_mapping(bv, session)
    assert mapping.slide == (0x10000000 - 0x400000) and guess.confident
    assert mapping.ranges == ((0x10000000, 0x10002000),)
    assert session.address_map.slide == 0  # the session itself is not changed
    partial = bn.BinaryView(start=0x10000000, length=0x2000, instruction_lengths=dict(list(lengths.items())[:5]))
    assert not adapter.guess_mapping(partial, session)[1].confident  # too few lengths match


def test_detach_key(bn, view, session):
    controller = adapter.TraceController()
    controller.attach(view, session)
    assert not controller.detach_key("unknown")
    assert controller.detach_key(adapter.view_key(view)) and controller.session(view) is None


def test_listeners_on_objects_are_weak(bn, view, session):
    import gc

    controller = adapter.TraceController()
    calls = []

    class Widget:
        def changed(self, bv):
            calls.append(bv)

    widget = Widget()
    controller.add_listener(widget.changed)
    controller.add_listener(widget.changed)
    controller.add_listener(calls.append)
    controller.attach(view, session)
    assert calls == [view, view]  # the method once, the plain callable once
    del widget
    gc.collect()
    controller.detach(view)
    assert calls == [view, view, view] and len(controller._listeners) == 1
    controller.remove_listener(calls.append)
    assert controller._listeners == []


def test_instruction_verifier_decodes_in_the_architecture_of_the_code(bn):
    """ARM ELF views default to ARMv7: Thumb code must be decoded as Thumb-2, not as A32."""
    lengths = {0x8000: {"armv7": 4, "thumb2": 2}, 0x9000: {"armv7": 4, "thumb2": 2}, 0xA000: {"armv7": 4}}
    bv = bn.BinaryView(start=0x8000, length=0x4000, arch="armv7", instruction_lengths=lengths)
    bv.add_function(0x8000, 0x100, arch="thumb2")
    bv.add_function(0xA000, 0x100)  # an ARM function
    verify = adapter.instruction_verifier(bv)
    assert verify(0x8000, 2) and not verify(0x8000, 4)  # inside a Thumb function
    assert verify(0xA000, 4) and not verify(0xA000, 2)  # inside an ARM function
    assert verify(0x9000, 2) and verify(0x9000, 4)  # no function: either ARMv7 or its Thumb-2
    x86 = bn.BinaryView(start=0x401000, arch="x86", instruction_lengths={0x401000: {"x86": 3}})
    assert adapter._decoding_architectures(x86, 0x401000) == [None]  # x86 associates no other architecture
    assert adapter.instruction_verifier(x86)(0x401000, 3)

    class Odd:
        arch = None

        def get_functions_containing(self, address):
            raise RuntimeError("analysis not ready")

        def get_instruction_length(self, address, arch=None):
            return 2

    assert adapter._decoding_architectures(Odd(), 0x10) == [None] and adapter.instruction_verifier(Odd())(0x10, 2)
