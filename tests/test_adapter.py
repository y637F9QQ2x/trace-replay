"""The Binary Ninja glue, against the fake API."""

from __future__ import annotations

import json
import os

import pytest

from helpers import open_fixture, open_text
from trace_replay import bn_adapter as adapter
from trace_replay.core.bookmarks import MAX_BOOKMARKS, MAX_NOTE, Bookmarks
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


def test_parse_address_prefers_a_symbol_over_a_hex_reading(bn, session):
    """``add``, ``_add`` and ``face`` are hex digits too: a symbol of that name wins, as in Binary Ninja."""
    bv = bn.BinaryView(start=0x400000, length=0x10000, arch="x86",
                       symbols={"main": 0x401000, "add": 0x401100, "_add": 0x401200, "face": 0x401300})
    assert adapter.parse_address(bv, "add") == 0x401100
    assert adapter.parse_address(bv, "_add") == 0x401200
    assert adapter.parse_address(bv, " face ") == 0x401300
    slid = TraceSession(session.db, AddressMap(0x1000))
    assert adapter.parse_address(bv, "_add", 0, slid) == 0x401200 - 0x1000  # a binary address, mapped to the trace
    assert adapter.parse_address(bv, "0xadd") == 0xADD and adapter.parse_address(bv, "0XFACE") == 0xFACE
    assert adapter.parse_address(bv, "#2781") == 2781  # explicit numbers never look up symbols
    assert adapter.parse_address(bv, "beef") == 0xBEEF and adapter.parse_address(bv, "dead_beef") == 0xDEADBEEF

    class Broken:
        def get_symbols_by_name(self, name):
            raise RuntimeError("analysis not ready")

    assert adapter.parse_address(Broken(), "add") == 0xADD

    class Odd:
        def __init__(self, address):
            self.address = address

    class Strange:
        def get_symbols_by_name(self, name):
            return [Odd(-1), Odd(1 << 64), Odd("x"), type("Gone", (), {"address": property(lambda s: 1 // 0)})(),
                    Odd(0x1234)]

    assert adapter.parse_address(Strange(), "add") == 0x1234  # the first usable address

    class Empty:
        def get_symbols_by_name(self, name):
            return None

    assert adapter.parse_address(Empty(), "add") == 0xADD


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


def test_pruning_crafted_state_is_linear(view, session, monkeypatch):
    """Removing the least recently used entries one min() scan at a time took hours for 100,000 entries."""
    import time

    traces = {f"trace{index:06d}": {"path": f"/t/{index}", "used": index % 997} for index in range(50_000)}
    view.metadata[adapter.METADATA_KEY] = json.dumps({"format": 1, "traces": traces, "last": None})
    ranked = []
    original = adapter._used
    monkeypatch.setattr(adapter, "_used", lambda entry: ranked.append(1) or original(entry))
    started = time.monotonic()
    adapter.remember_trace(view, session)
    elapsed = time.monotonic() - started
    if os.environ.get("TRACE_REPLAY_PERF"):
        assert elapsed < 30  # an algorithmic bound, not a benchmark (opt-in: shared CI runners vary)
    assert len(ranked) <= len(traces)  # each entry is ranked once, not once per entry dropped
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


def test_a_used_counter_past_any_bound_does_not_block_saving(bn, view, session):
    """A 4,300-digit "used" made every later save fail (its successor cannot be written as JSON)."""
    huge = "9" * 4300
    view.metadata[adapter.METADATA_KEY] = (
        '{"format": 1, "traces": {"crafted": {"path": "/x", "slide": 0, "used": ' + huge + '}}, "last": "crafted"}')
    adapter.remember_trace(view, session)
    assert not bn.logged("warn", "could not save the trace state")
    assert adapter.last_trace_path(view) == "/t/frame.trace"
    traces = adapter.load_state(view)["traces"]
    assert traces[session.db.source_fingerprint]["used"] == 1  # the crafted counter ranks as 0
    session.toggle_bookmark("later")  # nothing attached: the session only
    adapter.remember_trace(view, session)
    assert adapter.remembered(view, session.db.source_fingerprint)["bookmarks"]["bookmarks"] == [[0, "later"]]
    assert adapter._used({"used": 1 << 62}) == 0 and adapter._used({"used": 2.0}) == 0
    assert adapter._used({"used": True}) == 0 and adapter._used({"used": (1 << 62) - 1}) == (1 << 62) - 1


def test_the_newest_trace_is_kept_when_crafted_counters_reach_the_cap(view, session, monkeypatch):
    monkeypatch.setattr(adapter, "MAX_REMEMBERED_TRACES", 2)
    top = adapter.MAX_USED - 1
    adapter.save_state(view, {"format": 1, "traces": {"a": {"path": "/a", "used": top}, "b": {"path": "/b", "used": top}},
                              "last": "a"})
    adapter.remember_trace(view, session)
    traces = adapter.load_state(view)["traces"]
    assert session.db.source_fingerprint in traces and len(traces) == 2
    assert traces[session.db.source_fingerprint]["used"] == top


def _worst_entry(bookmarks: int, index: int = 0) -> tuple:
    """A key and an entry at every limit, as remember_trace writes them: the longest key and path, the
    largest numbers, and ``bookmarks`` bookmarks whose notes are as long as allowed, all made of a
    character JSON escapes the most (one outside the BMP: two \\uXXXX escapes)."""
    marks = Bookmarks()
    for number in range(bookmarks):
        assert marks.add((1 << 64) - 1 - number, "\U0001f600" * (MAX_NOTE + 100))  # notes are cut to MAX_NOTE
    entry = {"path": "\U0001f600" * adapter.MAX_PATH_CHARS, "slide": (1 << 64) - 1,
             "bookmarks": marks.to_json(), "used": adapter.MAX_USED - 1}
    return f"{(1 << 64) - 1 - index}:{'f' * 40}", entry


def test_the_size_cap_covers_the_largest_state_any_release_writes():
    """The cap was 4 MiB, below what the bookmark limits let every release write (about 1.9 GB)."""
    key, entry = _worst_entry(1)
    assert len(key) == adapter._KEY_CHARS
    assert len(json.dumps(entry["bookmarks"]["bookmarks"][0])) + len(", ") == adapter._BOOKMARK_CHARS
    sizes = []
    for count in (0, 1, 2, 3):
        key, entry = _worst_entry(count)
        written = len(json.dumps({key: entry})) - len("{}") + len(", ")  # '"key": {...}, ' inside the traces
        assert written <= adapter._ENTRY_CHARS + count * adapter._BOOKMARK_CHARS
        sizes.append(written)
    assert sizes[2] - sizes[1] == sizes[3] - sizes[2] == adapter._BOOKMARK_CHARS  # each bookmark adds exactly that
    # Every remembered trace at every limit with one bookmark; each further bookmark adds _BOOKMARK_CHARS.
    traces = dict(_worst_entry(1, index) for index in range(adapter.MAX_REMEMBERED_TRACES))
    text = json.dumps({"format": 1, "traces": traces, "last": key})
    largest = len(text) + adapter.MAX_REMEMBERED_TRACES * (MAX_BOOKMARKS - 1) * adapter._BOOKMARK_CHARS
    assert largest <= adapter.MAX_STATE_CHARS
    assert adapter.MAX_STATE_CHARS - largest < adapter.MAX_STATE_CHARS // 1000  # a bound, not a guess


def test_state_saved_by_an_earlier_release_past_4_mib_is_read_and_kept(bn, view, session):
    """1.0.3 had no size cap: its 5 MB state was read as no state at all, and the next save kept only the new trace."""
    note = "n" * MAX_NOTE
    heavy = {"path": "/t/heavy.trace", "slide": 0x1000, "used": 1,
             "bookmarks": {"format": 1, "bookmarks": [[step, note] for step in range(MAX_BOOKMARKS)]}}
    kana = {"path": "/t/kana.trace", "slide": 0, "used": 2,  # JSON escapes each character to \uXXXX
            "bookmarks": {"format": 1, "bookmarks": [[step, "\u30c8" * MAX_NOTE] for step in range(1500)]}}
    light = {"path": "/t/light.trace", "slide": 0, "used": 3, "bookmarks": {"format": 1, "bookmarks": [[1, "x"]]}}
    old = {"format": 1, "traces": {"heavy": heavy, "kana": kana, "light": light}, "last": "light"}
    text = json.dumps(old)  # as 1.0.3 wrote it
    assert len(text) > 2 * (4 << 20) and len(json.dumps({"format": 1, "traces": {"kana": kana}})) > 4 << 20
    view.metadata[adapter.METADATA_KEY] = text
    assert adapter.last_trace_path(view) == "/t/light.trace" and adapter.has_saved_trace(view)
    assert adapter.remembered(view, "light") == light and adapter.remembered(view, "heavy") == heavy
    assert adapter.remembered(view, "kana") == kana
    session.bookmarks.add(2, "mine")
    adapter.remember_trace(view, session)
    traces = adapter.load_state(view)["traces"]
    assert set(traces) == {"heavy", "kana", "light", session.db.source_fingerprint}
    assert traces["heavy"] == heavy and traces["kana"] == kana and traces["light"] == light  # nothing dropped
    assert traces[session.db.source_fingerprint]["bookmarks"]["bookmarks"] == [[2, "mine"]]
    assert adapter.last_trace_path(view) == "/t/frame.trace"
    assert not bn.logged("warn")


def test_bookmarks_at_the_limits_are_all_saved_and_restored(bn, view):
    """10,000 bookmarks with 500-character notes (5 MB of JSON) were all dropped when the trace was saved."""
    db = open_text("eax=0x0,esp=0x1000,eip=0x401000\n" + "eip=0x401001\n" * 11_999)
    assert db.step_count == 12_000
    session = TraceSession(db, AddressMap(0, [(0x400000, 0x410000)]), "/t/long.trace")
    for step in range(MAX_BOOKMARKS):
        assert session.bookmarks.add(step, f"{step:05d} " + "n" * MAX_NOTE)  # cut to MAX_NOTE characters
    assert not session.bookmarks.add(MAX_BOOKMARKS, "one too many")
    adapter.remember_trace(view, session)
    assert len(view.metadata[adapter.METADATA_KEY]) > 5_000_000
    assert not bn.logged("warn")
    fresh = TraceSession(db, AddressMap(0, [(0x400000, 0x410000)]))
    assert adapter.restore_into(view, fresh)
    assert len(fresh.bookmarks) == MAX_BOOKMARKS and list(fresh.bookmarks) == list(session.bookmarks)
    assert fresh.bookmarks.note(9999) == "09999 " + "n" * (MAX_NOTE - 6)


def test_saved_state_over_the_size_cap_is_not_parsed_and_left_unchanged(bn, view, session, monkeypatch):
    """No release writes more than MAX_STATE_CHARS: a longer state is not parsed (it is untrusted), and
    saving leaves it unchanged (as for a newer format) instead of replacing it with the current trace alone."""
    text = json.dumps({"format": 1, "traces": {"k": {"path": "/x", "used": 1, "note": "x" * 5000}}, "last": "k"})
    view.metadata[adapter.METADATA_KEY] = text
    monkeypatch.setattr(adapter, "MAX_STATE_CHARS", len(text))  # at the cap: read
    assert adapter.last_trace_path(view) == "/x"
    monkeypatch.setattr(adapter, "MAX_STATE_CHARS", len(text) - 1)  # one character over: not parsed
    parsed = []
    original = adapter.json.loads
    monkeypatch.setattr(adapter.json, "loads", lambda raw, *args, **kwargs: parsed.append(len(raw)) or original(raw))
    assert adapter.load_state(view) == {"format": 1, "traces": {}, "last": None}
    assert adapter.last_trace_path(view) is None and not adapter.has_saved_trace(view)
    assert not adapter.restore_into(view, session)
    assert parsed == []
    adapter.remember_trace(view, session)
    assert view.metadata[adapter.METADATA_KEY] == text  # left as it is, not wiped
    assert bn.logged("warn", "is longer than Tenet Trace Explorer writes; it is left unchanged")
    session.toggle_bookmark("x")  # nothing attached: the session only
    adapter.remember_trace(view, session)
    assert view.metadata[adapter.METADATA_KEY] == text and parsed == []


def test_saved_state_is_kept_under_the_size_cap(bn, view, session, monkeypatch):
    """State this extension did not write may be just under the cap: the least recently used other traces lose
    their bookmarks first, then their entries; the current trace keeps all of its own."""
    monkeypatch.setattr(adapter, "MAX_STATE_CHARS", 4000)
    note = "n" * 300
    others = {f"other{used}": {"path": f"/t/{used}", "slide": 0, "used": used,
                               "bookmarks": {"format": 1, "bookmarks": [[1, note], [2, note]]}} for used in range(1, 6)}
    saved = {"format": 1, "traces": others, "last": None}
    assert len(json.dumps(saved)) < 4000  # readable as it is
    adapter.save_state(view, saved)
    session.bookmarks.add(3, "mine " + note)
    session.bookmarks.add(4, "also " + note)
    adapter.remember_trace(view, session)  # one more trace with long notes: past the cap
    text = view.metadata[adapter.METADATA_KEY]
    assert len(text) <= 4000
    traces = adapter.load_state(view)["traces"]
    key = session.db.source_fingerprint
    assert traces[key]["bookmarks"] == session.bookmarks.to_json()  # all of them, with their notes
    assert set(traces) == set(others) | {key}  # entries stay while dropping bookmarks fits
    kept = [name for name in others if "bookmarks" in traces[name]]
    assert kept and kept == sorted(kept, key=lambda name: others[name]["used"])[-len(kept):]  # the newest keep them
    assert "bookmarks" not in traces["other1"]
    # Room for the current trace only: the others go, the least recently used first.
    alone = bn.BinaryView()
    adapter.remember_trace(alone, session)
    room = len(alone.metadata[adapter.METADATA_KEY]) + 10
    monkeypatch.setattr(adapter, "MAX_STATE_CHARS", room)
    small = {name: {"path": entry["path"], "slide": 0, "used": entry["used"]} for name, entry in others.items()}
    adapter.save_state(view, {"format": 1, "traces": small, "last": "other5"})
    assert len(view.metadata[adapter.METADATA_KEY]) <= room  # readable as it is
    adapter.remember_trace(view, session)
    assert len(view.metadata[adapter.METADATA_KEY]) <= room
    traces = adapter.load_state(view)["traces"]
    assert list(traces) == [key] and traces[key]["bookmarks"] == session.bookmarks.to_json()
    assert adapter.last_trace_path(view) == "/t/frame.trace"
    assert not bn.logged("warn")


def test_the_current_trace_loses_only_the_notes_and_bookmarks_that_do_not_fit(bn, session, monkeypatch):
    """When the current trace alone was past the cap, every one of its bookmarks was dropped."""
    for step in range(10):
        session.bookmarks.add(step, f"{step} " + "n" * 300)
    key = session.db.source_fingerprint
    full = session.bookmarks.to_json()["bookmarks"]
    saving = len(json.dumps(full[0][1])) - len('""')  # what dropping one note saves

    def saved(cap: int):
        monkeypatch.setattr(adapter, "MAX_STATE_CHARS", cap)
        bv = bn.BinaryView()
        adapter.remember_trace(bv, session)
        text = bv.metadata.get(adapter.METADATA_KEY)
        if text is None:
            return None
        assert len(text) <= cap
        fresh = TraceSession(session.db, AddressMap(0, [(0x400000, 0x410000)]))
        assert adapter.restore_into(bv, fresh)
        return [[mark.step, mark.note] for mark in fresh.bookmarks]

    whole = bn.BinaryView()
    monkeypatch.setattr(adapter, "MAX_STATE_CHARS", 1 << 30)
    adapter.remember_trace(whole, session)
    length = len(whole.metadata[adapter.METADATA_KEY])
    assert saved(length) == full and not bn.logged("warn")
    assert saved(length - 1) == full[:9] + [[9, ""]]  # one note short: the last note goes, every bookmark stays
    assert bn.logged("warn", "the notes of the last 1 were not saved")
    assert saved(length - saving * 3 + saving // 2) == full[:7] + [[step, ""] for step in range(7, 10)]
    assert bn.logged("warn", "the notes of the last 3 were not saved")
    without_notes = length - 10 * saving
    assert saved(without_notes) == [[step, ""] for step in range(10)]
    assert saved(without_notes - 1) == [[step, ""] for step in range(9)]  # then the last bookmarks, as few as fit
    assert bn.logged("warn", "the last 1 and the notes of the others were not saved")
    per_bookmark = len(json.dumps([0, ""])) + len(", ")
    assert saved(without_notes - 4 * per_bookmark + 1) == [[step, ""] for step in range(6)]
    assert bn.logged("warn", "the last 4 and the notes of the others were not saved")
    assert saved(200) is None  # not even the path fits: nothing is written rather than state past the cap
    assert bn.logged("warn", "the path of this trace is too long to save")


def test_reload_validity_parses_the_saved_state_once_per_view(bn, view, session, monkeypatch):
    reads = []
    original = adapter._read_state
    monkeypatch.setattr(adapter, "_read_state", lambda bv: reads.append(bv) or original(bv))
    assert not adapter.has_saved_trace(view)
    for _ in range(100):
        assert not adapter.has_saved_trace(view)
    assert len(reads) == 1
    adapter.remember_trace(view, session)  # saving forgets the answer
    reads.clear()
    assert adapter.has_saved_trace(view) and adapter.has_saved_trace(view) and len(reads) == 1
    raw = bn.BinaryView()
    raw.file, raw.view_type = view.file, "Raw"  # another view of the same file has its own metadata
    assert not adapter.has_saved_trace(raw) and adapter.has_saved_trace(view)

    class Detached:
        """No file: nothing to remember the answer by, so it is read each time."""

        metadata: dict = {}

        def query_metadata(self, key):
            return self.metadata[key]

    detached = Detached()
    reads.clear()
    assert not adapter.has_saved_trace(detached) and not adapter.has_saved_trace(detached)
    assert len(reads) == 2


def test_an_answer_read_while_the_state_was_saved_is_not_kept(view, session, monkeypatch):
    memo = adapter._SAVED_TRACE
    key = adapter._memo_key(view)
    _, generation = memo.get(key)
    adapter.remember_trace(view, session)  # saved meanwhile
    memo.put(key, False, generation)  # the stale answer read before the save
    assert memo.get(key)[0] is None and adapter.has_saved_trace(view)
    monkeypatch.setattr(adapter, "MAX_MEMO_FILES", 2)
    for _ in range(3):
        adapter.has_saved_trace(type(view)())
    assert len(memo._answers) == 2


def test_restore_saved_reports_whether_the_slide_was_restored(view, session):
    key = session.db.source_fingerprint
    for damaged in ("0x0ff0000", -4, 1 << 64, 2.5, None, True):
        view.metadata[adapter.METADATA_KEY] = json.dumps(
            {"format": 1, "traces": {key: {"path": "/x", "slide": damaged, "used": 1,
                                           "bookmarks": {"format": 1, "bookmarks": [[2, "kept"]]}}}, "last": key})
        fresh = TraceSession(session.db, AddressMap(0, [(0x400000, 0x410000)]))
        assert adapter.restore_saved(view, fresh) == (True, False)
        assert fresh.address_map.slide == 0 and fresh.bookmarks.note(2) == "kept"  # the bookmarks still apply
    view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {key: {"path": "/x", "slide": 0x2000, "used": 1}}, "last": key})
    fresh = TraceSession(session.db, AddressMap(0, [(0x400000, 0x410000)]))
    assert adapter.restore_saved(view, fresh) == (True, True) and fresh.address_map.slide == 0x2000
    view.metadata.clear()
    assert adapter.restore_saved(view, fresh) == (False, False)


def test_run_on_main_thread(bn, monkeypatch):
    seen = []
    assert adapter.run_on_main_thread(lambda value: seen.append(bn.is_main_thread()) or value * 2, 21) == 42
    assert seen == [True] and bn.main_thread_calls == []  # already on the main thread: run in place
    bn.set_main_thread(False)
    assert adapter.run_on_main_thread(lambda: seen.append(bn.is_main_thread()) or "done") == "done"
    assert seen == [True, True] and len(bn.main_thread_calls) == 1 and not bn.is_main_thread()

    def broken():
        raise KeyError("raised on the main thread")

    with pytest.raises(KeyError, match="raised on the main thread"):
        adapter.run_on_main_thread(broken)
    monkeypatch.setattr(bn, "execute_on_main_thread_and_wait", lambda func: None)  # never ran
    with pytest.raises(RuntimeError, match="did not run"):
        adapter.run_on_main_thread(lambda: 1)


def test_is_main_thread_and_posting(bn, monkeypatch):
    assert adapter.is_main_thread()
    bn.set_main_thread(False)
    assert not adapter.is_main_thread()

    def broken():
        raise RuntimeError("no core")

    monkeypatch.setattr(bn, "is_main_thread", broken)
    assert adapter.is_main_thread()  # cannot tell: assume the caller knows best
    monkeypatch.undo()
    ran = []
    adapter.post_to_main_thread(lambda: ran.append(bn.is_main_thread()))
    assert ran == [True]

    def failing():
        raise ValueError("widget gone")

    adapter.post_to_main_thread(failing)
    assert bn.logged("error", "a trace view failed to update")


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


def test_bookmarks_that_were_not_restored_are_reported_and_kept(bn, view, session):
    """Bookmarks past the end of the trace (or damaged) were dropped without a word on restore,
    and the save that follows overwrote the saved ones for good."""
    key = session.db.source_fingerprint
    far = session.step_count + 5
    saved = {"format": 1, "bookmarks": [[1, "one"], [far, "later"], ["x"], [far, "again"]]}
    view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {key: {"path": "/t/frame.trace", "slide": 0, "bookmarks": saved, "used": 1}},
         "last": key})
    fresh = TraceSession(session.db, AddressMap(0, [(0x400000, 0x410000)]), "/t/frame.trace")
    assert adapter.restore_into(view, fresh)
    assert [mark.step for mark in fresh.bookmarks] == [1]
    assert bn.logged("warn", "at least 3 saved bookmarks of this trace were not restored")
    fresh.bookmarks.add(2, "two")
    fresh.bookmarks.remove(1)
    adapter.remember_trace(view, fresh)
    kept = adapter.remembered(view, key)["bookmarks"]
    assert kept == {"format": 1, "bookmarks": [[2, "two"], [far, "later"]]}  # the damaged entry is gone
    adapter.remember_trace(view, fresh)  # saving again does not repeat them
    assert adapter.remembered(view, key)["bookmarks"] == kept


def test_bookmarks_of_a_newer_format_are_left_unchanged(bn, view, session):
    key = session.db.source_fingerprint
    newer = {"format": 2, "bookmarks": {"tree": [1, 2, 3]}}
    view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {key: {"path": "/t/frame.trace", "slide": 0, "bookmarks": newer, "used": 1}},
         "last": key})
    assert adapter.restore_into(view, session) and len(session.bookmarks) == 0
    assert bn.logged("warn", "bookmarks were saved by a newer Tenet Trace Explorer; they were not restored")
    session.bookmarks.add(3, "mine")
    adapter.remember_trace(view, session)
    assert adapter.remembered(view, key)["bookmarks"] == newer
    assert bn.logged("warn", "the bookmarks of this session were not saved")
    entry = {"bookmarks": {"format": 2, "bookmarks": [1, "x", [2]]}}
    adapter._trim_bookmarks(entry, 10_000)  # not this release's format: not trimmed (and no crash)
    assert entry == {"bookmarks": {"format": 2, "bookmarks": [1, "x", [2]]}}
