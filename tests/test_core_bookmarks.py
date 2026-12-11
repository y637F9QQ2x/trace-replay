"""Bookmarks: ordering, notes, limits and their saved form."""

from __future__ import annotations

import pytest

from trace_replay.core import bookmarks as module
from trace_replay.core.bookmarks import MAX_NOTE, Bookmark, Bookmarks


def test_add_remove_and_order():
    marks = Bookmarks([(30, "c"), Bookmark(10, "a"), (20,)])
    assert [mark.step for mark in marks] == [10, 20, 30]
    assert len(marks) == 3 and 20 in marks and 21 not in marks
    assert marks.note(20) == "" and marks.note(99) is None
    assert marks.add(20, "  two\n words  ")
    assert marks.note(20) == "two words"
    assert marks.remove(20) and not marks.remove(20)
    marks.clear()
    assert len(marks) == 0


def test_neighbours():
    marks = Bookmarks([(10, ""), (20, ""), (30, "")])
    assert marks.next_after(10).step == 20 and marks.next_after(30) is None
    assert marks.prev_before(10) is None and marks.prev_before(25).step == 20
    assert marks.next_after(-5).step == 10


def test_validation_and_limits(monkeypatch):
    marks = Bookmarks()
    for bad in (-1, 1.0, "3", True):
        with pytest.raises(ValueError):
            marks.add(bad)
    assert len(Bookmarks([(1, "x" * (MAX_NOTE + 50))]).note(1)) == MAX_NOTE
    monkeypatch.setattr(module, "MAX_BOOKMARKS", 2)
    limited = Bookmarks()
    assert limited.add(1) and limited.add(2) and not limited.add(3)
    assert limited.add(2, "updated") and limited.note(2) == "updated"


def test_json_round_trip_and_damage():
    marks = Bookmarks([(5, "five"), (1, "one")])
    data = marks.to_json()
    assert data == {"format": 1, "bookmarks": [[1, "one"], [5, "five"]]}
    assert [(m.step, m.note) for m in Bookmarks.from_json(data)] == [(1, "one"), (5, "five")]
    assert len(Bookmarks.from_json(data, step_count=3)) == 1
    for damaged in (None, [], {"format": 2, "bookmarks": []}, {"format": 1, "bookmarks": "x"}):
        assert len(Bookmarks.from_json(damaged)) == 0
    mixed = {"format": 1, "bookmarks": [[1, "ok"], [2], ["3", "x"], [-1, "x"], [4, 5], "x", (6, "tuple")]}
    assert [(m.step, m.note) for m in Bookmarks.from_json(mixed)] == [(1, "ok"), (6, "tuple")]
