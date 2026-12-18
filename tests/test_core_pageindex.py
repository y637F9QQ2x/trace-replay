"""The page index: transposition into page-major order and the lookups."""

from __future__ import annotations

import random
from array import array

import pytest

from trace_replay.core.errors import CacheError
from trace_replay.core.pageindex import PageIndex
from trace_replay.core.store import U32, U64


def build(entries: list, columns: int = 2) -> PageIndex:
    """``entries``: (seg, page, masks...) in segment-major order."""
    pages = array(U64, [entry[1] for entry in entries])
    segs = array(U32, [entry[0] for entry in entries])
    masks = [array(U64, [entry[2 + column] for entry in entries]) for column in range(columns)]
    return PageIndex.build(pages, segs, masks)


def test_transposition_keeps_segments_sorted_per_page():
    rng = random.Random(4)
    entries = []
    for seg in range(50):
        for page in sorted(rng.sample(range(20), rng.randrange(1, 6))):
            entries.append((seg, page, rng.getrandbits(64) | 1, rng.getrandbits(64)))
    index = build(entries)
    index.check(50)
    assert index.entry_count == len(entries)
    assert list(index.pages) == sorted({page for _, page, _, _ in entries})
    for page in index.pages:
        start, stop = index.span(page)
        expected = [(seg, r, w) for seg, p, r, w in entries if p == page]
        got = [(index.segs[i], index.masks[0][i], index.masks[1][i]) for i in range(start, stop)]
        assert got == expected
        assert list(index.page_segments(page)) == [seg for seg, _, _ in expected]


def _reference(entries: list) -> tuple:
    """The page-major transposition written the obvious way: ``(pages, starts, segs, masks)``."""
    pages = sorted({page for _, page, _, _ in entries})
    starts, segs, reads, writes = [0], [], [], []
    for page in pages:
        for seg, entry_page, read, write in entries:
            if entry_page == page:
                segs.append(seg)
                reads.append(read)
                writes.append(write)
        starts.append(len(segs))
    return pages, starts, segs, [reads, writes]


def test_transposition_matches_a_reference_on_random_columns():
    rng = random.Random(2024)
    for _ in range(2000):
        entries = []
        for seg in range(rng.randrange(0, 12)):
            pool = rng.choice((range(4), range(64), range(1 << 52, (1 << 52) + 5)))
            for page in sorted(rng.sample(pool, rng.randrange(0, min(5, len(pool)) + 1))):
                entries.append((seg, page, rng.getrandbits(64), rng.getrandbits(64)))
        index = build(entries)
        index.check(12)
        pages, starts, segs, masks = _reference(entries)
        assert list(index.pages) == pages and list(index.starts) == starts and list(index.segs) == segs
        assert [list(column) for column in index.masks] == masks


def test_check_requires_ascending_segments_within_each_page():
    def index(segs: list) -> PageIndex:
        return PageIndex(array(U64, [5]), array(U64, [0, len(segs)]), array(U32, segs), (array(U64, [1] * len(segs)),))

    index([1, 3]).check(4)
    with pytest.raises(CacheError, match="not ascending"):
        index([3, 1]).check(4)
    with pytest.raises(CacheError, match="not ascending"):
        index([2, 2]).check(4)
    with pytest.raises(CacheError, match="does not exist"):
        index([1, 4]).check(4)
    two_pages = PageIndex(array(U64, [5, 6]), array(U64, [0, 2, 4]), array(U32, [0, 3, 1, 2]), (array(U64, [1] * 4),))
    two_pages.check(4)  # the order starts again on each page


def test_lookups():
    index = build([(0, 5, 1, 0), (2, 5, 2, 4), (2, 9, 8, 0), (7, 5, 16, 32)])
    assert index.span(5) == (0, 3)
    assert index.span(9) == (3, 4)
    assert index.span(6) == (0, 0)
    assert index.span(100) == (0, 0)
    assert index.first_at_or_after(5, 1) == (1, 3)
    assert index.first_at_or_after(5, 8) == (3, 3)
    assert index.last_at_or_before(5, 6) == (1, 0)
    assert index.last_at_or_before(5, 0) == (0, 0)
    entry, start = index.last_at_or_before(6, 3)
    assert entry < start
    assert index.mask(1, 1) == 2 and index.mask(1, 2) == 4 and index.mask(1, 3) == 6 and index.mask(1, 0) == 0
    assert index.page_segments(6) is None


def test_single_mask_column():
    index = build([(0, 1, 3), (1, 1, 4)], columns=1)
    assert index.mask(0, 1) == 3 and index.mask(1, 3) == 4


def test_empty_index():
    index = build([])
    index.check(1)
    assert index.span(0) == (0, 0) and index.entry_count == 0


def test_check_rejects_inconsistent_indexes():
    good = build([(0, 5, 1, 0), (1, 6, 1, 0)])
    with pytest.raises(CacheError, match="does not exist"):
        good.check(1)
    bad = PageIndex(array(U64, [6, 5]), array(U64, [0, 1, 2]), array(U32, [0, 0]), (array(U64, [1, 1]),))
    with pytest.raises(CacheError, match="not sorted"):
        bad.check(1)
    bad = PageIndex(array(U64, [5, 6]), array(U64, [0, 2, 1]), array(U32, [0]), (array(U64, [1]),))
    with pytest.raises(CacheError, match="not ascending"):
        bad.check(1)
    bad = PageIndex(array(U64, [5]), array(U64, [0, 2]), array(U32, [0]), (array(U64, [1]),))
    with pytest.raises(CacheError, match="offsets"):
        bad.check(1)
    bad = PageIndex(array(U64, [5]), array(U64, [1, 1]), array(U32, [0]), (array(U64, [1]),))
    with pytest.raises(CacheError, match="offsets"):
        bad.check(1)
    bad = PageIndex(array(U64, [5]), array(U64, [0]), array(U32, []), ())
    with pytest.raises(CacheError, match="offsets"):
        bad.check(1)
    bad = PageIndex(array(U64, [5]), array(U64, [0, 1]), array(U32, [0]), (array(U64, []),))
    with pytest.raises(CacheError, match="columns"):
        bad.check(1)


def test_build_polls_cancellation_in_both_passes():
    """Near the entry cap the transposition takes minutes: Cancel must reach it."""
    from trace_replay.core.errors import Cancelled
    from trace_replay.core.pageindex import POLL_ENTRIES

    count = POLL_ENTRIES + 1
    pages = array(U64, [entry % 7 for entry in range(count)])
    segs = array(U32, [entry // 7 for entry in range(count)])
    masks = [array(U64, [1] * count)]
    for stop_at in (1, 2, 3, 4):  # each poll of the first pass, then of the second
        calls = []

        def cancelled():
            calls.append(None)
            return len(calls) == stop_at

        with pytest.raises(Cancelled):
            PageIndex.build(pages, segs, masks, cancelled)
        assert len(calls) == stop_at
    calls = []
    index = PageIndex.build(pages, segs, masks, lambda: bool(calls.append(None)))
    assert len(calls) == 4 and len(index.segs) == count


class CountingColumn:
    """A page column that counts the entries read from it (one C-level pass over it reads them all)."""

    def __init__(self, values: array) -> None:
        self.values = values
        self.read = 0

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index):
        part = self.values[index]
        self.read += len(part) if isinstance(index, slice) else 1
        return part

    def __iter__(self):
        for value in self.values:
            self.read += 1
            yield value


def test_the_first_pass_reads_one_window_before_each_poll(monkeypatch):
    """``sorted(set(page_column))`` ran over the whole column (16M entries) before the first poll, holding the GIL."""
    from trace_replay.core import pageindex
    from trace_replay.core.errors import Cancelled

    monkeypatch.setattr(pageindex, "POLL_ENTRIES", 1000)
    count = 50_000
    column = CountingColumn(array(U64, [(entry * 7919) % 20_011 for entry in range(count)]))
    segs = array(U32, [entry // 10 for entry in range(count)])
    masks = [array(U64, [1] * count)]
    calls = []

    def cancelled():
        calls.append(column.read)
        return len(calls) == 2  # cancelled at the second poll, after the first window

    with pytest.raises(Cancelled):
        PageIndex.build(column, segs, masks, cancelled)
    assert calls == [0, 1000]  # one window of entries between the two polls, not the whole column


def test_many_distinct_pages_are_sorted_in_pieces_and_merged(monkeypatch):
    from trace_replay.core import pageindex
    from trace_replay.core.errors import Cancelled

    monkeypatch.setattr(pageindex, "POLL_ENTRIES", 64)
    rng = random.Random(11)
    count = 5000
    pages = array(U64, [rng.randrange(1 << 40) for _ in range(count)])
    segs = array(U32, sorted(rng.randrange(400) for _ in range(count)))
    masks = [array(U64, [1 << (entry % 64) for entry in range(count)])]
    polls = []
    index = PageIndex.build(pages, segs, masks, lambda: bool(polls.append(None)))
    assert list(index.pages) == sorted(set(pages))
    assert len(polls) >= 3 * (count // 64)  # both passes, and the pieces and the merge in between
    for page in set(pages):
        expected = sorted(seg for seg, entry_page in zip(segs, pages) if entry_page == page)
        assert list(index.page_segments(page)) == expected
    index.check(400)
    first_pass = -(-count // 64)
    for stop_at in (first_pass + 1, first_pass + count // 64 + 2):  # while sorting the pieces, then while merging
        calls = []

        def cancelled():
            calls.append(None)
            return len(calls) == stop_at

        with pytest.raises(Cancelled):
            PageIndex.build(pages, segs, masks, cancelled)
        assert len(calls) == stop_at
