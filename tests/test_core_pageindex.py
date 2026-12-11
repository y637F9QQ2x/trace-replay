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
