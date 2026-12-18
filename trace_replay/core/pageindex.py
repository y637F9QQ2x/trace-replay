"""The sorted page index: which segments touch which 4 KiB page, and which 64-byte lines of it.

Two indexes are built while a trace is read: one of the instructions executed (one
line mask per entry) and one of the memory accesses (a read mask and a write mask per
entry).  Each is stored page-major in compressed-sparse-row form::

    pages   sorted distinct page numbers (address >> 12)
    starts  len(pages) + 1 offsets into the entry columns
    segs    segment numbers, ascending within each page
    masks   one or two columns of 64-bit line masks (bit i: bytes i*64 .. i*64+63 of the page)

so "the segments that read the line holding address A after segment S" is a binary
search for the page followed by a binary search within its slice.  A query then
decodes only those segments and checks their accesses exactly.
"""

from __future__ import annotations

import bisect
import heapq
import itertools
from array import array
from collections import Counter
from typing import Callable, Optional, Sequence

from .errors import CacheError, Cancelled
from .store import U32, U64

__all__ = ("POLL_ENTRIES", "PageIndex")

POLL_ENTRIES = 1 << 16
"""Entries :meth:`PageIndex.build` transposes between two ``cancelled()`` polls."""


def _poll(cancelled: Optional[Callable[[], bool]]) -> None:
    if cancelled is not None and cancelled():
        raise Cancelled("indexing the trace was cancelled")


def _sorted_pages(pages: Counter, cancelled: Optional[Callable[[], bool]]) -> array:
    """The distinct ``pages`` in ascending order, sorted :data:`POLL_ENTRIES` at a time and merged."""
    if len(pages) <= POLL_ENTRIES:
        return array(U64, sorted(pages))
    distinct = iter(pages)
    pieces = []
    while True:
        piece = sorted(itertools.islice(distinct, POLL_ENTRIES))
        if not piece:
            break
        pieces.append(piece)
        _poll(cancelled)
    result = array(U64)
    for position, page in enumerate(heapq.merge(*pieces)):
        if not position % POLL_ENTRIES:
            _poll(cancelled)
        result.append(page)
    return result


class PageIndex:
    """A page -> segment index with ``len(masks)`` mask columns."""

    __slots__ = ("pages", "starts", "segs", "masks")

    def __init__(self, pages: array, starts: array, segs: array, masks: Sequence[array]) -> None:
        self.pages = pages
        self.starts = starts
        self.segs = segs
        self.masks = tuple(masks)

    @classmethod
    def build(cls, page_column: array, seg_column: array, mask_columns: Sequence[array],
              cancelled: Optional[Callable[[], bool]] = None) -> "PageIndex":
        """Transpose segment-major entries (ascending segment order) into a page-major index.

        The first pass counts the entries of each page a window of :data:`POLL_ENTRIES`
        entries at a time, the distinct pages are sorted in pieces of that size and merged,
        and the second pass places each entry by a binary search of the sorted pages.  No
        single call runs over the whole column (that would hold the interpreter, and the
        user interface, for seconds near the entry cap).  ``cancelled()`` is polled every
        :data:`POLL_ENTRIES` entries of each pass, and between the pieces of the merge
        (:class:`Cancelled`).
        """
        count = len(page_column)
        counts: Counter = Counter()
        for start in range(0, count, POLL_ENTRIES):
            _poll(cancelled)
            counts.update(page_column[start:start + POLL_ENTRIES])
        pages = _sorted_pages(counts, cancelled)
        starts = array(U64, bytes(8 * (len(pages) + 1)))
        for index, page in enumerate(pages):
            starts[index + 1] = starts[index] + counts[page]
        del counts
        cursor = array(U64, starts[:-1]) if len(pages) else array(U64)
        segs = array(U32, bytes(4 * count))
        masks = [array(U64, bytes(8 * count)) for _ in mask_columns]
        for entry in range(count):
            if cancelled is not None and not entry % POLL_ENTRIES and cancelled():
                raise Cancelled("indexing the trace was cancelled")
            slot = bisect.bisect_left(pages, page_column[entry])
            target = cursor[slot]
            cursor[slot] = target + 1
            segs[target] = seg_column[entry]
            for column, source in zip(masks, mask_columns):
                column[target] = source[entry]
        return cls(pages, starts, segs, masks)

    def check(self, segment_count: int) -> None:
        """Structural checks after loading (:class:`CacheError` when inconsistent)."""
        pages, starts = self.pages, self.starts
        if len(starts) != len(pages) + 1 or (len(starts) and starts[0] != 0) or starts[-1] != len(self.segs):
            raise CacheError("the page index offsets are inconsistent")
        if any(len(column) != len(self.segs) for column in self.masks):
            raise CacheError("the page index columns differ in length")
        for index in range(1, len(pages)):
            if pages[index] <= pages[index - 1]:
                raise CacheError("the page index is not sorted")
        for index in range(len(pages)):
            if starts[index + 1] < starts[index]:
                raise CacheError("the page index offsets are not ascending")
        # Lookups bisect within a page's entries and searches stop early on segment order:
        # the segments of each page must be strictly ascending (one entry per segment).
        segs = self.segs
        for index in range(len(pages)):
            previous = -1
            for position in range(starts[index], starts[index + 1]):
                seg = segs[position]
                if seg >= segment_count:
                    raise CacheError("the page index names a segment that does not exist")
                if seg <= previous:
                    raise CacheError("the page index segments are not ascending")
                previous = seg

    @property
    def entry_count(self) -> int:
        return len(self.segs)

    def span(self, page: int) -> tuple:
        """``(start, stop)`` entry indices of ``page`` (an empty span when the page is absent)."""
        index = bisect.bisect_left(self.pages, page)
        if index == len(self.pages) or self.pages[index] != page:
            return 0, 0
        return self.starts[index], self.starts[index + 1]

    def first_at_or_after(self, page: int, seg: int) -> tuple:
        """``(entry, stop)``: the first entry of ``page`` whose segment is >= ``seg``."""
        start, stop = self.span(page)
        return bisect.bisect_left(self.segs, seg, start, stop), stop

    def last_at_or_before(self, page: int, seg: int) -> tuple:
        """``(entry, start)``: the last entry of ``page`` whose segment is <= ``seg`` (entry < start if none)."""
        start, stop = self.span(page)
        return bisect.bisect_right(self.segs, seg, start, stop) - 1, start

    def mask(self, entry: int, kinds: int) -> int:
        """The line mask of ``entry``: column 0 for bit 1 of ``kinds``, column 1 for bit 2."""
        if len(self.masks) == 1:
            return self.masks[0][entry]
        value = 0
        if kinds & 1:
            value |= self.masks[0][entry]
        if kinds & 2:
            value |= self.masks[1][entry]
        return value

    def page_segments(self, page: int) -> Optional[array]:
        """All segments that touch ``page`` (ascending), or None."""
        start, stop = self.span(page)
        if start == stop:
            return None
        return self.segs[start:stop]
