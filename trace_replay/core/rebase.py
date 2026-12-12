"""Mapping trace addresses onto the open binary (rebasing).

A trace records run-time addresses.  When the program was loaded at another base than
the one the binary is analysed at (address space layout randomisation, a PIE loaded at
0x5555...), every address of the main module differs from the binary's by the same
*slide*: ``view address = trace address + slide``.  Code outside the binary (shared
libraries, the kernel) has no counterpart and stays unmapped.

:func:`infer_slide` guesses the slide from the pages the trace executes and the code
ranges of the binary.  A page-aligned slide keeps the low 12 bits of every address, so
candidates are the page-aligned slides that put the executed code inside the binary's
code; each candidate is then checked with instruction lengths taken from the trace
(two consecutive program counters 1..15 bytes apart give the length of the first
instruction), which the caller verifies against its disassembler.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence

from .errors import Cancelled

__all__ = ("MASK64", "AddressMap", "Region", "SlideGuess", "infer_slide", "normalize_ranges", "regions")

MASK64 = (1 << 64) - 1
PAGE = 0x1000
REGION_GAP = 1 << 20
"""Executed pages further apart than this belong to different regions (modules)."""
LENGTH_SAMPLES = 48
"""Instruction-length samples checked per candidate slide."""
ACCEPT_SAMPLES = 24
"""A candidate whose first this-many samples match (90% or better) is taken without looking further."""
UNVERIFIED_CANDIDATES = 256
"""Candidates compared by mapped share alone when there is no way to check instruction lengths."""


def normalize_ranges(ranges: Iterable[tuple]) -> tuple:
    """``(start, end)`` ranges sorted and merged; empty and inverted ranges are dropped."""
    cleaned = sorted((int(start), int(end)) for start, end in ranges if int(end) > int(start))
    merged: list = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _inside(ranges: tuple, starts: tuple, address: int) -> bool:
    index = bisect.bisect_right(starts, address) - 1
    return index >= 0 and address < ranges[index][1]


@dataclass(frozen=True)
class AddressMap:
    """``view address = (trace address + slide) mod 2**64``, inside ``ranges`` (all addresses without ranges)."""

    slide: int = 0
    ranges: tuple = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "slide", int(self.slide) & MASK64)
        object.__setattr__(self, "ranges", normalize_ranges(self.ranges))
        object.__setattr__(self, "_starts", tuple(start for start, _ in self.ranges))

    def to_view(self, address: Optional[int]) -> Optional[int]:
        """The binary's address for a trace address, or None when it falls outside the binary."""
        if address is None:
            return None
        view = (address + self.slide) & MASK64
        if self.ranges and not _inside(self.ranges, self._starts, view):  # type: ignore[attr-defined]
            return None
        return view

    def to_trace(self, view_address: int) -> int:
        """The trace's address for an address of the binary."""
        return (view_address - self.slide) & MASK64

    def maps(self, address: Optional[int]) -> bool:
        return self.to_view(address) is not None

    def maps_page(self, page_address: int) -> bool:
        """Whether any byte of the 4 KiB page at ``page_address`` (a trace address) maps."""
        if not self.ranges:
            return True
        start = (page_address + self.slide) & MASK64
        index = bisect.bisect_right(self._starts, start + PAGE - 1) - 1  # type: ignore[attr-defined]
        return index >= 0 and self.ranges[index][1] > start

    def with_slide(self, slide: int) -> "AddressMap":
        return AddressMap(slide, self.ranges)

    @property
    def signed_slide(self) -> int:
        """The slide as a signed number (a negative slide moves addresses down)."""
        return self.slide - (1 << 64) if self.slide >> 63 else self.slide

    def describe(self) -> str:
        slide = self.signed_slide
        if not slide:
            return "trace addresses match the binary"
        return f"binary address = trace address {'+' if slide > 0 else '-'} {abs(slide):#x}"


@dataclass(frozen=True)
class Region:
    """A run of executed pages: ``[start, end)`` and how many segments execute in it."""

    start: int
    end: int
    weight: int


def regions(pages: Iterable[tuple], gap: int = REGION_GAP) -> list:
    """Group ``(page address, weight)`` pairs into regions, heaviest first."""
    ordered = sorted((int(page), int(weight)) for page, weight in pages)
    found: list = []
    for page, weight in ordered:
        if found and page - found[-1][1] <= gap:
            start, _, total = found[-1]
            found[-1] = (start, page + PAGE, total + weight)
        else:
            found.append((page, page + PAGE, weight))
    return sorted((Region(*item) for item in found), key=lambda region: (-region.weight, region.start))


@dataclass(frozen=True)
class SlideGuess:
    """The best slide found and the evidence for it."""

    slide: int
    mapped: float
    """Share of the executed pages (weighted) that land in the binary's code."""
    verified: int
    """Instruction-length samples that matched the binary."""
    checked: int
    candidates: int

    @property
    def confident(self) -> bool:
        if self.mapped < 0.25:
            return False
        if self.checked:
            return self.verified * 4 >= self.checked * 3
        return self.slide == 0 and self.mapped >= 0.5

    def describe(self) -> str:
        parts = [f"{self.mapped:.0%} of the executed code lands in the binary"]
        if self.checked:
            parts.append(f"{self.verified} of {self.checked} instruction lengths match")
        return ", ".join(parts)


def _mapped_share(pages: Sequence[tuple], total: int, slide: int, ranges: tuple, starts: tuple) -> float:
    if not total:
        return 0.0
    hit = 0
    for page, weight in pages:
        view = (page + slide) & MASK64
        index = bisect.bisect_right(starts, view + PAGE - 1) - 1
        if index >= 0 and ranges[index][1] > view:
            hit += weight
    return hit / total


def _candidates(region: Region, view: tuple, alignment: int, limit: int) -> list:
    """Aligned slides that put ``region`` inside the view range ``view`` (or overlap it, when wider).

    More than ``limit`` candidates are thinned out evenly, keeping both ends.
    """
    if region.end - region.start <= view[1] - view[0]:
        low, high = view[0] - region.start, view[1] - region.end
    else:
        low, high = view[0] - (region.end - PAGE), view[1] - PAGE - region.start
    first = -(-low // alignment) * alignment
    last = (high // alignment) * alignment
    if first > last:
        return []
    count = (last - first) // alignment + 1
    if count <= limit:
        return list(range(first, last + 1, alignment))
    stride = max(alignment, -(-(last - first) // max(1, limit - 1) // alignment) * alignment)
    return sorted(set(range(first, last + 1, stride)) | {last})


def _signed(slide: int) -> int:
    return slide - (1 << 64) if slide >> 63 else slide


def _poll(cancelled: Optional[Callable[[], bool]]) -> None:
    if cancelled is not None and cancelled():
        raise Cancelled("inferring the load address was cancelled")


def _check(slide: int, ranges: tuple, addresses: list, lengths: list,
           verify: Callable[[int, int], bool]) -> tuple:
    """``(verified, checked)``: instruction lengths of the samples that ``slide`` maps into ``ranges``.

    Stops early once the candidate is clearly wrong (four mismatches, more than matches)
    or has been checked :data:`LENGTH_SAMPLES` times.
    """
    signed = _signed(slide)
    checked = verified = 0
    for start, end in ranges:
        low, high = max(0, start - signed), min(1 << 64, end - signed)
        if low >= high:
            continue
        for index in range(bisect.bisect_left(addresses, low), bisect.bisect_left(addresses, high)):
            checked += 1
            try:
                verified += bool(verify((addresses[index] + slide) & MASK64, lengths[index]))
            except Exception:
                pass
            mismatches = checked - verified
            if checked >= LENGTH_SAMPLES or (mismatches >= 4 and mismatches > verified):
                return verified, checked
    return verified, checked


def infer_slide(
    executed_pages: Sequence[tuple],
    view_ranges: Iterable[tuple],
    lengths: Sequence[tuple] = (),
    verify: Optional[Callable[[int, int], bool]] = None,
    alignment: int = PAGE,
    max_candidates: int = 4096,
    cancelled: Optional[Callable[[], bool]] = None,
) -> SlideGuess:
    """The slide that best maps the executed pages onto ``view_ranges``.

    ``executed_pages`` is ``(page address, weight)`` (see
    :meth:`~.tracedb.TraceDB.executed_pages`); ``lengths`` is ``(trace address,
    instruction length)`` (see :meth:`~.tracedb.TraceDB.sample`); ``verify(view address,
    length)`` says whether the binary has an instruction of that length there.

    Candidates are the identity, then the aligned slides that place each of the three
    heaviest regions inside each of the eight widest ranges (at most ``max_candidates``
    in all).  With ``verify``, every candidate is checked with instruction lengths and
    the one with the most matches wins (a candidate that matches the first 24 samples at
    90% or better is taken at once); without it, only the share of executed code that
    lands in the ranges can be compared, for the first candidates.  ``cancelled()`` is
    polled once per candidate (:class:`~.errors.Cancelled`).
    """
    ranges = normalize_ranges(view_ranges)
    pages = [(int(page), int(weight)) for page, weight in executed_pages]
    total = sum(weight for _, weight in pages)
    if not ranges or not pages:
        return SlideGuess(0, 0.0, 0, 0, 0)
    starts = tuple(start for start, _ in ranges)
    candidates = [0]
    seen = {0}
    widest = sorted(ranges, key=lambda item: item[0] - item[1])[:8]
    for region in regions(pages)[:3]:
        for view in widest:
            for slide in _candidates(region, view, alignment, max_candidates):
                slide &= MASK64
                if slide not in seen and len(candidates) < max_candidates:
                    seen.add(slide)
                    candidates.append(slide)
    if verify is None or not lengths:
        scored = []
        for order, slide in enumerate(candidates[:UNVERIFIED_CANDIDATES]):
            _poll(cancelled)
            scored.append((_mapped_share(pages, total, slide, ranges, starts), -order, slide))
        share, _, slide = max(scored)
        return SlideGuess(slide if share else 0, share, 0, 0, len(candidates))
    samples = sorted((int(address), int(length)) for address, length in lengths)
    addresses = [address for address, _ in samples]
    sizes = [length for _, length in samples]
    best: Optional[tuple] = None  # (slide, verified, checked); the identity comes first and wins ties
    for slide in candidates:
        _poll(cancelled)
        verified, checked = _check(slide, ranges, addresses, sizes, verify)
        if best is None or verified > best[1] or (verified == best[1] and checked - verified < best[2] - best[1]):
            best = (slide, verified, checked)
        if checked >= ACCEPT_SAMPLES and verified * 10 >= checked * 9:
            break
    assert best is not None
    best_slide, best_verified, best_checked = best
    share = _mapped_share(pages, total, best_slide, ranges, starts)
    return SlideGuess(best_slide, share, best_verified, best_checked, len(candidates))
