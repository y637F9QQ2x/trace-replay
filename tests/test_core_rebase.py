"""Rebasing: the address map and slide inference."""

from __future__ import annotations

import pytest

import tracegen
from helpers import open_text
from trace_replay.core.errors import Cancelled
from trace_replay.core.rebase import (
    MASK64,
    AddressMap,
    Region,
    SlideGuess,
    infer_slide,
    normalize_ranges,
    regions,
)


def test_normalize_ranges():
    assert normalize_ranges([(10, 20), (5, 12), (30, 30), (40, 35), (20, 25)]) == ((5, 25),)
    assert normalize_ranges([(30, 40), (0, 10)]) == ((0, 10), (30, 40))
    assert normalize_ranges([]) == ()


def test_identity_map_maps_everything():
    identity = AddressMap()
    assert identity.to_view(0x1234) == 0x1234 and identity.to_trace(0x1234) == 0x1234
    assert identity.maps(0) and identity.maps_page(0x7000)
    assert identity.to_view(None) is None and not identity.maps(None)
    assert identity.describe() == "trace addresses match the binary"


def test_slid_map_with_ranges():
    mapping = AddressMap(0x140000000 - 0x7FF6A0000000, [(0x140001000, 0x140003000)])
    assert mapping.to_view(0x7FF6A0001234) == 0x140001234
    assert mapping.to_view(0x7FF6A0000FFF) is None
    assert mapping.to_view(0x7FF6A0003000) is None
    assert mapping.to_trace(0x140001234) == 0x7FF6A0001234
    assert mapping.signed_slide < 0
    assert "- 0x7ff560000000" in mapping.describe()
    assert mapping.maps_page(0x7FF6A0001000) and mapping.maps_page(0x7FF6A0002000)
    assert not mapping.maps_page(0x7FF6A0003000) and not mapping.maps_page(0x7FF6A0000000)
    moved = mapping.with_slide(0x1000)
    assert moved.slide == 0x1000 and moved.ranges == mapping.ranges
    assert "+ 0x1000" in moved.describe()
    assert AddressMap(-1).slide == MASK64
    assert AddressMap(0, [(0x1000, 0x2000)]) == AddressMap(0, [(0x1000, 0x2000)])
    assert hash(AddressMap(5)) == hash(AddressMap(5))


def test_page_mapping_with_partial_overlap():
    mapping = AddressMap(0, [(0x1800, 0x1900)])
    assert mapping.maps_page(0x1000)  # the range starts inside the page
    assert not mapping.maps_page(0x2000) and not mapping.maps_page(0x0)


def test_regions():
    found = regions([(0x401000, 5), (0x402000, 3), (0x7FF000000000, 1), (0x500000, 2)])
    assert found[0] == Region(0x401000, 0x501000, 10)
    assert found[1] == Region(0x7FF000000000, 0x7FF000001000, 1)
    assert regions([]) == []


def test_slide_guess_confidence():
    assert SlideGuess(0, 0.9, 0, 0, 1).confident
    assert not SlideGuess(0x1000, 0.9, 0, 0, 1).confident
    assert not SlideGuess(0, 0.1, 0, 0, 1).confident
    assert SlideGuess(0x1000, 0.8, 40, 48, 3).confident
    assert not SlideGuess(0x1000, 0.8, 20, 48, 3).confident
    assert "instruction lengths match" in SlideGuess(0, 0.8, 4, 4, 1).describe()
    assert "instruction lengths" not in SlideGuess(0, 0.8, 0, 0, 1).describe()


def test_nothing_to_go_on():
    assert infer_slide([], [(0, 10)]).mapped == 0
    assert infer_slide([(0x1000, 1)], []).mapped == 0
    guess = infer_slide([(0x7FF000000000, 1)], [(0x1000, 0x2000)], alignment=1 << 40, max_candidates=1)
    assert guess.slide == 0 or guess.mapped > 0


@pytest.mark.parametrize("arch, view_base", [("x86", 0x10000000), ("x86_64", 0x180000000), ("arm", 0x80000),
                                             ("aarch64", 0x1000)])
def test_slide_is_found_with_instruction_lengths(arch, view_base):
    generated = tracegen.generate(arch, 3000, 21)
    db = open_text(generated.text, segment_steps=64)
    slide = (view_base - generated.code_base) & MASK64
    view_ranges = [(view_base, view_base + 0x3100)]
    _, lengths = db.sample(16)

    def verify(address, length):
        return generated.lengths.get((address - slide) & MASK64) == length

    guess = infer_slide(db.executed_pages(), view_ranges, lengths, verify)
    assert guess.slide == slide and guess.confident
    identity = infer_slide(db.executed_pages(), [(generated.code_base, generated.code_base + 0x3100)], lengths,
                           lambda address, length: generated.lengths.get(address) == length)
    assert identity.slide == 0 and identity.confident


def test_without_a_verifier_the_best_fit_wins():
    pages = [(0x7FF6A0001000, 10), (0x7FF6A0002000, 5)]
    guess = infer_slide(pages, [(0x140001000, 0x140003000)])
    assert guess.mapped == 1.0 and guess.checked == 0
    assert (0x7FF6A0001000 + guess.slide) & MASK64 == 0x140001000


def test_region_wider_than_the_code():
    pages = [(0x10000 + 0x1000 * index, 1) for index in range(8)]
    guess = infer_slide(pages, [(0x400000, 0x402000)])
    assert guess.mapped == pytest.approx(2 / 8)


def test_a_failing_verifier_counts_as_mismatch():
    def broken(address, length):
        raise RuntimeError("no disassembler")

    guess = infer_slide([(0x1000, 1)], [(0x1000, 0x2000)], [(0x1000, 2), (0x1004, 1)], broken)
    assert guess.checked == 2 and guess.verified == 0 and not guess.confident


def test_candidate_limit_coarsens_the_search():
    pages = [(0x7FF000000000, 1)]
    guess = infer_slide(pages, [(0x1000, 0x100000000)], max_candidates=8)
    assert guess.mapped == 1.0


def test_slide_is_found_among_thousands_of_candidates():
    """A large code section gives thousands of slides that all fit: the lengths pick the right one."""
    generated = tracegen.generate("x86_64", 3000, 31, library_share=0.0)
    db = open_text(generated.text, segment_steps=128)
    view_base = 0x180000000
    true_slide = (view_base + 0x9A5000 - generated.code_base) & MASK64  # deep inside a 16 MB section
    _, lengths = db.sample(16)
    calls = []

    def verify(address, length):
        calls.append(address)
        return generated.lengths.get((address - true_slide) & MASK64) == length

    guess = infer_slide(db.executed_pages(), [(view_base, view_base + 0x1000000)], lengths, verify)
    assert guess.candidates > 3000
    assert guess.slide == true_slide and guess.confident
    assert len(calls) < 20 * guess.candidates  # wrong candidates are dropped after a few checks


def test_slide_inference_can_be_cancelled():
    """Each candidate costs instruction-length checks through Binary Ninja: cancelled() is polled once per candidate."""
    generated = tracegen.generate("x86_64", 3000, 31, library_share=0.0)
    db = open_text(generated.text, segment_steps=128)
    view_base = 0x180000000
    true_slide = (view_base + 0x9A5000 - generated.code_base) & MASK64
    _, lengths = db.sample(16)
    ranges = [(view_base, view_base + 0x1000000)]

    def verify(address, length):
        return generated.lengths.get((address - true_slide) & MASK64) == length

    polls = []

    def flips_after_two() -> bool:
        polls.append(1)
        return len(polls) > 2

    with pytest.raises(Cancelled):
        infer_slide(db.executed_pages(), ranges, lengths, verify, cancelled=flips_after_two)
    assert len(polls) == 3
    expected = infer_slide(db.executed_pages(), ranges, lengths, verify)
    assert infer_slide(db.executed_pages(), ranges, lengths, verify, cancelled=lambda: False) == expected
    assert expected.slide == true_slide
    with pytest.raises(Cancelled):  # without a verifier too
        infer_slide([(0x7FF6A0001000, 1)], [(0x140001000, 0x140003000)], cancelled=lambda: True)


def test_a_thinned_search_is_not_confidently_wrong():
    generated = tracegen.generate("x86_64", 2000, 32, library_share=0.0)
    db = open_text(generated.text, segment_steps=128)
    true_slide = (0x180000000 + 0x7654000 - generated.code_base) & MASK64
    _, lengths = db.sample(16)
    guess = infer_slide(db.executed_pages(), [(0x180000000, 0x190000000)], lengths,
                        lambda address, length: generated.lengths.get((address - true_slide) & MASK64) == length,
                        max_candidates=64)
    assert guess.slide == true_slide or not guess.confident
