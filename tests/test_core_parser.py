"""The Tenet line format: register and memory fields, and damaged input."""

from __future__ import annotations

import random
import tracemalloc

import pytest

from trace_replay.core import parser
from trace_replay.core.parser import (
    ACCESS_KINDS,
    MAX_LINE_BYTES,
    MAX_LINE_FIELDS,
    MAX_VALUE,
    READ,
    READ_WRITE,
    SPLIT_WINDOW,
    WRITE,
    ParseLimits,
    kind_name,
    parse_line,
)


def test_registers_and_memory_fields():
    registers, accesses, bad = parse_line("esp=0xcfef4,eip=0x1005f91,mr=0xcfef0:915f0001")
    assert registers == [("esp", 0xCFEF4), ("eip", 0x1005F91)]
    assert accesses == [(READ, 0xCFEF0, bytes.fromhex("915f0001"))]
    assert bad == 0


@pytest.mark.parametrize("key, kind", [("mr", READ), ("mw", WRITE), ("mrw", READ_WRITE), ("MR", READ), ("Mw", WRITE)])
def test_memory_kinds(key, kind):
    _, accesses, bad = parse_line(f"{key}=0x10:00ff")
    assert accesses == [(kind, 0x10, b"\x00\xff")] and bad == 0


def test_names_are_case_insensitive_and_spaces_are_tolerated():
    registers, accesses, bad = parse_line(" EAX = 0x11 , Eip=401006 ,mw = 0x20 : DEADbeef")
    assert registers == [("eax", 0x11), ("eip", 0x401006)]
    assert accesses == [(WRITE, 0x20, bytes.fromhex("deadbeef"))]
    assert bad == 0


def test_values_without_prefix_and_upper_case_hex():
    registers, accesses, _ = parse_line("rax=FFFFFFFFFFFFFFFF,rbx=0X10,mr=7FFE0000:AB")
    assert registers == [("rax", MAX_VALUE), ("rbx", 0x10)]
    assert accesses == [(READ, 0x7FFE0000, b"\xab")]


def test_empty_fields_are_ignored_not_counted():
    registers, accesses, bad = parse_line("rcx=0x2,rdi=0x14ff11,,mw=0x14FF10:00")
    assert [name for name, _ in registers] == ["rcx", "rdi"]
    assert accesses == [(WRITE, 0x14FF10, b"\x00")]
    assert bad == 0
    assert parse_line(",,,") == ([], [], 0)
    assert parse_line("") == ([], [], 0)
    assert parse_line(" , , ") == ([], [], 0)


@pytest.mark.parametrize(
    "line",
    [
        "garbage",  # no '='
        "=0x5",  # no name
        "eax=",  # no value
        "eax=0xZZ",  # not hex
        "eax=-0x1",  # negative
        "eax=0x10000000000000000",  # wider than 64 bits
        "e ax=0x1",  # space inside the name
        "1eax=0x1",  # not an identifier
        "éax=0x1",  # not ASCII
        "x" * 33 + "=0x1",  # name too long
        "mr=0x10",  # no data
        "mr=0x10:",  # empty data
        "mr=zz:00",  # bad address
        "mr=0x10:abc",  # odd digit count
        "mr=0x10:xx",  # not hex
        "mw=-0x10:00",  # negative address
        "mw=0xffffffffffffffff:0000",  # runs past the 64-bit space
    ],
)
def test_damaged_fields_are_counted(line):
    registers, accesses, bad = parse_line(line)
    assert registers == [] and accesses == [] and bad == 1


def test_one_damaged_field_does_not_lose_the_others():
    registers, accesses, bad = parse_line("eip=0x401008,mw=0x2000:0102,bogus,eax=0xGG")
    assert registers == [("eip", 0x401008)]
    assert accesses == [(WRITE, 0x2000, b"\x01\x02")]
    assert bad == 2


def test_access_at_the_top_of_the_address_space():
    _, accesses, bad = parse_line("mw=0xffffffffffffffff:00")
    assert accesses == [(WRITE, MAX_VALUE, b"\x00")] and bad == 0


def test_access_size_limit():
    _, accesses, bad = parse_line("mr=0x0:" + "00" * 17, max_access_bytes=16)
    assert accesses == [] and bad == 1
    _, accesses, bad = parse_line("mr=0x0:" + "00" * 16, max_access_bytes=16)
    assert len(accesses[0][2]) == 16 and bad == 0
    # very long text is refused before it is converted
    _, accesses, bad = parse_line("mr=0x0:" + "0" * 100, max_access_bytes=16)
    assert accesses == [] and bad == 1


def test_hex_bytes_may_be_separated_by_spaces():
    _, accesses, _ = parse_line("mr=0x10:de ad be ef")
    assert accesses == [(READ, 0x10, bytes.fromhex("deadbeef"))]


def test_repeated_registers_are_all_returned():
    registers, _, _ = parse_line("eax=0x1,eax=0x2")
    assert registers == [("eax", 1), ("eax", 2)]


def test_kind_names():
    assert kind_name(READ) == "read"
    assert kind_name(WRITE) == "write"
    assert kind_name(READ_WRITE) == "read/write"
    assert kind_name(0) == "access"
    assert dict(ACCESS_KINDS) == {"mr": READ, "mw": WRITE, "mrw": READ_WRITE}


def test_limits_validation():
    limits = ParseLimits()
    assert limits.max_registers == 64 and limits.max_line_bytes > limits.max_access_bytes
    for name in ("max_line_bytes", "max_access_bytes", "max_registers", "max_warnings"):
        with pytest.raises(ValueError):
            ParseLimits(**{name: 0})
        with pytest.raises(ValueError):
            ParseLimits(**{name: True})
    with pytest.raises(ValueError):
        ParseLimits(max_registers=65)
    # one line's access records must fit in a cache segment (see test_core_hostile)
    assert MAX_LINE_BYTES == 64 << 20 == ParseLimits().max_line_bytes
    ParseLimits(max_line_bytes=MAX_LINE_BYTES, max_access_bytes=MAX_LINE_BYTES // 2)
    with pytest.raises(ValueError, match="max_line_bytes"):
        ParseLimits(max_line_bytes=MAX_LINE_BYTES + 1)
    with pytest.raises(ValueError, match="max_access_bytes"):
        ParseLimits(max_access_bytes=MAX_LINE_BYTES // 2 + 1)


def test_long_lines_are_split_exactly_like_short_ones():
    """The field-at-a-time split of a line over SPLIT_WINDOW gives what str.split gives."""
    rng = random.Random(77)
    cases = ["", ",", ",,", "a", "a,", ",a", "a,,b", "x" * (SPLIT_WINDOW + 5), "," * (SPLIT_WINDOW + 3),
             "a," * SPLIT_WINDOW, "," + "b" * SPLIT_WINDOW + ",", "c" * SPLIT_WINDOW + ",d"]
    for _ in range(200):
        size = rng.choice((rng.randrange(0, 50), rng.randrange(SPLIT_WINDOW - 20, SPLIT_WINDOW + 3000)))
        cases.append("".join(rng.choice("ab=,,, ") for _ in range(size)))
    for line in cases:
        assert list(parser._fields(line)) == line.split(","), len(line)
        assert list(parser._field_iterator(line)) == line.split(","), len(line)


def test_a_line_is_read_up_to_the_field_limit():
    line = ",".join(f"r{index % 40}={index:#x}" for index in range(MAX_LINE_FIELDS + 10))
    registers, accesses, bad = parse_line(line)
    assert len(registers) == MAX_LINE_FIELDS and bad == 1 and accesses == []
    assert registers[-1] == (f"r{(MAX_LINE_FIELDS - 1) % 40}", MAX_LINE_FIELDS - 1)
    # empty fields do not count
    exact = ",,".join(f"mw={index:#x}:00" for index in range(MAX_LINE_FIELDS))
    registers, accesses, bad = parse_line(exact)
    assert len(accesses) == MAX_LINE_FIELDS and bad == 0


def test_a_huge_line_of_junk_costs_bounded_memory():
    """One 8 MiB line of 'ab,': split at once it would build 2.8 million strings (over 150 MB)."""
    line = "ab," * ((8 << 20) // 3)
    tracemalloc.start()
    try:
        registers, accesses, bad = parse_line(line)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert registers == [] and accesses == [] and bad == MAX_LINE_FIELDS + 1  # every field read is bad, plus the rest
    assert peak < 4 * len(line), peak
