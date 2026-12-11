"""Text formatting and address parsing."""

from __future__ import annotations

import pytest

from trace_replay.core.textfmt import format_address, format_count, format_value, parse_number, plural, printable


def test_numbers_and_words():
    assert format_count(1234567) == "1,234,567"
    assert plural(1, "step") == "1 step" and plural(2, "step") == "2 steps" and plural(1000, "byte") == "1,000 bytes"


def test_values_and_addresses():
    assert format_value(0x7D0, 8) == "0x000007d0"
    assert format_value(1 << 40, 8) == "0x10000000000"
    assert format_value(None, 8) == "?"
    assert format_address(0x401000) == "0x401000" and format_address(None) == "-"


def test_printable():
    assert printable(0x41) == "A" and printable(0x20) == " " and printable(0x7F) == "."
    assert printable(0) == "." and printable(None) == " "


@pytest.mark.parametrize(
    "text, value",
    [("0x401000", 0x401000), ("401000", 0x401000), ("401000h", 0x401000), ("0X10", 16), (" 7ffe_0010 ", 0x7FFE0010),
     ("#4096", 4096), ("ff`ff", 0xFFFF), ("ABCDEF", 0xABCDEF)],
)
def test_parse_number(text, value):
    assert parse_number(text) == value


@pytest.mark.parametrize("text", ["", "0x", "main", "-5", "0x10h", "#", "#12a", "1 2", "rsp"])
def test_parse_number_rejects(text):
    with pytest.raises(ValueError):
        parse_number(text)
