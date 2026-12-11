"""Text for the views: numbers, addresses, hex rows and the trace summary."""

from __future__ import annotations

import re
from typing import Optional

__all__ = ("format_address", "format_count", "format_value", "parse_number", "plural", "printable")

_NUMBER = re.compile(r"(?:0x)?[0-9a-f]+|[0-9a-f]+h|[0-9]+", re.IGNORECASE)


def format_count(value: int) -> str:
    """``1,234,567``."""
    return f"{value:,}"


def plural(count: int, word: str) -> str:
    """``1 step``, ``2 steps``."""
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def format_value(value: Optional[int], digits: int) -> str:
    """A register value as ``0x`` and ``digits`` hex digits (wider values keep all digits); ``?`` when unknown."""
    if value is None:
        return "?"
    return f"0x{value:0{digits}x}"


def format_address(value: Optional[int]) -> str:
    """An address as ``0x...`` without padding; ``-`` when there is none."""
    if value is None:
        return "-"
    return f"{value:#x}"


def printable(byte: Optional[int]) -> str:
    """The character shown for a byte in the ASCII column."""
    if byte is None:
        return " "
    return chr(byte) if 0x20 <= byte < 0x7F else "."


def parse_number(text: str) -> int:
    """An address typed by the user: ``0x401000``, ``401000h``, ``401000`` (hex) or ``#4198400`` (decimal).

    Plain digits are read as hexadecimal, like addresses everywhere in the views.
    Raises :class:`ValueError` for anything else.
    """
    cleaned = str(text).strip().replace("_", "").replace("`", "")
    if cleaned.startswith("#") and cleaned[1:].isdigit():
        return int(cleaned[1:], 10)
    if not _NUMBER.fullmatch(cleaned):
        raise ValueError(f"{text!r} is not an address")
    if cleaned.lower().endswith("h") and not cleaned.lower().startswith("0x"):
        cleaned = cleaned[:-1]
    return int(cleaned, 16)
