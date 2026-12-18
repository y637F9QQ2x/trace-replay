"""The Tenet trace text format: one line per executed instruction.

A line is a comma-separated list of fields (the format documented with Tenet's tracers):

* ``<register>=<hex value>`` - a register whose value changed, e.g. ``rax=0x1``.  Names
  are case-insensitive; a tracer logs every register on the first line and only the
  changed ones (always including the program counter) afterwards.
* ``mr=<hex address>:<hex bytes>`` - memory read, e.g. ``mr=0x7ffe0:0f00``;
  ``mw=`` - memory written; ``mrw=`` - read and written.  The bytes are the memory
  content after the instruction executed, two hex digits per byte, upper or lower case.

The fields on line *k* describe the instruction executed between the states of lines
*k - 1* and *k*: its register results (including the address of the next instruction)
and the memory it touched.

:func:`parse_line` never raises: a field it cannot read is counted and skipped, so one
damaged field does not lose the rest of the line.  Empty fields (``a=1,,b=2``, which
some tracers write when nothing changed) are ignored.  A line is split into fields one
at a time once it is longer than :data:`SPLIT_WINDOW`, at most :data:`MAX_LINE_FIELDS`
of its fields are read, and at most :data:`MAX_LINE_SCAN` (empty ones included) are
looked at.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

__all__ = (
    "ACCESS_KINDS",
    "MAX_LINE_FIELDS",
    "MAX_LINE_SCAN",
    "MAX_VALUE",
    "READ",
    "READ_WRITE",
    "SPLIT_WINDOW",
    "WRITE",
    "ParseLimits",
    "kind_name",
    "parse_line",
)

READ = 1
WRITE = 2
READ_WRITE = READ | WRITE
ACCESS_KINDS = (("mr", READ), ("mw", WRITE), ("mrw", READ_WRITE))
MAX_VALUE = (1 << 64) - 1
"""Register values and addresses are at most 64 bits wide."""
MAX_NAME_LENGTH = 32
MAX_LINE_BYTES = 64 << 20
"""The largest line limit allowed: the access records of one line must fit in a cache segment."""
SPLIT_WINDOW = 1 << 16
"""Lines up to this many characters are split at once; a longer one is split a field at a
time (one split over a 64 MiB line would hold the interpreter for seconds and build
millions of strings at once)."""
MAX_LINE_FIELDS = 1 << 16
"""Non-empty fields read from one line; the rest of a longer line is skipped and counted as one bad field."""
MAX_LINE_SCAN = 4 * MAX_LINE_FIELDS
"""Fields of one line looked at, empty and blank ones included; past this the rest of the line
is skipped like the fields past :data:`MAX_LINE_FIELDS` (a 64 MiB line of commas would
otherwise be walked one empty field at a time for seconds)."""


@dataclass(frozen=True)
class ParseLimits:
    """Hard caps that keep a damaged or hostile trace from exhausting memory."""

    max_line_bytes: int = 64 << 20
    """Longer lines are skipped (and counted as malformed)."""
    max_access_bytes: int = 1 << 20
    """A memory field with more data than this is skipped."""
    max_registers: int = 64
    """Distinct register names kept; more are skipped."""
    max_warnings: int = 50
    """Malformed-input messages kept in the statistics (the counts are exact)."""

    def __post_init__(self) -> None:
        for name in ("max_line_bytes", "max_access_bytes", "max_registers", "max_warnings"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_registers > 64:
            raise ValueError("max_registers cannot exceed 64")
        if self.max_line_bytes > MAX_LINE_BYTES:
            raise ValueError(f"max_line_bytes cannot exceed {MAX_LINE_BYTES}")
        if self.max_access_bytes > MAX_LINE_BYTES // 2:
            raise ValueError(f"max_access_bytes cannot exceed {MAX_LINE_BYTES // 2}")


def kind_name(kind: int) -> str:
    """``read``, ``write`` or ``read/write``."""
    return {READ: "read", WRITE: "write", READ_WRITE: "read/write"}.get(kind, "access")


def _memory_kind(key: str) -> int:
    if key == "mr":
        return READ
    if key == "mw":
        return WRITE
    if key == "mrw":
        return READ_WRITE
    return 0


def _fields(line: str) -> Iterable[str]:
    """The comma-separated fields of ``line``, exactly as ``line.split(",")`` gives them.

    A line longer than :data:`SPLIT_WINDOW` is split one field at a time, each search
    for a comma ending at the next one, so no single call runs over the whole line and
    the fields of a line cut short are never built.
    """
    if len(line) <= SPLIT_WINDOW:
        return line.split(",")
    return _field_iterator(line)


def _field_iterator(line: str) -> Iterator[str]:
    position = 0
    while True:
        comma = line.find(",", position)
        if comma < 0:
            yield line[position:]
            return
        yield line[position:comma]
        position = comma + 1


def parse_line(text: str, max_access_bytes: int = 1 << 20) -> tuple:
    """``(registers, accesses, bad_fields)`` of one trace line.

    ``registers`` is a list of ``(lower-case name, value)``; ``accesses`` a list of
    ``(kind, address, data)`` with ``kind`` one of :data:`READ`, :data:`WRITE` and
    :data:`READ_WRITE`; ``bad_fields`` counts the fields that could not be read.  After
    :data:`MAX_LINE_FIELDS` non-empty fields (or :data:`MAX_LINE_SCAN` fields of any kind)
    the rest of the line is skipped and counted as one more bad field.
    """
    return _parse_line(text, max_access_bytes)[:3]


def _parse_line(text: str, max_access_bytes: int) -> tuple:
    """:func:`parse_line` plus whether the line was cut at :data:`MAX_LINE_FIELDS` (or :data:`MAX_LINE_SCAN`) fields."""
    registers: list = []
    accesses: list = []
    bad = 0
    fields = 0
    scanned = 0
    for field in _fields(text):
        scanned += 1
        if scanned > MAX_LINE_SCAN:
            return registers, accesses, bad + 1, True
        key, separator, value = field.partition("=")
        if not separator and not field.strip():
            continue
        fields += 1
        if fields > MAX_LINE_FIELDS:
            return registers, accesses, bad + 1, True
        if not separator:
            bad += 1
            continue
        key = key.strip().lower()
        kind = _memory_kind(key)
        if kind:
            address_text, colon, hex_text = value.partition(":")
            if not colon or len(hex_text) > 3 * max_access_bytes:
                bad += 1
                continue
            try:
                address = int(address_text, 16)
                data = bytes.fromhex(hex_text)
            except ValueError:
                bad += 1
                continue
            if address < 0 or not data or len(data) > max_access_bytes or address + len(data) - 1 > MAX_VALUE:
                bad += 1
                continue
            accesses.append((kind, address, data))
            continue
        if not key or len(key) > MAX_NAME_LENGTH or not key.isascii() or not key.isidentifier():
            bad += 1
            continue
        try:
            number = int(value, 16)
        except ValueError:
            bad += 1
            continue
        if number < 0 or number > MAX_VALUE:
            bad += 1
            continue
        registers.append((key, number))
    return registers, accesses, bad, False
