"""The values trace queries return."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .parser import READ, WRITE, kind_name

__all__ = ("UNKNOWN", "KNOWN", "INFERRED", "Access", "Density", "MemorySnapshot", "RegisterState")

UNKNOWN = 0
"""A byte the trace has not shown before (or at) the step."""
KNOWN = 1
"""A byte whose value at the step follows from an earlier (or the current) access."""
INFERRED = 2
"""A byte first seen by a later read with no write in between (assumed unchanged since the step)."""


@dataclass(frozen=True)
class Access:
    """One memory access, made by the instruction of ``step``."""

    step: int
    kind: int
    """:data:`~.parser.READ`, :data:`~.parser.WRITE` or both."""
    address: int
    data: bytes
    """The memory content after the instruction executed."""

    @property
    def length(self) -> int:
        return len(self.data)

    @property
    def end(self) -> int:
        return self.address + len(self.data)

    @property
    def is_read(self) -> bool:
        return bool(self.kind & READ)

    @property
    def is_write(self) -> bool:
        return bool(self.kind & WRITE)

    def describe(self) -> str:
        return f"{kind_name(self.kind)} of {self.length} byte{'s' if self.length != 1 else ''} at {self.address:#x}"


@dataclass(frozen=True)
class RegisterState:
    """The registers at one step: the state before the step's instruction executes.

    ``values`` follows ``names``; None is a register the trace has not given yet.
    ``changed`` has bit *i* set when register *i* was changed by the previous
    instruction (the line of this step logged a new value for it).
    """

    step: int
    names: tuple
    values: tuple
    changed: int
    pc_index: int

    @property
    def pc(self) -> Optional[int]:
        return self.values[self.pc_index]

    def index(self, name: str) -> int:
        """The index of register ``name`` (:class:`ValueError` when the trace has no such register)."""
        try:
            return self.names.index(name.strip().lower())
        except ValueError:
            raise ValueError(f"the trace has no register {name!r}") from None

    def value(self, name: str) -> Optional[int]:
        return self.values[self.index(name)]

    def is_changed(self, index: int) -> bool:
        return bool(self.changed >> index & 1)

    def changed_names(self) -> tuple:
        return tuple(name for index, name in enumerate(self.names) if self.changed >> index & 1)


@dataclass(frozen=True)
class MemorySnapshot:
    """``len(data)`` bytes of memory at ``address``, as the trace shows them at ``step``.

    ``known[i]`` is :data:`UNKNOWN`, :data:`KNOWN` or :data:`INFERRED` (unknown bytes
    read as 0 in ``data``); ``access[i]`` has bit 1 when the step's instruction reads
    byte *i* and bit 2 when it writes it; ``after[i]`` is the value it writes.
    ``complete`` is False when the search for earlier accesses stopped at its budget
    before every byte was settled.
    """

    step: int
    address: int
    data: bytes
    known: bytes
    access: bytes
    after: bytes
    complete: bool = True

    def __len__(self) -> int:
        return len(self.data)

    def byte(self, offset: int) -> Optional[int]:
        """The value of byte ``offset`` (known or inferred), or None."""
        return self.data[offset] if self.known[offset] else None

    def value(self, offset: int, size: int, little_endian: bool = True) -> Optional[int]:
        """An integer of ``size`` bytes at ``offset`` when every byte of it is known or inferred."""
        if offset < 0 or size < 1 or offset + size > len(self.data):
            return None
        if not all(self.known[offset:offset + size]):
            return None
        return int.from_bytes(self.data[offset:offset + size], "little" if little_endian else "big")


@dataclass(frozen=True)
class Density:
    """Hits of a query per timeline bucket; ``exact`` is False when counted per segment."""

    counts: tuple
    exact: bool

    @property
    def total(self) -> int:
        return sum(self.counts)
