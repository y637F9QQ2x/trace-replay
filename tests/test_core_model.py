"""The query result types."""

from __future__ import annotations

import pytest

from trace_replay.core.model import INFERRED, KNOWN, UNKNOWN, Access, Density, MemorySnapshot, RegisterState
from trace_replay.core.parser import READ, READ_WRITE, WRITE


def test_access():
    access = Access(3, READ_WRITE, 0x1000, b"\x01\x02")
    assert access.length == 2 and access.end == 0x1002 and access.is_read and access.is_write
    assert access.describe() == "read/write of 2 bytes at 0x1000"
    one = Access(0, READ, 0x10, b"\x00")
    assert one.describe() == "read of 1 byte at 0x10" and not one.is_write
    assert Access(0, WRITE, 0, b"\x00").is_write


def test_register_state():
    state = RegisterState(4, ("eax", "eip"), (5, None), 0b10, 1)
    assert state.pc is None and state.value("EAX") == 5 and state.value(" eip ") is None
    assert state.is_changed(1) and not state.is_changed(0) and state.changed_names() == ("eip",)
    assert state.index("eax") == 0
    with pytest.raises(ValueError, match="no register"):
        state.value("rax")


def test_memory_snapshot():
    snapshot = MemorySnapshot(0, 0x100, b"\x01\x02\x03\x04", bytes([KNOWN, KNOWN, INFERRED, UNKNOWN]), bytes(4), bytes(4))
    assert len(snapshot) == 4 and snapshot.complete
    assert snapshot.byte(0) == 1 and snapshot.byte(2) == 3 and snapshot.byte(3) is None
    assert snapshot.value(0, 2) == 0x0201 and snapshot.value(0, 2, little_endian=False) == 0x0102
    assert snapshot.value(0, 3) == 0x030201 and snapshot.value(2, 2) is None
    assert snapshot.value(3, 2) is None and snapshot.value(0, 0) is None


def test_density():
    assert Density((1, 0, 2), True).total == 3
