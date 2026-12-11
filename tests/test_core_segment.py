"""Segments: encoding, decoding checks, register replay, and the lazily built lookups."""

from __future__ import annotations

import struct

import pytest

from trace_replay.core.errors import CacheError
from trace_replay.core.parser import READ, READ_WRITE, WRITE
from trace_replay.core.segment import (
    SNAPSHOT_INTERVAL,
    SegmentBuilder,
    decode_segment,
    line_mask,
    page_line_masks,
)

PC = 2  # register 2 is the program counter in these tests
NREGS = 3


def make_segment(steps: int = 5) -> SegmentBuilder:
    """Registers r0, r1, pc; r0 counts up, r1 changes every third step."""
    builder = SegmentBuilder(100, [], 0)
    values = [0, 0, 0]
    for offset in range(steps):
        mask = 1 << PC
        changed = []
        values[0] = offset
        mask |= 1
        changed.append(offset)
        if offset % 3 == 0:
            values[1] = 0x1000 + offset
            mask |= 2
            changed.append(values[1])
        builder.pcs.append(0x400000 + 4 * offset)
        builder.masks.append(mask)
        builder.values.extend(changed)
        if offset == 0:
            builder.checkpoint = [values[0], values[1], 0]
            builder.known = 0b11
    builder.add_access(1, READ, 0x2000, b"\x01\x02")
    builder.add_access(1, WRITE, 0x3000, b"\xaa")
    builder.add_access(3, READ_WRITE, 0x2ffe, b"\x00\x01\x02\x03")  # crosses into page 3
    return builder


def decode(builder: SegmentBuilder, **overrides):
    raw = builder.encode(NREGS)
    arguments = dict(index=7, first=builder.first, steps=builder.count, registers=NREGS, pc_index=PC)
    arguments.update(overrides)
    return decode_segment(raw, **arguments)


def test_round_trip_and_accessors():
    builder = make_segment()
    assert builder.count == 5 and builder.data_bytes == 7
    data = decode(builder)
    assert data.index == 7 and data.first == 100 and data.count == 5
    assert list(data.pcs) == [0x400000 + 4 * i for i in range(5)]
    assert data.access_range(1) == (0, 2)
    assert data.access_range(2) == (2, 2)
    assert data.access_data(2) == b"\x00\x01\x02\x03"
    assert data.nbytes > 0


def test_register_replay_from_the_checkpoint():
    data = decode(make_segment(200))
    checkpoint = [0, 0x1000, 0]
    for offset in (0, 1, 2, 3, SNAPSHOT_INTERVAL - 1, SNAPSHOT_INTERVAL, SNAPSHOT_INTERVAL + 5, 199):
        values, known = data.registers_at(offset, checkpoint, 0b11)
        assert values[0] == offset
        assert values[1] == 0x1000 + (offset - offset % 3)
        assert known & 0b11 == 0b11


def test_known_mask_grows_with_changes():
    builder = SegmentBuilder(0, [], 0)
    builder.pcs.extend([1, 2])
    builder.masks.extend([1 << PC, (1 << PC) | 0b10])
    builder.values.append(0x55)
    builder.checkpoint, builder.known = [0, 0, 0], 0
    data = decode(builder)
    assert data.registers_at(0, [0, 0, 0], 0) == ([0, 0, 0], 0)
    values, known = data.registers_at(1, [0, 0, 0], 0)
    assert values[1] == 0x55 and known & 0b10


def test_pc_offsets():
    builder = SegmentBuilder(0, [0, 0, 0], 0)
    builder.pcs.extend([5, 6, 5, 7, 5])
    builder.masks.extend([1 << PC] * 5)
    data = decode(builder)
    assert data.pc_offsets(5) == [0, 2, 4]
    assert data.pc_offsets(7) == [3]
    assert data.pc_offsets(99) == []


def test_accesses_on_page_include_page_crossing_accesses():
    data = decode(make_segment())
    assert data.accesses_on_page(0x2) == [0, 2]
    assert data.accesses_on_page(0x3) == [1, 2]
    assert data.accesses_on_page(0x9) == []


def test_execution_and_access_pages():
    builder = make_segment()
    pages = builder.execution_pages(0)
    assert set(pages) == {0x400}
    assert pages[0x400] == 1  # every pc is in the first 64-byte line
    assert builder.execution_pages(5) == {}
    assert builder.execution_pages(99) == {}
    access = builder.access_pages()
    assert access[0x2] == [1 | (1 << 63), 1 << 63]  # line 0 read, line 63 read and written
    assert access[0x3] == [1, 1]  # the crossing access touches line 0 of page 3 (read and write) + the write
    builder.add_access(4, READ, 0x2000, b"\x01\x02")  # repeated access is counted once
    assert builder.access_pages()[0x2] == access[0x2]


def test_line_masks():
    assert line_mask(0, 0, 0) == 1
    assert line_mask(5, 70, 0) == ((1 << 59) - 1) << 5
    assert line_mask(5, 70, 1) == (1 << 7) - 1
    assert page_line_masks(0x1000, 1) == [(1, 1)]
    assert page_line_masks(0x103F, 2) == [(1, 0b11)]
    assert page_line_masks(0x1FFF, 2) == [(1, 1 << 63), (2, 1)]
    assert page_line_masks(0x1000, 0x1000) == [(1, (1 << 64) - 1)]
    assert page_line_masks(0x1000, 0) == [(1, 1)]


def _corrupt(raw: bytes, offset: int, value: bytes) -> bytes:
    return raw[:offset] + value + raw[offset + len(value):]


def test_decoding_rejects_inconsistent_segments():
    builder = make_segment()
    raw = builder.encode(NREGS)
    with pytest.raises(CacheError, match="truncated"):
        decode_segment(raw[:10], 0, 0, 5, NREGS, PC)
    with pytest.raises(CacheError, match="signature"):
        decode_segment(_corrupt(raw, 0, b"XXXX"), 0, 0, 5, NREGS, PC)
    with pytest.raises(CacheError, match="holds"):
        decode_segment(raw, 0, 0, 6, NREGS, PC)
    with pytest.raises(CacheError, match="register count"):
        decode_segment(raw, 0, 0, 5, 2, PC)
    with pytest.raises(CacheError, match="register count"):
        decode_segment(raw, 0, 0, 5, NREGS, 5)
    with pytest.raises(CacheError, match="bytes instead of"):
        decode_segment(raw + b"\x00", 0, 0, 5, NREGS, PC)


def _rebuild(builder: SegmentBuilder) -> bytes:
    return builder.encode(NREGS)


def test_decoding_checks_masks_values_and_accesses():
    builder = make_segment()
    builder.masks[2] = 1 << 5  # a register that does not exist
    with pytest.raises(CacheError, match="does not exist"):
        decode(builder)

    builder = make_segment()
    builder.values.append(9)  # one value too many
    with pytest.raises(CacheError, match="register values"):
        decode(builder)

    builder = make_segment()
    builder.astep[0] = 4  # out of order
    with pytest.raises(CacheError, match="out of order"):
        decode(builder)

    builder = make_segment()
    builder.astep[2] = 9  # past the segment
    with pytest.raises(CacheError, match="out of order"):
        decode(builder)

    builder = make_segment()
    builder.akind[0] = 4
    with pytest.raises(CacheError, match="malformed"):
        decode(builder)

    builder = make_segment()
    builder.alen[1] = 0
    with pytest.raises(CacheError):
        decode(builder)

    builder = make_segment()
    builder.aaddr[0] = (1 << 64) - 1  # two bytes from the last address
    with pytest.raises(CacheError, match="malformed"):
        decode(builder)

    builder = make_segment()
    raw = bytearray(builder.encode(NREGS))
    header = list(struct.unpack_from("<6I", raw))
    header[4] += 1  # one more data byte than the accesses use
    struct.pack_into("<6I", raw, 0, *header)
    raw += b"\x00"
    with pytest.raises(CacheError, match="data bytes"):
        decode_segment(bytes(raw), 0, 100, 5, NREGS, PC)
