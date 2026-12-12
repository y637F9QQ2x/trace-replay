"""Segments: runs of consecutive trace steps stored as one compressed blob.

A segment holds, for each of its steps, the program counter and a bitmask of the
registers that changed (the program counter's bit included), followed by the new
values of the changed registers (the program counter's value excluded: it is in the
program-counter column), and every memory access, attributed to the step of the
instruction that made it.  The register state at the segment's first step is kept
outside the blob, in the segment table: that is the checkpoint the state of any later
step in the segment is rebuilt from.

Encoded layout (little-endian)::

    header  u32 magic "SEG1" | u32 steps | u32 values | u32 accesses | u32 data bytes | u32 registers
    pcs     steps x u64
    masks   steps x u64
    values  values x u64
    astep   accesses x u32   (step offset within the segment, non-decreasing)
    akind   accesses x u8    (1 read, 2 write, 3 read and write)
    aaddr   accesses x u64
    alen    accesses x u32
    data    data bytes       (the bytes of every access, in order)

:func:`decode_segment` checks every count, bound and invariant and raises
:class:`CacheError` on anything inconsistent.
"""

from __future__ import annotations

import bisect
import struct
from array import array
from typing import Optional

from .errors import CacheError
from .parser import MAX_VALUE, READ, READ_WRITE, WRITE
from .store import U32, U64, U8, array_from_le, array_to_le

__all__ = (
    "ACCESS_ITEM_BYTES",
    "LINE_SHIFT",
    "MAX_SEGMENT_BLOB_BYTES",
    "PAGE_SHIFT",
    "SNAPSHOT_INTERVAL",
    "SegmentBuilder",
    "SegmentData",
    "decode_segment",
    "line_mask",
    "page_line_masks",
)

SEGMENT_MAGIC = 0x31474553  # b"SEG1"
HEADER = struct.Struct("<6I")
PAGE_SHIFT = 12
"""Pages of the access index are 4 KiB."""
LINE_SHIFT = 6
"""Each page is split into 64 lines of 64 bytes: one bit of a 64-bit mask per line."""
SNAPSHOT_INTERVAL = 64
"""A decoded segment keeps the register state of every 64th step, so a state lookup replays at most 63 steps."""
ACCESS_ITEM_BYTES = 4 + 1 + 8 + 4
"""Encoded bytes of one memory access besides its data (step offset, kind, address, length)."""
MAX_SEGMENT_BLOB_BYTES = 256 << 20
"""The largest encoded segment a cache may hold.  The indexer stays below it (at most 64 MiB
of segment data plus the access records of one 64 MiB line, about 208 MiB), and a reader
refuses a larger recorded size before inflating anything."""


def line_mask(first_line: int, last_line: int, page: int) -> int:
    """The bits of the lines ``first_line..last_line`` (absolute line numbers) inside ``page``."""
    low = max(first_line, page << 6) & 63
    high = min(last_line, (page << 6) | 63) & 63
    return ((1 << (high - low + 1)) - 1) << low


def page_line_masks(address: int, length: int) -> list:
    """``(page, line mask)`` for every page that ``length`` bytes at ``address`` touch."""
    first_line = address >> LINE_SHIFT
    last_line = (address + max(length, 1) - 1) >> LINE_SHIFT
    return [(page, line_mask(first_line, last_line, page)) for page in range(first_line >> 6, (last_line >> 6) + 1)]


class SegmentBuilder:
    """Collects the steps of one segment while the trace is read."""

    __slots__ = ("first", "checkpoint", "known", "pcs", "masks", "values", "astep", "akind", "aaddr", "alen", "data")

    def __init__(self, first: int, checkpoint: list, known: int) -> None:
        self.first = first
        self.checkpoint = list(checkpoint)
        self.known = known
        self.pcs = array(U64)
        self.masks = array(U64)
        self.values = array(U64)
        self.astep = array(U32)
        self.akind = array(U8)
        self.aaddr = array(U64)
        self.alen = array(U32)
        self.data = bytearray()

    @property
    def count(self) -> int:
        return len(self.pcs)

    @property
    def data_bytes(self) -> int:
        return len(self.data)

    def add_access(self, offset: int, kind: int, address: int, data: bytes) -> None:
        self.astep.append(offset)
        self.akind.append(kind)
        self.aaddr.append(address)
        self.alen.append(len(data))
        self.data += data

    def encode(self, registers: int) -> bytes:
        header = HEADER.pack(
            SEGMENT_MAGIC, len(self.pcs), len(self.values), len(self.astep), len(self.data), registers
        )
        return b"".join(
            (
                header,
                array_to_le(self.pcs),
                array_to_le(self.masks),
                array_to_le(self.values),
                array_to_le(self.astep),
                array_to_le(self.akind),
                array_to_le(self.aaddr),
                array_to_le(self.alen),
                bytes(self.data),
            )
        )

    def execution_pages(self, pc_known_offset: int) -> dict:
        """``page -> line mask`` of every instruction executed in the segment.

        Steps before ``pc_known_offset`` (whose program counter is not known yet) are left out.
        """
        pages: dict = {}
        known = self.pcs[pc_known_offset:] if pc_known_offset < len(self.pcs) else array(U64)
        for pc in set(known):
            page = pc >> PAGE_SHIFT
            pages[page] = pages.get(page, 0) | (1 << ((pc >> LINE_SHIFT) & 63))
        return pages

    def access_pages(self) -> dict:
        """``page -> [read line mask, write line mask]`` of every memory access in the segment."""
        pages: dict = {}
        seen = set()
        for index in range(len(self.astep)):
            key = (self.akind[index], self.aaddr[index], self.alen[index])
            if key in seen:
                continue
            seen.add(key)
            kind, address, length = key
            for page, mask in page_line_masks(address, length):
                entry = pages.get(page)
                if entry is None:
                    entry = pages[page] = [0, 0]
                if kind & READ:
                    entry[0] |= mask
                if kind & WRITE:
                    entry[1] |= mask
        return pages


class SegmentData:
    """A decoded segment, with lazily built lookups for state, executions and accesses."""

    __slots__ = (
        "index", "first", "count", "pc_index", "pcs", "masks", "values", "value_offsets",
        "astep", "akind", "aaddr", "alen", "data", "data_offsets", "nbytes",
        "_snapshots", "_pc_offsets", "_page_accesses",
    )

    def __init__(self, index: int, first: int, pc_index: int, pcs: array, masks: array, values: array,
                 value_offsets: array, astep: array, akind: array, aaddr: array, alen: array, data: bytes,
                 data_offsets: array) -> None:
        self.index = index
        self.first = first
        self.count = len(pcs)
        self.pc_index = pc_index
        self.pcs = pcs
        self.masks = masks
        self.values = values
        self.value_offsets = value_offsets
        self.astep = astep
        self.akind = akind
        self.aaddr = aaddr
        self.alen = alen
        self.data = data
        self.data_offsets = data_offsets
        self.nbytes = (
            len(pcs) * 24 + len(values) * 8 + len(astep) * 25 + len(data) + 256
        )
        """Approximate memory held; it grows when a lookup table is first built."""
        self._snapshots: Optional[list] = None
        self._pc_offsets: Optional[dict] = None
        self._page_accesses: Optional[dict] = None

    # -- registers --------------------------------------------------------------

    def _apply(self, values: list, offset: int) -> None:
        mask = self.masks[offset] & ~(1 << self.pc_index)
        position = self.value_offsets[offset]
        source = self.values
        while mask:
            low = mask & -mask
            values[low.bit_length() - 1] = source[position]
            position += 1
            mask ^= low

    def registers_at(self, offset: int, checkpoint: list, known: int) -> tuple:
        """``(values, known mask)`` at step ``first + offset``; ``checkpoint`` is the state at ``first``.

        The program counter's slot is not filled in here.
        """
        if self._snapshots is None:
            snapshots = [(tuple(checkpoint), known)]
            values = list(checkpoint)
            state = known
            for index in range(1, self.count):
                self._apply(values, index)
                state |= self.masks[index]
                if index % SNAPSHOT_INTERVAL == 0:
                    snapshots.append((tuple(values), state))
            self._snapshots = snapshots
            self.nbytes += len(snapshots) * (56 + 36 * len(checkpoint))
        base = offset // SNAPSHOT_INTERVAL
        snapshot_values, state = self._snapshots[base]
        values = list(snapshot_values)
        for index in range(base * SNAPSHOT_INTERVAL + 1, offset + 1):
            self._apply(values, index)
            state |= self.masks[index]
        return values, state

    # -- executions -------------------------------------------------------------

    def pc_offsets(self, pc: int) -> list:
        """Step offsets (ascending) at which the instruction at ``pc`` is the current one."""
        if self._pc_offsets is None:
            table: dict = {}
            for offset, value in enumerate(self.pcs):
                found = table.get(value)
                if found is None:
                    table[value] = [offset]
                else:
                    found.append(offset)
            self._pc_offsets = table
            self.nbytes += 72 * self.count + 100 * len(table)
        return self._pc_offsets.get(pc, [])

    # -- memory accesses --------------------------------------------------------

    def access_range(self, offset: int) -> tuple:
        """``(start, stop)`` indices of the accesses made at step ``first + offset``."""
        return bisect.bisect_left(self.astep, offset), bisect.bisect_right(self.astep, offset)

    def access_data(self, index: int) -> bytes:
        start = self.data_offsets[index]
        return self.data[start:start + self.alen[index]]

    def accesses_on_page(self, page: int) -> list:
        """Indices (ascending) of the accesses that touch ``page``."""
        if self._page_accesses is None:
            table: dict = {}
            entries = 0
            for index in range(len(self.astep)):
                address = self.aaddr[index]
                last = address + self.alen[index] - 1
                for touched in range(address >> PAGE_SHIFT, (last >> PAGE_SHIFT) + 1):
                    entries += 1
                    found = table.get(touched)
                    if found is None:
                        table[touched] = [index]
                    else:
                        found.append(index)
            self._page_accesses = table
            self.nbytes += 100 * len(table) + 8 * entries
        return self._page_accesses.get(page, [])


def _take(raw: bytes, position: int, count: int, typecode: str, itemsize: int) -> tuple:
    end = position + count * itemsize
    return array_from_le(typecode, raw[position:end]), end


def decode_segment(raw: bytes, index: int, first: int, steps: int, registers: int, pc_index: int) -> SegmentData:
    """Decode and check one segment blob (:class:`CacheError` on any inconsistency).

    ``steps`` is the step count the segment table records and ``registers`` the number
    of registers in the trace; ``pc_index`` is the program counter's register index.
    """
    if len(raw) < HEADER.size:
        raise CacheError(f"segment {index} is truncated")
    magic, count, nvalues, naccesses, data_bytes, seg_registers = HEADER.unpack_from(raw)
    if magic != SEGMENT_MAGIC:
        raise CacheError(f"segment {index} has a bad signature")
    if count != steps or count < 1:
        raise CacheError(f"segment {index} holds {count} steps instead of {steps}")
    if not 0 < seg_registers <= registers or pc_index >= registers:
        raise CacheError(f"segment {index} has an inconsistent register count")
    expected = HEADER.size + count * 16 + nvalues * 8 + naccesses * ACCESS_ITEM_BYTES + data_bytes
    if len(raw) != expected:
        raise CacheError(f"segment {index} is {len(raw)} bytes instead of {expected}")
    position = HEADER.size
    pcs, position = _take(raw, position, count, U64, 8)
    masks, position = _take(raw, position, count, U64, 8)
    values, position = _take(raw, position, nvalues, U64, 8)
    astep, position = _take(raw, position, naccesses, U32, 4)
    akind, position = _take(raw, position, naccesses, U8, 1)
    aaddr, position = _take(raw, position, naccesses, U64, 8)
    alen, position = _take(raw, position, naccesses, U32, 4)
    data = raw[position:position + data_bytes]

    pc_bit = 1 << pc_index
    value_offsets = array(U32, bytes(4 * (count + 1)))
    total = 0
    for offset in range(count):
        mask = masks[offset]
        if mask >> seg_registers:
            raise CacheError(f"segment {index} names a register that does not exist")
        value_offsets[offset] = total
        total += (mask & ~pc_bit).bit_count()
    value_offsets[count] = total
    if total != nvalues:
        raise CacheError(f"segment {index} has {nvalues} register values for {total} changes")

    data_offsets = array(U64, bytes(8 * (naccesses + 1)))
    previous = 0
    position = 0
    for item in range(naccesses):
        step = astep[item]
        kind = akind[item]
        length = alen[item]
        if step < previous or step >= count:
            raise CacheError(f"segment {index} has accesses out of order")
        if kind not in (READ, WRITE, READ_WRITE) or length < 1 or aaddr[item] + length - 1 > MAX_VALUE:
            raise CacheError(f"segment {index} has a malformed memory access")
        previous = step
        data_offsets[item] = position
        position += length
    data_offsets[naccesses] = position
    if position != data_bytes:
        raise CacheError(f"segment {index} has {data_bytes} data bytes for accesses of {position}")
    return SegmentData(index, first, pc_index, pcs, masks, values, value_offsets, astep, akind, aaddr, alen, data, data_offsets)
