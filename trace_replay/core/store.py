"""The trace cache container: zlib-compressed blobs, a table of contents and a trailer.

Layout of a cache file::

    header   b"TRREPLAY" | u32 format version | u32 reserved
    blobs    zlib streams (segments and index arrays), referenced by (offset, length, size)
    toc      zlib-compressed JSON table of contents
    trailer  b"TRRTOC01" | u64 toc offset | u32 toc length | u32 crc32 of the toc bytes

All integers are little-endian, whatever the byte order of the machine.  A file whose
trailer is missing (an interrupted write) or whose table of contents does not check
out is rejected with :class:`CacheError`, as is any reference outside the file or blob
that does not decompress to exactly the recorded size.
"""

from __future__ import annotations

import io
import json
import struct
import sys
import threading
import zlib
from array import array
from typing import Any, BinaryIO, NamedTuple, Optional

from .errors import CacheError

__all__ = (
    "FORMAT_VERSION",
    "MAX_BLOB_BYTES",
    "MAX_TABLE_BYTES",
    "U32",
    "U64",
    "U8",
    "BlobRef",
    "CacheReader",
    "CacheWriter",
    "array_from_le",
    "array_to_le",
    "packed_bound",
)

MAGIC = b"TRREPLAY"
TRAILER_MAGIC = b"TRRTOC01"
FORMAT_VERSION = 1
HEADER = struct.Struct("<8sII")
TRAILER = struct.Struct("<8sQII")
MAX_TOC_BYTES = 1 << 20
"""A written table of contents is a few kilobytes (the arrays are blobs, at most 64 register
names and 1,000 warnings are kept): a larger one is refused before it is parsed."""
MAX_BLOB_BYTES = 256 << 20
"""The largest decompressed blob (one segment or one table) a cache may hold; the indexer
refuses a trace that would need a larger one."""
MAX_TABLE_BYTES = 512 << 20
"""The most bytes all the tables a cache loads on opening (segment table, checkpoints, page
indexes) may decompress to together.  The indexer refuses a trace whose tables would need
more, and a reader refuses a cache that claims more, whatever the size of the file: zero
padding between blobs cannot raise the limit."""
PACKED_MARGIN = 1024
U8 = "B"
U32 = "I" if array("I").itemsize == 4 else "L"
U64 = "Q"
_BIG_ENDIAN = sys.byteorder == "big"


class BlobRef(NamedTuple):
    """Where a blob is: file ``offset``, compressed ``length`` and decompressed ``size``."""

    offset: int
    length: int
    size: int

    def to_json(self) -> list:
        return [self.offset, self.length, self.size]


def packed_bound(size: int) -> int:
    """The most bytes the zlib stream of ``size`` bytes may take.

    zlib's own bound (``compressBound``) adds about 0.03%; zlib-ng's fastest level adds an
    eighth, so that is allowed too, plus a margin for the stream header and block headers.
    A recorded compressed length past this cannot belong to a blob of ``size`` bytes, so
    it is refused before anything is read.
    """
    return size + (size >> 3) + PACKED_MARGIN


def array_to_le(values: array) -> bytes:
    """The bytes of ``values`` in little-endian order."""
    if _BIG_ENDIAN and values.itemsize > 1:  # pragma: no cover - little-endian test machines
        values = array(values.typecode, values)
        values.byteswap()
    return values.tobytes()


def array_from_le(typecode: str, data: bytes) -> array:
    """An array of ``typecode`` from little-endian bytes (:class:`CacheError` on a bad length)."""
    values = array(typecode)
    if len(data) % values.itemsize:
        raise CacheError(f"an array of {len(data)} bytes does not hold whole {values.itemsize}-byte items")
    try:
        values.frombytes(data)
    except MemoryError:
        raise CacheError(f"an array of {len(data):,} bytes does not fit in memory") from None
    if _BIG_ENDIAN and values.itemsize > 1:  # pragma: no cover - little-endian test machines
        values.byteswap()
    return values


class CacheWriter:
    """Writes a cache file front to back; :meth:`finish` makes it valid."""

    def __init__(self, sink: BinaryIO, level: int = 1) -> None:
        if not 0 <= level <= 9:
            raise ValueError("the compression level must be between 0 and 9")
        self._sink = sink
        self._level = level
        self._sink.write(HEADER.pack(MAGIC, FORMAT_VERSION, 0))
        self.position = HEADER.size

    def blob(self, raw: bytes) -> BlobRef:
        """Compress and append ``raw``."""
        if len(raw) > MAX_BLOB_BYTES:
            raise ValueError(f"a blob of {len(raw)} bytes is larger than the cache allows")
        packed = zlib.compress(raw, self._level)
        self._sink.write(packed)
        ref = BlobRef(self.position, len(packed), len(raw))
        self.position += len(packed)
        return ref

    def array(self, values: array) -> BlobRef:
        """Append an array (little-endian)."""
        return self.blob(array_to_le(values))

    def finish(self, toc: dict) -> None:
        """Append the table of contents and the trailer."""
        raw = json.dumps(toc, separators=(",", ":"), sort_keys=True).encode("utf-8")
        if len(raw) > MAX_TOC_BYTES:
            raise ValueError("the table of contents is too large")
        packed = zlib.compress(raw, 6)
        offset = self.position
        self._sink.write(packed)
        self._sink.write(TRAILER.pack(TRAILER_MAGIC, offset, len(packed), zlib.crc32(packed)))
        self.position += len(packed) + TRAILER.size
        self._sink.flush()


def _inflate(packed: bytes, size: int, what: str) -> bytes:
    """Decompress ``packed`` into exactly ``size`` bytes, reading no more than that."""
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(packed, size + 1)
    except zlib.error as exc:
        raise CacheError(f"the {what} is corrupt: {exc}") from None
    except MemoryError:
        raise CacheError(f"the {what} ({size:,} bytes) does not fit in memory") from None
    if len(raw) != size or not decompressor.eof or decompressor.unused_data:
        raise CacheError(f"the {what} does not decompress to the recorded {size} bytes")
    return raw


class CacheReader:
    """Random access to the blobs of a cache file; thread-safe.

    ``source`` is a seekable binary file object.  The table of contents is read and
    checked on construction (:class:`CacheError` when the file is not a valid cache).
    """

    def __init__(self, source: BinaryIO) -> None:
        self._source = source
        self._lock = threading.Lock()
        try:
            source.seek(0, io.SEEK_END)
            self.file_size = source.tell()
            source.seek(0)
            header = source.read(HEADER.size)
        except (OSError, ValueError) as exc:
            raise CacheError(f"the cache cannot be read: {exc}") from None
        if len(header) < HEADER.size or self.file_size < HEADER.size + TRAILER.size:
            raise CacheError("the file is too short to be a trace cache")
        magic, version, _ = HEADER.unpack(header)
        if magic != MAGIC:
            raise CacheError("the file is not a trace cache")
        if version != FORMAT_VERSION:
            raise CacheError(f"the cache has format version {version}; this version reads {FORMAT_VERSION}")
        trailer = self._read(self.file_size - TRAILER.size, TRAILER.size)
        trailer_magic, toc_offset, toc_length, toc_crc = TRAILER.unpack(trailer)
        if trailer_magic != TRAILER_MAGIC:
            raise CacheError("the cache is incomplete (it was not finished writing)")
        if toc_offset < HEADER.size or toc_offset + toc_length > self.file_size - TRAILER.size or not toc_length:
            raise CacheError("the cache table of contents lies outside the file")
        if toc_length > packed_bound(MAX_TOC_BYTES):
            # checked before reading: a crafted trailer must not make the reader load gigabytes
            raise CacheError("the cache table of contents is too large")
        packed = self._read(toc_offset, toc_length)
        if zlib.crc32(packed) != toc_crc:
            raise CacheError("the cache table of contents is corrupt (checksum mismatch)")
        decompressor = zlib.decompressobj()
        try:
            raw = decompressor.decompress(packed, MAX_TOC_BYTES + 1)
        except zlib.error as exc:
            raise CacheError(f"the cache table of contents is corrupt: {exc}") from None
        if len(raw) > MAX_TOC_BYTES or not decompressor.eof:
            raise CacheError("the cache table of contents is too large or truncated")
        try:
            toc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError, MemoryError) as exc:
            # deeply nested JSON exhausts the recursion limit instead of failing as invalid
            raise CacheError(f"the cache table of contents is not valid JSON: {exc}") from None
        if not isinstance(toc, dict):
            raise CacheError("the cache table of contents is not an object")
        self.toc: dict = toc
        self.data_end = toc_offset

    def _read(self, offset: int, length: int) -> bytes:
        with self._lock:
            try:
                self._source.seek(offset)
                data = self._source.read(length)
            except (OSError, ValueError, OverflowError) as exc:
                raise CacheError(f"the cache cannot be read: {exc}") from None
            except MemoryError:
                raise CacheError(f"the cache cannot be read: {length:,} bytes do not fit in memory") from None
        if len(data) != length:
            raise CacheError("the cache file is truncated")
        return data

    def ref(self, value: Any, what: str) -> BlobRef:
        """A :class:`BlobRef` from its JSON form, checked against the file bounds."""
        if not (isinstance(value, list) and len(value) == 3 and all(type(item) is int for item in value)):
            raise CacheError(f"the cache reference to the {what} is malformed")
        ref = BlobRef(*value)
        if ref.offset < HEADER.size or ref.length < 1 or ref.offset + ref.length > self.data_end:
            raise CacheError(f"the {what} lies outside the cache data")
        if not 0 <= ref.size <= MAX_BLOB_BYTES:
            raise CacheError(f"the {what} has an implausible size")
        if ref.length > packed_bound(ref.size):
            raise CacheError(f"the {what} takes more of the file than its recorded size can need")
        return ref

    def blob(self, ref: BlobRef, what: str = "blob") -> bytes:
        """The decompressed bytes of a blob."""
        return _inflate(self._read(ref.offset, ref.length), ref.size, what)

    def array(self, value: Any, typecode: str, count: Optional[int], what: str) -> array:
        """The array referenced by ``value``; with ``count``, it must hold exactly that many items.

        The recorded size is checked against ``count`` before anything is decompressed,
        so a damaged or crafted table of contents cannot make the reader inflate more
        than the table needs.
        """
        ref = self.ref(value, what)
        itemsize = array(typecode).itemsize
        if count is not None and ref.size != count * itemsize:
            raise CacheError(f"the {what} has {ref.size / itemsize:g} entries instead of {count}")
        return array_from_le(typecode, self.blob(ref, what))
