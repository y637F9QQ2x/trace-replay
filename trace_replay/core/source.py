"""Reading trace text from an open binary file object with bounded memory.

Traces are often gigabytes of text, so lines are read one at a time and never kept.
Plain and gzip-compressed data is accepted, in ASCII/UTF-8 (a byte-order mark is
skipped) or UTF-16 with a byte-order mark (what some Windows shells write when output
is redirected).  A line longer than the limit is skipped without being held in memory.
Files are opened by :func:`trace_replay.files.open_source`; this module only reads the
file object it is handed.

Gzip data is read by :class:`_GzipReader`, a small streaming reader that hands zlib
the file in fixed-size pieces and can poll for cancellation between them: a gzip file
may hold long stretches that give no text at all (empty members, zero padding), which
a reader that only stops for text could spend minutes in.
"""

from __future__ import annotations

import hashlib
import io
import struct
import zlib
from typing import Any, BinaryIO, Callable, Iterator, Optional

from .errors import Cancelled, ParseError

__all__ = ("SAMPLE_BYTES", "TraceSource", "basename", "fingerprint")

GZIP_MAGIC = b"\x1f\x8b"
UTF8_BOM = b"\xef\xbb\xbf"
UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")
SAMPLE_BYTES = 64 * 1024
"""Bytes hashed at the start, middle and end of a file by :func:`fingerprint`."""
GZIP_CHUNK = 64 * 1024
"""Compressed bytes read (and decompressed bytes produced) at a time; cancellation is polled
between two reads."""
MAX_GZIP_TEXT = 64 * 1024
"""The longest file name or comment field of a gzip member header."""
MAX_EMPTY_MEMBERS = 1024
"""Consecutive gzip members without any data that are read before the file is refused."""
SNIFF_BYTES = 1 << 20
"""Compressed bytes read while looking for the first bytes of text (its byte-order mark)."""
_DAMAGE = (EOFError, zlib.error, UnicodeError)
_FHCRC = 2
_FEXTRA = 4
_FNAME = 8
_FCOMMENT = 16
"""Gzip header flags (RFC 1952): a header CRC, an extra field, a file name, a comment."""


class _GzipReader(io.RawIOBase):
    """The decompressed bytes of a gzip file (all its members), read in bounded pieces.

    Every header field is bounded, each member's CRC-32 and length are checked, zero
    padding between members is skipped, and anything else is a :class:`ParseError`
    whose message says what is wrong (the caller adds the file name).  ``poll()`` (when
    set) is called before each piece of the file is read and raises to stop; ``limit``
    caps the compressed bytes read in all.
    """

    def __init__(self, raw: BinaryIO, limit: Optional[int] = None) -> None:
        super().__init__()
        self._raw = raw
        self._limit = limit
        self.poll: Optional[Callable[[], None]] = None
        self._taken = 0
        self._data = b""
        self._pos = 0
        self._out = b""
        self._out_pos = 0
        self._inflater: Any = None
        self._crc = 0
        self._size = 0
        self._members = 0
        self._empty = 0
        self._ended = False

    def readable(self) -> bool:
        return True

    def _more(self) -> bool:
        """Read the next piece of the file; False at its end."""
        if self.poll is not None:
            self.poll()
        if self._limit is not None and self._taken >= self._limit:
            raise ParseError(f"no text in its first {self._limit:,} compressed bytes")
        chunk = self._raw.read(GZIP_CHUNK)
        if not chunk:
            return False
        self._taken += len(chunk)
        self._data = self._data[self._pos:] + chunk
        self._pos = 0
        return True

    def _take(self, count: int) -> bytes:
        while len(self._data) - self._pos < count:
            if not self._more():
                raise ParseError("the file ends inside a gzip header or trailer")
        start = self._pos
        self._pos += count
        return self._data[start:self._pos]

    def _skip_text(self) -> None:
        """Skip a zero-terminated header field (a file name or comment) of at most :data:`MAX_GZIP_TEXT` bytes."""
        while True:
            end = self._data.find(b"\0", self._pos, self._pos + MAX_GZIP_TEXT + 1)
            if end >= 0:
                self._pos = end + 1
                return
            if len(self._data) - self._pos > MAX_GZIP_TEXT:
                raise ParseError(f"a gzip header field is longer than {MAX_GZIP_TEXT:,} bytes")
            if not self._more():
                raise ParseError("the file ends inside a gzip header")

    def _skip_padding(self) -> bool:
        """Skip the zero bytes after a member, a piece at a time; False when the file ends."""
        while True:
            rest = self._data[self._pos:].lstrip(b"\0")
            if rest:
                self._pos = len(self._data) - len(rest)
                return True
            self._pos = len(self._data)
            if not self._more():
                return False

    def _start_member(self) -> bool:
        """Read the next member's header; False at the end of the file."""
        if self._members:
            if not self._skip_padding():
                return False
        elif self._pos >= len(self._data) and not self._more():
            return False
        if self._take(2) != GZIP_MAGIC:
            raise ParseError("the data after a gzip member is not another member")
        header = GZIP_MAGIC + self._take(8)
        if header[2] != 8:
            raise ParseError(f"unknown gzip compression method {header[2]}")
        flags = header[3]
        if flags & _FEXTRA:
            (extra,) = struct.unpack("<H", self._take(2))
            self._take(extra)
        if flags & _FNAME:
            self._skip_text()
        if flags & _FCOMMENT:
            self._skip_text()
        if flags & _FHCRC:
            self._take(2)
        self._inflater = zlib.decompressobj(-zlib.MAX_WBITS)
        self._crc = self._size = 0
        self._members += 1
        return True

    def _end_member(self) -> None:
        crc, size = struct.unpack("<II", self._take(8))
        if crc != self._crc or size != self._size & 0xFFFFFFFF:
            raise ParseError("a gzip member fails its CRC or length check")
        self._inflater = None
        if self._size:
            self._empty = 0
            return
        self._empty += 1
        if self._empty > MAX_EMPTY_MEMBERS:
            raise ParseError(f"more than {MAX_EMPTY_MEMBERS:,} gzip members in a row hold no data")

    def _inflate(self) -> bool:
        """Decompress the next piece into the output buffer (which may stay empty); False at the end."""
        if self._ended:
            return False
        if self._inflater is None and not self._start_member():
            self._ended = True
            return False
        inflater = self._inflater
        data = inflater.unconsumed_tail
        if not data:
            if self._pos >= len(self._data) and not self._more():
                data = b""  # the file ended: what zlib still holds is flushed, or the member is cut short
            else:
                data = self._data[self._pos:self._pos + GZIP_CHUNK]
                self._pos += len(data)
        try:
            out = inflater.decompress(data, GZIP_CHUNK)
        except zlib.error as exc:
            raise ParseError(str(exc)) from None
        if out:
            self._crc = zlib.crc32(out, self._crc)
            self._size += len(out)
            self._out, self._out_pos = out, 0
        if inflater.eof:
            self._data = inflater.unused_data + self._data[self._pos:]
            self._pos = 0
            self._end_member()
        elif not data and not out:
            raise ParseError("the compressed data ends inside a gzip member")
        return True

    def readinto(self, buffer: Any) -> int:
        while self._out_pos >= len(self._out):
            if not self._inflate():
                return 0
        count = min(len(buffer), len(self._out) - self._out_pos)
        buffer[:count] = memoryview(self._out)[self._out_pos:self._out_pos + count]
        self._out_pos += count
        return count


def _content_length(line: bytes) -> int:
    """The length of a line read in byte mode without its line break (``\\n``, ``\\r\\n`` or ``\\r``)."""
    if line.endswith(b"\r\n"):
        return len(line) - 2
    if line.endswith((b"\n", b"\r")):
        return len(line) - 1
    return len(line)


def _text_content_length(line: str) -> int:
    """The length of a line read in text mode without its line break (``\\n``, ``\\r\\n`` or ``\\r``)."""
    if line.endswith("\r\n"):
        return len(line) - 2
    if line.endswith(("\n", "\r")):
        return len(line) - 1
    return len(line)


def basename(path: str) -> str:
    """The last component of ``path``, splitting on both ``/`` and ``\\`` on every OS."""
    return str(path).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def fingerprint(raw: BinaryIO, size: Optional[int] = None) -> str:
    """A cheap identity of a file: its size and a hash of three samples of its bytes.

    Copying or moving the file keeps the fingerprint; changing its size or the sampled
    regions changes it.  The stream position is restored.
    """
    position = raw.tell()
    try:
        if size is None:
            raw.seek(0, io.SEEK_END)
            size = raw.tell()
        digest = hashlib.sha256(str(size).encode("ascii"))
        offsets = sorted({0, max(0, size // 2 - SAMPLE_BYTES // 2), max(0, size - SAMPLE_BYTES)})
        for offset in offsets:
            raw.seek(offset)
            digest.update(raw.read(SAMPLE_BYTES))
    finally:
        raw.seek(position)
    return f"{size}:{digest.hexdigest()[:40]}"


class TraceSource:
    """The lines of one trace file.

    ``raw`` must be a seekable binary file object; with ``owns`` the source closes it.
    A damaged gzip stream raises :class:`ParseError`; undecodable UTF-16 is replaced (U+FFFD)
    and the fields it damages are counted as unreadable.  A UTF-16 trace may break its lines
    with LF, CRLF or a bare CR; any other trace only with LF or CRLF (a bare CR stays inside
    the line, and the indexer warns about it).
    ``mtime_ns`` is the file's modification time when it is a file on disk (None otherwise).
    """

    def __init__(self, raw: BinaryIO, name: str = "", size: Optional[int] = None, owns: bool = True,
                 mtime_ns: Optional[int] = None) -> None:
        self.name = name or "the trace"
        self._raw = raw
        self._owns = owns
        self.mtime_ns = mtime_ns
        if size is None:
            raw.seek(0, io.SEEK_END)
            size = raw.tell()
            raw.seek(0)
        self.size = size
        head = raw.read(2)
        raw.seek(0)
        self.compressed = head == GZIP_MAGIC
        self._gzip: Optional[_GzipReader] = None
        self._stream: Any = raw
        try:
            if self.compressed:
                # The first bytes of text (a byte-order mark) through a reader that gives up
                # after SNIFF_BYTES of compressed data, then a fresh reader from the start.
                start = io.BufferedReader(_GzipReader(raw, SNIFF_BYTES), GZIP_CHUNK).read(4)
                raw.seek(0)
                self._gzip = _GzipReader(raw)
                self._stream = io.BufferedReader(self._gzip, GZIP_CHUNK)
            else:
                start = raw.read(4)
                raw.seek(0)
        except ParseError as exc:
            raise ParseError(f"{self.name} cannot be read: {exc.reason}") from None
        except _DAMAGE as exc:
            raise ParseError(f"{self.name} cannot be read: {exc}") from None
        self.encoding = "utf-16" if start[:2] in UTF16_BOMS else "latin-1"
        self._text: Any = None
        if self.encoding == "utf-16":
            self._text = io.TextIOWrapper(self._stream, encoding="utf-16", errors="replace", newline="")
        elif start.startswith(UTF8_BOM):
            self._stream.read(len(UTF8_BOM))

    def fingerprint(self) -> str:
        """The :func:`fingerprint` of the file (of its compressed bytes for a gzip file)."""
        return fingerprint(self._raw, self.size)

    def position(self) -> int:
        """Bytes of the file read so far (compressed bytes for a gzip file); for progress."""
        try:
            return min(int(self._raw.tell()), self.size)
        except (OSError, ValueError):
            return 0

    def lines(self, max_line_bytes: int = 64 << 20,
              cancelled: Optional[Callable[[], bool]] = None) -> Iterator[Optional[str]]:
        """Each line (with its line break, if any); None for a line over ``max_line_bytes``.

        ``cancelled()`` is polled while an overlong line is skipped (:class:`Cancelled`),
        so a file of gigabytes without a line break can be given up on, and for a gzip
        file before each piece of compressed data is read.
        """
        if self._gzip is not None:
            self._gzip.poll = None if cancelled is None else (lambda: self._poll(cancelled))
        try:
            if self._text is not None:
                yield from self._text_lines(max_line_bytes, cancelled)
            else:
                yield from self._byte_lines(max_line_bytes, cancelled)
        except ParseError as exc:  # only the gzip reader raises it here
            raise ParseError(f"{self.name} is damaged: {exc.reason}") from None
        except _DAMAGE as exc:
            raise ParseError(f"{self.name} is damaged: {exc}") from None

    @staticmethod
    def _poll(cancelled: Optional[Callable[[], bool]]) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled("reading the trace was cancelled")

    def _byte_lines(self, max_line_bytes: int, cancelled: Optional[Callable[[], bool]]) -> Iterator[Optional[str]]:
        readline = self._stream.readline
        limit = max_line_bytes + 2  # a line of max_line_bytes and its "\r\n" in one read
        while True:
            line = readline(limit)
            if not line:
                return
            if _content_length(line) > max_line_bytes:  # the line break does not count, as for UTF-16
                while line and not line.endswith(b"\n"):
                    self._poll(cancelled)
                    line = readline(limit)
                yield None
                continue
            yield line.decode("latin-1")

    def _text_lines(self, max_line_bytes: int, cancelled: Optional[Callable[[], bool]]) -> Iterator[Optional[str]]:
        limit = max(1, max_line_bytes // 2)  # characters: UTF-16 uses two bytes for each
        size = limit + 2  # a line of limit characters and its "\r\n" in one read
        readline = self._text.readline
        cut_after_cr = False
        """The last read stopped at ``size`` just after a "\r": a "\n" read next ends that line."""
        while True:
            line = readline(size)
            if not line:
                return
            if cut_after_cr:
                cut_after_cr = False
                if line == "\n":
                    continue
            if _text_content_length(line) > limit:  # the line break does not count, as in byte mode
                while line and not line.endswith(("\n", "\r")):
                    self._poll(cancelled)
                    line = readline(size)
                cut_after_cr = len(line) == size and line.endswith("\r")
                yield None
                continue
            yield line

    def close(self) -> None:
        if self._text is not None:
            self._text.detach()
            self._text = None
        if self.compressed:
            self._stream.close()
        if self._owns:
            self._raw.close()

    def __enter__(self) -> "TraceSource":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
