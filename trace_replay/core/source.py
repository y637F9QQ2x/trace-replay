"""Reading trace text from an open binary file object with bounded memory.

Traces are often gigabytes of text, so lines are read one at a time and never kept.
Plain and gzip-compressed data is accepted, in ASCII/UTF-8 (a byte-order mark is
skipped) or UTF-16 with a byte-order mark (what some Windows shells write when output
is redirected).  A line longer than the limit is skipped without being held in memory.
Files are opened by :func:`trace_replay.files.open_source`; this module only reads the
file object it is handed.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import zlib
from typing import Any, BinaryIO, Callable, Iterator, Optional

from .errors import Cancelled, ParseError

__all__ = ("SAMPLE_BYTES", "TraceSource", "basename", "fingerprint")

GZIP_MAGIC = b"\x1f\x8b"
UTF8_BOM = b"\xef\xbb\xbf"
UTF16_BOMS = (b"\xff\xfe", b"\xfe\xff")
SAMPLE_BYTES = 64 * 1024
"""Bytes hashed at the start, middle and end of a file by :func:`fingerprint`."""
_DAMAGE = (EOFError, gzip.BadGzipFile, zlib.error, UnicodeError)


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
    A damaged gzip stream or undecodable UTF-16 raises :class:`ParseError`.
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
        self._stream: Any = gzip.GzipFile(fileobj=raw, mode="rb") if self.compressed else raw
        try:
            start = self._stream.read(4)
            self._stream.seek(0)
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
        so a file of gigabytes without a line break can be given up on.
        """
        try:
            if self._text is not None:
                yield from self._text_lines(max_line_bytes, cancelled)
            else:
                yield from self._byte_lines(max_line_bytes, cancelled)
        except _DAMAGE as exc:
            raise ParseError(f"{self.name} is damaged: {exc}") from None

    @staticmethod
    def _poll(cancelled: Optional[Callable[[], bool]]) -> None:
        if cancelled is not None and cancelled():
            raise Cancelled("reading the trace was cancelled")

    def _byte_lines(self, max_line_bytes: int, cancelled: Optional[Callable[[], bool]]) -> Iterator[Optional[str]]:
        readline = self._stream.readline
        limit = max_line_bytes + 1
        while True:
            line = readline(limit)
            if not line:
                return
            if len(line) > max_line_bytes:
                while line and not line.endswith(b"\n"):
                    self._poll(cancelled)
                    line = readline(limit)
                yield None
                continue
            yield line.decode("latin-1")

    def _text_lines(self, max_line_bytes: int, cancelled: Optional[Callable[[], bool]]) -> Iterator[Optional[str]]:
        limit = max(1, max_line_bytes // 2) + 1  # characters: UTF-16 uses two bytes for each
        readline = self._text.readline
        while True:
            line = readline(limit)
            if not line:
                return
            if len(line) >= limit and not line.endswith(("\n", "\r")):
                while line and not line.endswith(("\n", "\r")):
                    self._poll(cancelled)
                    line = readline(limit)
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
