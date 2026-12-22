"""Reading trace text from file objects: plain, gzip, BOMs, UTF-16, long lines, damage and fingerprints.

Opening trace files by name is ``trace_replay.files`` (``tests/test_files.py``).
"""

from __future__ import annotations

import gzip
import io
import random
import struct
import zlib

import pytest

from trace_replay.core.errors import Cancelled, ParseError
from trace_replay.core.indexer import IndexOptions, index_trace
from trace_replay.core.parser import ParseLimits
from trace_replay.core.source import (
    GZIP_CHUNK,
    MAX_EMPTY_MEMBERS,
    MAX_GZIP_TEXT,
    SAMPLE_BYTES,
    SNIFF_BYTES,
    TraceSource,
    _GzipReader,
    basename,
    fingerprint,
)

TEXT = "eax=0x1,eip=0x10\neip=0x11,mr=0x20:00\n\neip=0x12"


def lines_of(raw: bytes, limit: int = 1 << 20) -> list:
    with TraceSource(io.BytesIO(raw), "t") as source:
        return list(source.lines(limit))


def test_plain_lines_keep_their_breaks():
    assert lines_of(TEXT.encode()) == ["eax=0x1,eip=0x10\n", "eip=0x11,mr=0x20:00\n", "\n", "eip=0x12"]


def test_crlf_lines():
    assert [line.strip() for line in lines_of(TEXT.replace("\n", "\r\n").encode())] == [
        "eax=0x1,eip=0x10", "eip=0x11,mr=0x20:00", "", "eip=0x12"]


def test_utf8_bom_is_skipped():
    source = TraceSource(io.BytesIO(b"\xef\xbb\xbf" + TEXT.encode()), "t")
    assert source.encoding == "latin-1"
    assert next(iter(source.lines())) == "eax=0x1,eip=0x10\n"


@pytest.mark.parametrize("codec", ["utf-16", "utf-16-be"])
def test_utf16_with_bom(codec):
    raw = TEXT.encode(codec) if codec == "utf-16" else b"\xfe\xff" + TEXT.encode(codec)
    source = TraceSource(io.BytesIO(raw), "t")
    assert source.encoding == "utf-16"
    assert [line.strip() for line in source.lines()] == ["eax=0x1,eip=0x10", "eip=0x11,mr=0x20:00", "", "eip=0x12"]
    source.close()


def test_gzip_is_read_transparently():
    raw = gzip.compress(TEXT.encode())
    with TraceSource(io.BytesIO(raw), "t.gz") as source:
        assert source.compressed
        assert [line.strip() for line in source.lines()][0] == "eax=0x1,eip=0x10"
        assert source.position() == len(raw)


def test_gzip_with_utf16_inside():
    raw = gzip.compress(TEXT.encode("utf-16"))
    with TraceSource(io.BytesIO(raw), "t.gz") as source:
        assert source.compressed and source.encoding == "utf-16"
        assert [line.strip() for line in source.lines()][-1] == "eip=0x12"


def test_overlong_lines_are_skipped_whole():
    raw = b"a=0x1\n" + b"x" * 100 + b"\nb=0x2\n" + b"y" * 50
    assert lines_of(raw, limit=20) == ["a=0x1\n", None, "b=0x2\n", None]
    # a line exactly at the limit (with its break) is kept
    assert lines_of(b"abcd\n", limit=5) == ["abcd\n"]


def test_overlong_utf16_lines_are_skipped():
    raw = ("a=0x1\n" + "x" * 100 + "\nb=0x2\n").encode("utf-16")
    source = TraceSource(io.BytesIO(raw), "t")
    assert [None if line is None else line.strip() for line in source.lines(40)] == ["a=0x1", None, "b=0x2"]


def test_damaged_gzip_raises_parse_error():
    text = "".join(f"eip={index * 7919:#x},mr={index * 104729:#x}:{index:08x}\n" for index in range(5000))
    raw = gzip.compress(text.encode())
    middle = len(raw) // 2
    damaged = raw[:middle] + bytes(64) + raw[middle + 64:]
    with pytest.raises(ParseError, match="damaged"):
        lines_of(damaged)
    with pytest.raises(ParseError, match="damaged"):
        lines_of(raw[:middle])  # truncated
    with pytest.raises(ParseError, match="cannot be read"):
        lines_of(raw[:12])


def test_position_reports_progress_and_survives_errors():
    source = TraceSource(io.BytesIO(TEXT.encode()), "t")
    assert source.position() == 0
    list(source.lines())
    assert source.position() == len(TEXT)

    class Broken(io.BytesIO):
        def tell(self):
            raise OSError("gone")

    broken = TraceSource(Broken(b"a=0x1\n"), "b", size=6)
    broken._raw = Broken(b"")
    assert broken.position() == 0


def test_size_is_measured_when_not_given():
    source = TraceSource(io.BytesIO(b"12345"))
    assert source.size == 5 and source.name == "the trace"


def test_close_keeps_a_borrowed_file_open():
    raw = io.BytesIO(TEXT.encode())
    TraceSource(raw, "t", owns=False).close()
    assert not raw.closed
    owned = io.BytesIO(TEXT.encode())
    TraceSource(owned, "t").close()
    assert owned.closed


def test_fingerprint_tracks_size_and_content_not_position():
    data = bytes(range(256)) * 1000
    raw = io.BytesIO(data)
    raw.seek(123)
    first = fingerprint(raw)
    assert raw.tell() == 123
    assert first == fingerprint(io.BytesIO(data), len(data))
    assert first.startswith(f"{len(data)}:")
    changed = bytearray(data)
    changed[0] ^= 1
    assert fingerprint(io.BytesIO(bytes(changed))) != first
    middle = bytearray(data)
    middle[len(data) // 2] ^= 1
    assert fingerprint(io.BytesIO(bytes(middle))) != first
    assert fingerprint(io.BytesIO(data + b"x")) != first
    assert fingerprint(io.BytesIO(b"")) == fingerprint(io.BytesIO(b""))
    assert SAMPLE_BYTES == 65536


def test_in_memory_sources_have_no_modification_time():
    assert TraceSource(io.BytesIO(TEXT.encode()), "t").mtime_ns is None
    assert TraceSource(io.BytesIO(TEXT.encode()), "t", mtime_ns=7).mtime_ns == 7


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_line_of_exactly_the_limit_is_kept_in_byte_mode(newline):
    """The line break used to count towards the limit in byte mode (not in UTF-16): a line of exactly
    ``max_line_bytes`` was skipped, and a trace of such lines held no instruction."""
    text = f"rip=0x1000{newline}rip=0x1004{newline}"  # 10 characters per line
    assert [line.rstrip("\r\n") for line in lines_of(text.encode(), limit=10)] == ["rip=0x1000", "rip=0x1004"]
    assert lines_of(text.encode(), limit=9) == [None, None]
    assert lines_of(b"rip=0x1000", limit=10) == ["rip=0x1000"]  # the last line, without a break
    assert lines_of(b"rip=0x10001", limit=10) == [None]
    assert lines_of(b"rip=0x1000\r", limit=10) == ["rip=0x1000\r"]
    assert lines_of(b"rip=0x10001\r\nrip=0x1004\n", limit=10) == [None, "rip=0x1004\n"]
    sink = io.BytesIO()
    options = IndexOptions(limits=ParseLimits(max_line_bytes=10))
    toc = index_trace(TraceSource(io.BytesIO(text.encode()), "t"), sink, options)
    assert toc["steps"] == 2
    wide = TraceSource(io.BytesIO(text.encode("utf-16")), "t")  # the same in UTF-16: 20 bytes a line
    assert [line.strip() for line in wide.lines(20) if line and line.strip()] == ["rip=0x1000", "rip=0x1004"]
    assert index_trace(TraceSource(io.BytesIO(text.encode("utf-16")), "t"), io.BytesIO(),
                       IndexOptions(limits=ParseLimits(max_line_bytes=20)))["steps"] == 2


# -- the gzip reader ----------------------------------------------------------------------------


def member(data: bytes, flags: int = 0, extra: bytes = b"", name: bytes = b"", comment: bytes = b"",
           method: int = 8) -> bytes:
    """One gzip member written by hand (header fields per RFC 1952), so every flag can be set."""
    header = b"\x1f\x8b" + bytes([method, flags]) + b"\x00" * 4 + b"\x00\xff"
    if flags & 4:
        header += struct.pack("<H", len(extra)) + extra
    if flags & 8:
        header += name + b"\x00"
    if flags & 16:
        header += comment + b"\x00"
    if flags & 2:
        header += struct.pack("<H", zlib.crc32(header) & 0xFFFF)
    deflate = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = deflate.compress(data) + deflate.flush()
    return header + body + struct.pack("<II", zlib.crc32(data), len(data) & 0xFFFFFFFF)


def gunzip(raw: bytes) -> bytes:
    return io.BufferedReader(_GzipReader(io.BytesIO(raw))).read()


def test_gzip_members_with_every_header_field_and_padding():
    parts = [b"eax=0x1,eip=0x10\n", b"eip=0x11,mr=0x20:00\n", b"", b"eip=0x12\n"]
    raw = (member(parts[0], flags=8, name=b"run.trace") + member(parts[1], flags=4 | 16, extra=b"xy" * 100,
                                                               comment=b"a comment")
           + member(parts[2], flags=2) + bytes(5000) + member(parts[3], flags=2 | 4 | 8 | 16, name=b"n", comment=b"c")
           + bytes(70_000))  # zero padding between members and at the end, as some writers leave it
    assert gunzip(raw) == b"".join(parts) == gzip.decompress(raw)
    with TraceSource(io.BytesIO(raw), "t.gz") as source:
        assert source.compressed and [line.strip() for line in source.lines()] == [
            "eax=0x1,eip=0x10", "eip=0x11,mr=0x20:00", "eip=0x12"]
    long_name = member(b"rip=0x10\n", flags=8, name=b"n" * MAX_GZIP_TEXT)  # exactly at the limit
    assert gunzip(long_name) == b"rip=0x10\n"
    big = b"".join(f"rip={index:#x},mw={index * 8:#x}:{index:016x}\n".encode() for index in range(40_000))
    assert gunzip(gzip.compress(big)) == big and len(gzip.compress(big)) > 4 * GZIP_CHUNK


@pytest.mark.parametrize("raw, message", [
    (member(b"x") + b"PK\x03\x04", "not another member"),
    (member(b"x", method=7), "compression method 7"),
    (member(b"abc")[:-8] + struct.pack("<II", 0, 3), "CRC or length"),
    (member(b"abc")[:-4] + struct.pack("<I", 4), "CRC or length"),
    (member(b"abc")[:-3], "trailer"),
    (member(b"abc")[:6], "header"),
    (member(b"abc", flags=8, name=b"x" * 10)[:15], "header"),
    (member(random.Random(5).randbytes(4000))[:200], "ends inside a gzip member"),
    (member(b"x") + b"\x1f", "ends inside a gzip header"),
    (member(b"abc")[:10] + b"\xff\xff\xff" + member(b"abc")[-8:], "invalid"),
])
def test_damaged_gzip_members_raise_parse_error(raw, message):
    with pytest.raises(ParseError, match=message):
        gunzip(raw)
    with pytest.raises(ParseError):
        lines_of(raw)


def test_a_flood_of_empty_gzip_members_is_refused():
    """Each empty member cost Python work with no text and no cancellation poll: 256K of them took seconds."""
    allowed = member(b"rip=0x10\n") + member(b"") * MAX_EMPTY_MEMBERS + member(b"rip=0x14\n")
    assert gunzip(allowed) == b"rip=0x10\nrip=0x14\n"
    flood = member(b"rip=0x10\n") + member(b"") * (MAX_EMPTY_MEMBERS + 1) + member(b"rip=0x14\n")
    with pytest.raises(ParseError, match="gzip members in a row hold no data"):
        lines_of(flood)
    with pytest.raises(ParseError, match="cannot be read: more than 1,024 gzip members"):
        TraceSource(io.BytesIO(member(b"") * (MAX_EMPTY_MEMBERS + 1) + member(b"rip=0x10\n")), "t.gz")


def test_an_unterminated_gzip_file_name_is_refused_after_a_bounded_read():
    raw = member(b"rip=0x10\n", flags=8, name=b"n" * (8 << 20))  # an 8 MiB file name
    source = io.BytesIO(raw)
    with pytest.raises(ParseError, match="cannot be read: a gzip header field is longer than 65,536 bytes"):
        TraceSource(source, "t.gz")
    assert source.tell() <= MAX_GZIP_TEXT + 2 * GZIP_CHUNK
    with pytest.raises(ParseError, match="longer than"):
        gunzip(member(b"x", flags=16, comment=b"c" * (MAX_GZIP_TEXT + 1)))


def test_a_gzip_file_that_gives_no_text_is_given_up_on_when_opened():
    """Empty deflate blocks give no text at all: the first bytes are looked for in at most SNIFF_BYTES."""
    empty_blocks = b"\x00\x00\x00\xff\xff" * (SNIFF_BYTES // 5 + 10)  # non-final stored blocks of 0 bytes
    deflate = zlib.compressobj(6, zlib.DEFLATED, -zlib.MAX_WBITS)
    body = empty_blocks + deflate.compress(b"rip=0x10\n") + deflate.flush()
    raw = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff" + body + struct.pack("<II", zlib.crc32(b"rip=0x10\n"), 9)
    assert len(raw) > SNIFF_BYTES and gzip.decompress(raw) == b"rip=0x10\n"
    source = io.BytesIO(raw)
    with pytest.raises(ParseError, match="no text in its first 1,048,576 compressed bytes"):
        TraceSource(source, "t.gz")
    assert source.tell() <= SNIFF_BYTES + 2 * GZIP_CHUNK
    assert gunzip(raw) == b"rip=0x10\n"  # once opened, the reader itself has no such limit


def test_reading_a_gzip_file_polls_for_cancellation_between_pieces():
    """Long stretches that give no line (empty members, one long line) used to be read without a single poll."""
    stretch = member(b"a") + member(b"") * 1000
    raw = member(b"rip=0x10\n") + stretch * 120 + member(b"\nrip=0x14\n")
    assert len(raw) > 2 << 20
    polls = []

    def cancelled() -> bool:
        polls.append(1)
        return len(polls) > 3

    source = TraceSource(io.BytesIO(raw), "t.gz")
    with pytest.raises(Cancelled):
        index_trace(source, io.BytesIO(), IndexOptions(), None, cancelled)
    assert source.position() < len(raw) // 4  # given up on long before the end
    calm = TraceSource(io.BytesIO(raw), "t.gz")
    polled = []
    toc = index_trace(calm, io.BytesIO(), IndexOptions(), None, lambda: polled.append(1) or False)
    assert toc["steps"] == 2 and len(polled) >= len(raw) // GZIP_CHUNK  # once per piece of the file at least


def test_index_trace_also_polls_by_the_compressed_position(monkeypatch):
    """Short lines far apart in a gzip file: progress follows the compressed bytes read, not only the text."""
    from trace_replay.core import indexer

    monkeypatch.setattr(indexer, "PROGRESS_BYTES", 1 << 12)
    raw = gzip.compress(b"".join(f"rip={index:#x},mw={index * 64:#x}:{index * 7919:032x}\n".encode()
                                 for index in range(20_000)), 9)
    reports = []
    index_trace(TraceSource(io.BytesIO(raw), "t.gz"), io.BytesIO(), IndexOptions(),
                lambda done, total, steps: reports.append(done), None)
    assert len(reports) >= len(raw) // (1 << 12) // 2


@pytest.mark.parametrize(
    "path, name",
    [("C:\\traces\\run.log", "run.log"), ("/tmp/a/b.trace", "b.trace"), ("plain", "plain"), ("dir/", "dir")],
)
def test_basename_is_os_independent(path, name):
    assert basename(path) == name


def test_a_utf16_crlf_line_of_exactly_the_limit_is_one_line():
    """The UTF-16 read stopped just after the "\\r" of such a line: its "\\n" came back as a line of
    its own, a phantom blank line that shifted the number of every later line."""
    text = "rip=0x1000\r\nrip=0x1004\r\n"  # 10 characters a line: 20 bytes in UTF-16
    wide = TraceSource(io.BytesIO(text.encode("utf-16")), "t")
    assert list(wide.lines(20)) == ["rip=0x1000\r\n", "rip=0x1004\r\n"]
    over = "rip=0x10001\r\nrip=0x1004\r\n"
    assert list(TraceSource(io.BytesIO(over.encode("utf-16")), "t").lines(20)) == [None, "rip=0x1004\r\n"]
    longer = "rip=0x1000" * 5 + "1\r\nrip=0x1004\r\n"  # skipped over several reads
    assert list(TraceSource(io.BytesIO(longer.encode("utf-16")), "t").lines(20)) == [None, "rip=0x1004\r\n"]
    bare = "rip=0x10001\rrip=0x1004\r"  # a bare CR still ends a UTF-16 line
    assert list(TraceSource(io.BytesIO(bare.encode("utf-16")), "t").lines(20)) == [None, "rip=0x1004\r"]
    assert list(TraceSource(io.BytesIO("rip=0x1000\r".encode("utf-16")), "t").lines(20)) == ["rip=0x1000\r"]
    assert list(TraceSource(io.BytesIO("rip=0x10001".encode("utf-16")), "t").lines(20)) == [None]
    toc = index_trace(TraceSource(io.BytesIO(("rip=0x1000\r\n" * 3).encode("utf-16")), "t"), io.BytesIO(),
                      IndexOptions(limits=ParseLimits(max_line_bytes=20)))
    assert toc["steps"] == 3 and toc["stats"]["lines"] == 3 and toc["stats"]["blank_lines"] == 0


def test_the_docstring_says_undecodable_utf16_is_replaced():
    assert "undecodable UTF-16 is replaced" in TraceSource.__doc__
    damaged = "rip=0x1000\n".encode("utf-16") + b"\x00\xd8" + "\n".encode("utf-16-le")  # a lone surrogate
    assert list(TraceSource(io.BytesIO(damaged), "t").lines())[0] == "rip=0x1000\n"
