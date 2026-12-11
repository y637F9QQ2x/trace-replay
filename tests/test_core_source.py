"""Reading trace files: plain, gzip, BOMs, UTF-16, long lines, damage and fingerprints."""

from __future__ import annotations

import gzip
import io
import os

import pytest

from trace_replay.core.errors import ParseError
from trace_replay.core.source import SAMPLE_BYTES, TraceSource, basename, fingerprint, open_source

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


def test_source_fingerprint_matches_the_function(tmp_path):
    path = tmp_path / "trace.txt"
    path.write_bytes(TEXT.encode())
    with open_source(str(path)) as source:
        assert source.name == "trace.txt"
        assert source.fingerprint() == fingerprint(io.BytesIO(TEXT.encode()))


def test_open_source_missing_file(tmp_path):
    with pytest.raises(OSError):
        open_source(str(tmp_path / "missing.trace"))


def test_open_source_refuses_what_is_not_a_regular_file(tmp_path):
    """A device or a pipe can stream without end (``/dev/zero``); ``os.devnull`` is a device on every OS."""
    with pytest.raises(ParseError, match="not a regular file"):
        open_source(os.devnull)
    with pytest.raises(OSError):  # a directory cannot be opened as a file at all
        open_source(str(tmp_path))


def test_open_source_closes_the_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "t.gz"
    path.write_bytes(b"\x1f\x8b\x08\x00garbage")
    with pytest.raises(ParseError):
        open_source(str(path))
    os.remove(path)  # Windows would refuse while a handle is open


@pytest.mark.parametrize(
    "path, name",
    [("C:\\traces\\run.log", "run.log"), ("/tmp/a/b.trace", "b.trace"), ("plain", "plain"), ("dir/", "dir")],
)
def test_basename_is_os_independent(path, name):
    assert basename(path) == name
