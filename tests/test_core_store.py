"""The cache container: blobs, arrays, table of contents, trailer and corruption."""

from __future__ import annotations

import io
import struct
import zlib
from array import array

import pytest

from trace_replay.core.errors import CacheError
from trace_replay.core.store import (
    FORMAT_VERSION,
    MAX_BLOB_BYTES,
    MAX_TOC_BYTES,
    U32,
    U64,
    U8,
    BlobRef,
    CacheReader,
    CacheWriter,
    array_from_le,
    array_to_le,
)


def build(toc_extra: dict = None) -> tuple:
    sink = io.BytesIO()
    writer = CacheWriter(sink, level=6)
    blob = writer.blob(b"hello world")
    values = writer.array(array(U64, [1, 2, 3, 1 << 63]))
    toc = {"blob": blob.to_json(), "values": values.to_json()}
    toc.update(toc_extra or {})
    writer.finish(toc)
    assert writer.position == len(sink.getvalue())
    return sink.getvalue(), blob, values


def test_round_trip():
    raw, blob, values = build()
    reader = CacheReader(io.BytesIO(raw))
    assert reader.toc["blob"] == list(blob)
    assert reader.blob(reader.ref(reader.toc["blob"], "blob")) == b"hello world"
    assert list(reader.array(reader.toc["values"], U64, 4, "values")) == [1, 2, 3, 1 << 63]
    assert reader.file_size == len(raw)


def test_array_count_is_checked():
    raw, _, _ = build()
    reader = CacheReader(io.BytesIO(raw))
    with pytest.raises(CacheError, match="entries instead of"):
        reader.array(reader.toc["values"], U64, 5, "values")
    with pytest.raises(CacheError, match="whole"):
        reader.array(reader.toc["blob"], U64, None, "blob")  # 11 bytes


def test_little_endian_helpers():
    values = array(U32, [1, 0xDEADBEEF])
    data = array_to_le(values)
    assert data == struct.pack("<II", 1, 0xDEADBEEF)
    assert list(array_from_le(U32, data)) == [1, 0xDEADBEEF]
    assert array_to_le(array(U8, [1, 2])) == b"\x01\x02"
    with pytest.raises(CacheError):
        array_from_le(U32, b"\x00\x00\x00")


def test_writer_validation():
    with pytest.raises(ValueError):
        CacheWriter(io.BytesIO(), level=10)

    class Huge(bytes):
        def __len__(self):
            return MAX_BLOB_BYTES + 1

    with pytest.raises(ValueError):
        CacheWriter(io.BytesIO()).blob(Huge(b"x"))


def test_blob_ref_json():
    assert BlobRef(16, 4, 9).to_json() == [16, 4, 9]


def _reader(raw: bytes) -> CacheReader:
    return CacheReader(io.BytesIO(raw))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda raw: raw[:10], "too short"),
        (lambda raw: b"NOTCACHE" + raw[8:], "not a trace cache"),
        (lambda raw: raw[:8] + struct.pack("<I", FORMAT_VERSION + 1) + raw[12:], "format version"),
        (lambda raw: raw[:-24] + b"XXXXXXXX" + raw[-16:], "incomplete"),
        (lambda raw: raw[:-16] + struct.pack("<Q", len(raw)) + raw[-8:], "outside the file"),
        (lambda raw: raw[:-4] + b"\x00\x00\x00\x00", "checksum"),
    ],
)
def test_corrupt_containers(mutate, message):
    raw, _, _ = build()
    with pytest.raises(CacheError, match=message):
        _reader(mutate(raw))


def _with_toc(payload: bytes) -> bytes:
    sink = io.BytesIO()
    CacheWriter(sink)
    offset = sink.tell()
    sink.write(payload)
    sink.write(struct.pack("<8sQII", b"TRRTOC01", offset, len(payload), zlib.crc32(payload)))
    return sink.getvalue()


def test_bad_tables_of_contents():
    with pytest.raises(CacheError, match="corrupt"):
        _reader(_with_toc(b"not zlib at all"))
    with pytest.raises(CacheError, match="truncated"):
        _reader(_with_toc(zlib.compress(b"{}" * 100)[:-6]))
    with pytest.raises(CacheError, match="JSON"):
        _reader(_with_toc(zlib.compress(b"{not json")))
    with pytest.raises(CacheError, match="JSON"):
        _reader(_with_toc(zlib.compress(b"\xff\xfe")))
    with pytest.raises(CacheError, match="not an object"):
        _reader(_with_toc(zlib.compress(b"[1, 2]")))
    with pytest.raises(CacheError, match="outside"):
        _reader(_with_toc(b""))


def test_a_deeply_nested_table_of_contents_is_a_cache_error():
    """json.loads raises RecursionError on deep nesting; a crafted cache must not escape as that."""
    with pytest.raises(CacheError, match="not valid JSON"):
        _reader(_with_toc(zlib.compress(b"[" * 200000)))
    with pytest.raises(CacheError, match="not valid JSON"):
        _reader(_with_toc(zlib.compress(b'{"a":' * 100000)))


def test_a_table_of_contents_over_one_mebibyte_is_refused_before_parsing():
    assert MAX_TOC_BYTES == 1 << 20
    with pytest.raises(CacheError, match="too large"):
        _reader(_with_toc(zlib.compress(b"[]," * 400_000)))  # 1.2 MB that would build 400,000 lists
    with pytest.raises(ValueError, match="too large"):
        CacheWriter(io.BytesIO()).finish({"padding": "x" * MAX_TOC_BYTES})


def test_references_are_checked():
    raw, blob, _ = build()
    reader = _reader(raw)
    for bad in (None, [1, 2], [1, 2, "3"], [1.0, 2, 3], "x"):
        with pytest.raises(CacheError, match="malformed"):
            reader.ref(bad, "thing")
    with pytest.raises(CacheError, match="outside"):
        reader.ref([0, 4, 4], "thing")
    with pytest.raises(CacheError, match="outside"):
        reader.ref([blob.offset, 0, 4], "thing")
    with pytest.raises(CacheError, match="outside"):
        reader.ref([blob.offset, reader.data_end, 4], "thing")
    with pytest.raises(CacheError, match="implausible"):
        reader.ref([blob.offset, blob.length, MAX_BLOB_BYTES + 1], "thing")
    with pytest.raises(CacheError, match="implausible"):
        reader.ref([blob.offset, blob.length, -1], "thing")


def test_blob_size_must_match_exactly():
    raw, blob, _ = build()
    reader = _reader(raw)
    with pytest.raises(CacheError, match="recorded"):
        reader.blob(BlobRef(blob.offset, blob.length, blob.size + 1))
    with pytest.raises(CacheError, match="recorded"):
        reader.blob(BlobRef(blob.offset, blob.length, blob.size - 1))
    with pytest.raises(CacheError, match="recorded"):
        reader.blob(BlobRef(blob.offset, blob.length - 2, blob.size))


def test_corrupt_blob_data():
    raw, blob, _ = build()
    damaged = bytearray(raw)
    damaged[blob.offset + 3] ^= 0xFF
    reader = _reader(bytes(damaged))
    with pytest.raises(CacheError):
        reader.blob(BlobRef(*blob))


def test_trailing_garbage_inside_a_blob_is_rejected():
    sink = io.BytesIO()
    writer = CacheWriter(sink)
    offset = sink.tell()
    packed = zlib.compress(b"abc") + b"junk"
    sink.write(packed)
    writer.position += len(packed)
    writer.finish({"x": [offset, len(packed), 3]})
    reader = _reader(sink.getvalue())
    with pytest.raises(CacheError, match="recorded"):
        reader.blob(reader.ref(reader.toc["x"], "x"))


def test_unreadable_source():
    class Broken(io.BytesIO):
        def seek(self, *args):
            raise OSError("broken disk")

    with pytest.raises(CacheError, match="cannot be read"):
        CacheReader(Broken(b"x" * 100))


def test_short_read_is_truncation():
    raw, blob, _ = build()

    class Short(io.BytesIO):
        def read(self, size=-1):
            data = super().read(size)
            return data[:-1] if size == blob.length else data

    reader = CacheReader(Short(raw))
    with pytest.raises(CacheError, match="truncated"):
        reader.blob(BlobRef(*blob))


def test_read_failure_after_opening():
    raw, blob, _ = build()

    class Flaky(io.BytesIO):
        fail = False

        def read(self, size=-1):
            if Flaky.fail:
                raise OSError("device gone")
            return super().read(size)

    reader = CacheReader(Flaky(raw))
    Flaky.fail = True
    with pytest.raises(CacheError, match="cannot be read"):
        reader.blob(BlobRef(*blob))
