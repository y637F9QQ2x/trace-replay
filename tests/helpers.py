"""Shared helpers for the tests: index trace text in memory, rewrite caches, write files."""

from __future__ import annotations

import io
import json
import os
import struct
import zlib
from typing import Callable

from trace_replay.core.indexer import IndexOptions, index_trace
from trace_replay.core.source import TraceSource
from trace_replay.core.tracedb import TraceDB

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def fixture_text(name: str) -> str:
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as handle:
        return handle.read()


def cache_bytes(text: str, **options) -> bytes:
    """The cache file the indexer writes for ``text``."""
    sink = io.BytesIO()
    index_trace(TraceSource(io.BytesIO(text.encode("latin-1")), "test.trace"), sink, IndexOptions(**options))
    return sink.getvalue()


def open_text(text: str, cache_size: int = 64 << 20, **options) -> TraceDB:
    """A :class:`TraceDB` for ``text`` indexed in memory."""
    return TraceDB.from_file(io.BytesIO(cache_bytes(text, **options)), cache_bytes=cache_size)


def open_fixture(name: str, **options) -> TraceDB:
    return open_text(fixture_text(name), **options)


def read_toc(raw: bytes) -> tuple:
    """``(toc dict, toc offset)`` of a cache file's bytes."""
    _, offset, length, _ = struct.unpack("<8sQII", raw[-24:])
    return json.loads(zlib.decompress(raw[offset:offset + length])), offset


def rewrite_toc(raw: bytes, mutate: Callable[[dict], None]) -> bytes:
    """The cache with its table of contents changed by ``mutate`` (and a valid trailer)."""
    toc, offset = read_toc(raw)
    mutate(toc)
    packed = zlib.compress(json.dumps(toc).encode("utf-8"))
    return raw[:offset] + packed + struct.pack("<8sQII", b"TRRTOC01", offset, len(packed), zlib.crc32(packed))


def write(path: str, text: str, newline: str = "\n") -> str:
    with open(path, "w", encoding="latin-1", newline=newline) as handle:
        handle.write(text)
    return path
