"""Whether a cache still fits its trace: fingerprint, modification time and architecture choice.

These checks run on in-memory streams only; opening files by name is ``trace_replay.files``
(``tests/test_files.py``).
"""

from __future__ import annotations

import io

from helpers import cache_bytes, fixture_text, rewrite_toc
from trace_replay.core.indexer import IndexOptions, index_trace
from trace_replay.core.loader import CACHE_SUFFIX, cache_matches_source, toc_matches_source
from trace_replay.core.source import TraceSource
from trace_replay.core.store import CacheReader
from trace_replay.core.tracedb import TraceDB

TEXT = fixture_text("x86_frame.trace")


def source_of(text: str, mtime_ns=None) -> TraceSource:
    return TraceSource(io.BytesIO(text.encode("latin-1")), "run.trace", mtime_ns=mtime_ns)


def db_of(text: str, mtime_ns=None, **options) -> TraceDB:
    sink = io.BytesIO()
    with source_of(text, mtime_ns) as source:
        index_trace(source, sink, IndexOptions(**options))
    return TraceDB.from_file(sink, owns=True)


def test_the_cache_suffix():
    assert CACHE_SUFFIX == ".trcache"


def test_the_same_trace_matches():
    with db_of(TEXT, 1234) as db, source_of(TEXT, 1234) as source:
        assert db.source_mtime == 1234
        assert cache_matches_source(db, source)
        assert cache_matches_source(db, source, IndexOptions())
    with db_of(TEXT) as db, source_of(TEXT) as source:  # neither knows a modification time
        assert cache_matches_source(db, source)


def test_another_modification_time_does_not_match():
    with db_of(TEXT, 1234) as db:
        with source_of(TEXT, 1235) as source:
            assert not cache_matches_source(db, source)
        with source_of(TEXT) as source:
            assert not cache_matches_source(db, source)


def test_changed_content_does_not_match():
    with db_of(TEXT, 1234) as db:
        with source_of(TEXT + "eip=0x77001240\n", 1234) as longer:
            assert not cache_matches_source(db, longer)
        same_size = TEXT.replace("eax=0x3e8", "eax=0x3e9", 1)
        assert len(same_size) == len(TEXT) and same_size != TEXT
        with source_of(same_size, 1234) as edited:  # within a sampled region: the fingerprint differs
            assert not cache_matches_source(db, edited)


def test_another_architecture_choice_does_not_match():
    with db_of(TEXT, 1, architecture="x86") as forced, source_of(TEXT, 1) as source:
        assert forced.forced_architecture == "x86"
        assert cache_matches_source(forced, source, IndexOptions(architecture="x86"))
        assert not cache_matches_source(forced, source)
        assert not cache_matches_source(forced, source, IndexOptions(architecture="arm"))
    with db_of(TEXT, 1) as detected, source_of(TEXT, 1) as source:
        assert not cache_matches_source(detected, source, IndexOptions(architecture="x86"))


def test_a_cache_without_the_modification_time_never_matches_a_file_on_disk():
    raw = cache_bytes(TEXT)
    old = TraceDB.from_file(io.BytesIO(rewrite_toc(raw, lambda toc: toc["source"].pop("mtime_ns"))))
    assert old.source_mtime is None
    with source_of(TEXT, 99) as on_disk:
        assert not cache_matches_source(old, on_disk)
    old.close()


def _toc(text: str, mtime_ns=None, **options) -> dict:
    sink = io.BytesIO()
    with source_of(text, mtime_ns) as source:
        index_trace(source, sink, IndexOptions(**options))
    return CacheReader(sink).toc


def test_the_table_of_contents_alone_says_whether_a_cache_fits():
    """The check runs before any table is loaded: a cache planted beside a trace is not inflated unless it fits."""
    toc = _toc(TEXT, 1234)
    with source_of(TEXT, 1234) as source:
        assert toc_matches_source(toc, source) and toc_matches_source(toc, source, IndexOptions())
        assert not toc_matches_source(toc, source, IndexOptions(architecture="x86"))
    with source_of(TEXT, 1235) as source:
        assert not toc_matches_source(toc, source)
    with source_of(TEXT + "eip=0x77001240\n", 1234) as source:
        assert not toc_matches_source(toc, source)
    forced = _toc(TEXT, 7, architecture="x86")
    with source_of(TEXT, 7) as source:
        assert toc_matches_source(forced, source, IndexOptions(architecture="x86"))
        assert not toc_matches_source(forced, source)
    with source_of(TEXT) as source:  # neither knows a modification time
        assert toc_matches_source(_toc(TEXT), source)


def test_a_malformed_table_of_contents_never_fits():
    good = _toc(TEXT, 5)
    variants = [None, [], "toc", {}, {**good, "source": None}, {**good, "source": {"fingerprint": 5, "mtime_ns": 5}},
                {**good, "source": {**good["source"], "mtime_ns": "5"}}, {**good, "source": {"mtime_ns": 5}},
                {**good, "source": {**good["source"], "mtime_ns": 5.0}}, {**good, "options": {"architecture": "arm"}},
                {**good, "source": {**good["source"], "mtime_ns": True}}]
    with source_of(TEXT, 5) as source:
        assert toc_matches_source(good, source)
        for variant in variants:
            assert not toc_matches_source(variant, source), variant
        missing = dict(good)
        del missing["options"]  # no recorded choice reads as automatic detection
        assert toc_matches_source(missing, source)
        assert not toc_matches_source(missing, source, IndexOptions(architecture="x86"))
