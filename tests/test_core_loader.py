"""Opening traces through their cache: reuse, staleness, corruption and the no-cache mode."""

from __future__ import annotations

import gzip

import pytest

from helpers import fixture_text
from trace_replay.core.errors import Cancelled, ParseError
from trace_replay.core.indexer import IndexOptions
from trace_replay.core.loader import CACHE_SUFFIX, cache_matches, load_trace
from trace_replay.core.tracedb import TraceDB


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "run.trace"
    path.write_text(fixture_text("x86_frame.trace"))
    return path


def test_first_load_builds_and_second_load_reuses(trace):
    cache = str(trace) + CACHE_SUFFIX
    db, reused = load_trace(str(trace), cache)
    assert not reused and db.step_count == 21
    db.close()
    db, reused = load_trace(str(trace), cache)
    assert reused and db.step_count == 21
    db.close()


def test_a_changed_trace_is_indexed_again(trace):
    cache = str(trace) + CACHE_SUFFIX
    load_trace(str(trace), cache)[0].close()
    trace.write_text(fixture_text("x86_frame.trace") + "eip=0x77001240\n")
    db, reused = load_trace(str(trace), cache)
    assert not reused and db.step_count == 22
    db.close()


def test_a_different_architecture_choice_is_indexed_again(trace):
    cache = str(trace) + CACHE_SUFFIX
    load_trace(str(trace), cache)[0].close()
    db, reused = load_trace(str(trace), cache, IndexOptions(architecture="x86"))
    assert not reused and db.forced_architecture == "x86"
    db.close()
    db, reused = load_trace(str(trace), cache, IndexOptions(architecture="x86"))
    assert reused
    db.close()


def test_a_corrupt_cache_is_replaced(trace):
    cache = trace.parent / ("run.trace" + CACHE_SUFFIX)
    cache.write_bytes(b"garbage" * 10)
    db, reused = load_trace(str(trace), str(cache))
    assert not reused and db.step_count == 21
    db.close()


def test_without_a_cache_file(trace, tmp_path):
    db, reused = load_trace(str(trace))
    assert not reused and db.step_count == 21
    db.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.trace"]


def test_failures_propagate(tmp_path, trace):
    bad = tmp_path / "bad.trace"
    bad.write_text("nothing here\n")
    with pytest.raises(ParseError):
        load_trace(str(bad))
    with pytest.raises(ParseError):
        load_trace(str(bad), str(bad) + CACHE_SUFFIX)
    with pytest.raises(OSError):
        load_trace(str(tmp_path / "missing.trace"))
    from trace_replay.core import indexer

    original = indexer.PROGRESS_LINES
    indexer.PROGRESS_LINES = 1
    try:
        with pytest.raises(Cancelled):
            load_trace(str(trace), None, None, None, lambda: True)
    finally:
        indexer.PROGRESS_LINES = original


def test_gzip_traces_load(tmp_path):
    path = tmp_path / "run.trace.gz"
    path.write_bytes(gzip.compress(fixture_text("arm_thumb.trace").encode()))
    db, _ = load_trace(str(path), str(path) + CACHE_SUFFIX)
    assert db.arch.name == "arm" and db.step_count == 9
    db.close()


def test_cache_matches(trace, tmp_path):
    cache = str(trace) + CACHE_SUFFIX
    load_trace(str(trace), cache)[0].close()
    with TraceDB.open(cache) as db:
        assert cache_matches(db, str(trace))
        assert not cache_matches(db, str(trace), IndexOptions(architecture="arm"))
        assert not cache_matches(db, str(tmp_path / "missing"))
