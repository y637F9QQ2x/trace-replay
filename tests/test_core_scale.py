"""Large traces: memory stays bounded while indexing, and queries stay fast.

The memory test always runs (it compares two trace sizes, so machine speed does not
matter).  The throughput test needs a few million lines and wall-clock bounds, so it
only runs with ``TRACE_REPLAY_PERF=1`` (CI runners differ too much in speed).
"""

from __future__ import annotations

import os
import random
import time
import tracemalloc

import pytest

import tracegen
from trace_replay.core.indexer import IndexOptions, build_cache_file
from trace_replay.core.loader import load_trace
from trace_replay.core.tracedb import TraceDB

PERF = bool(os.environ.get("TRACE_REPLAY_PERF"))


def _peak_while_indexing(trace: str, cache: str) -> int:
    tracemalloc.start()
    try:
        build_cache_file(trace, cache, IndexOptions(segment_steps=1024))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak


def test_indexing_memory_does_not_grow_with_the_trace(tmp_path):
    small, large = str(tmp_path / "small.trace"), str(tmp_path / "large.trace")
    tracegen.write_large(small, 15_000, seed=1)
    tracegen.write_large(large, 60_000, seed=1)
    peak_small = _peak_while_indexing(small, small + ".trcache")
    peak_large = _peak_while_indexing(large, large + ".trcache")
    # four times the lines: a linear index would need about four times the memory
    assert peak_large < 2 * peak_small + (1 << 20), (peak_small, peak_large)
    assert peak_large < 32 << 20
    with TraceDB.open(large + ".trcache") as db:
        assert db.step_count == 60_000 and db.segment_count == 59
        assert db.pc(59_999) == 0x140001000 + 4 * (59_999 % 4096)


def test_queries_over_many_segments(tmp_path):
    trace = str(tmp_path / "t.trace")
    tracegen.write_large(trace, 40_000, seed=2, loop=512)
    db, _ = load_trace(trace, trace + ".trcache", IndexOptions(segment_steps=256))
    with db:
        assert db.segment_count == 157
        target = 0x140001000 + 4 * 100
        assert db.next_execution(target, -1) == 100
        assert db.next_execution(target, 100) == 612
        assert db.prev_execution(target, db.step_count) == 39_524
        write = db.next_access(0x20000000 + 8 * 35, -1, 2, 8)
        assert write == 34  # written on line 35, by the instruction of step 34
        density = db.execution_density(target, 100)
        assert not density.exact and density.total >= 78
        snapshot = db.memory(30_000, 0x14F000 - 0x200, 0x208)
        assert snapshot.complete and sum(1 for flag in snapshot.known if flag) > 0


@pytest.mark.skipif(not PERF, reason="set TRACE_REPLAY_PERF=1 to run the multi-million-line benchmark")
def test_multi_million_line_trace(tmp_path):
    steps = int(os.environ.get("TRACE_REPLAY_PERF_STEPS", "3000000"))
    trace = str(tmp_path / "big.trace")
    size = tracegen.write_large(trace, steps, seed=3)
    tracemalloc.start()
    started = time.perf_counter()
    build_cache_file(trace, trace + ".trcache")
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rate = steps / elapsed
    print(f"\n{steps:,} lines ({size / 1e6:.0f} MB) indexed in {elapsed:.1f} s = {rate:,.0f} lines/s, "
          f"peak traced memory {peak / 1e6:.1f} MB, cache {os.path.getsize(trace + '.trcache') / 1e6:.1f} MB")
    assert peak < 200 << 20
    assert rate > 20_000  # an algorithmic regression, not a slow runner, would fail this
    rng = random.Random(4)
    with TraceDB.open(trace + ".trcache") as db:
        started = time.perf_counter()
        for _ in range(200):
            step = rng.randrange(db.step_count)
            db.registers(step)
            db.memory(step, 0x14F000 - 0x100, 0x100)
            db.next_access(0x20000000 + 8 * rng.randrange(100003), step, 3, 8)
            db.prev_execution(0x140001000 + 4 * rng.randrange(4096), step)
        per_query = (time.perf_counter() - started) / 800
        print(f"average query {per_query * 1000:.2f} ms")
        assert per_query < 0.5
