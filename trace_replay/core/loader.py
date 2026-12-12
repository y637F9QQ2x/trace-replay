"""Deciding whether an existing trace cache still fits its trace.

The core never opens files by name: :func:`trace_replay.files.load_trace` opens the
trace and its cache, and asks :func:`cache_matches_source` whether the cache can be
reused or the trace must be indexed again.
"""

from __future__ import annotations

from typing import Optional

from .indexer import IndexOptions
from .source import TraceSource
from .tracedb import TraceDB

__all__ = ("CACHE_SUFFIX", "cache_matches_source")

CACHE_SUFFIX = ".trcache"
"""The file name suffix of a cache kept next to its trace."""


def cache_matches_source(db: TraceDB, source: TraceSource, options: Optional[IndexOptions] = None) -> bool:
    """Whether ``db`` was built from ``source`` with the same architecture choice.

    The trace must have the same fingerprint (size and sampled content) and the same
    modification time: an edited or re-recorded trace of the same size is indexed again.
    A cache that does not record the time (as 1.0.0 wrote them) does not match a file
    on disk, so it is rebuilt once.
    """
    options = options or IndexOptions()
    if db.forced_architecture != options.architecture:
        return False
    return source.fingerprint() == db.source_fingerprint and source.mtime_ns == db.source_mtime
