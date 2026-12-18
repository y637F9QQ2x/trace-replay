"""Deciding whether an existing trace cache still fits its trace.

The core never opens files by name: :func:`trace_replay.files.load_trace` opens the
trace and its cache, and asks :func:`toc_matches_source` (with only the cache's table of
contents read) whether the cache can be reused or the trace must be indexed again;
:func:`cache_matches_source` asks the same of an opened :class:`TraceDB`.
"""

from __future__ import annotations

from typing import Any, Optional

from .indexer import IndexOptions
from .source import TraceSource
from .tracedb import TraceDB

__all__ = ("CACHE_SUFFIX", "cache_matches_source", "toc_matches_source")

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


def toc_matches_source(toc: Any, source: TraceSource, options: Optional[IndexOptions] = None) -> bool:
    """:func:`cache_matches_source` for a cache's table of contents, before any table is loaded.

    A cache found beside a trace may have been put there by someone else: it is compared
    with the trace from its few recorded facts first, so one that does not describe this
    very file is never inflated.  Anything malformed does not match.
    """
    options = options or IndexOptions()
    if not isinstance(toc, dict):
        return False
    recorded = toc.get("options")
    if (recorded.get("architecture") if isinstance(recorded, dict) else None) != options.architecture:
        return False
    described = toc.get("source")
    if not isinstance(described, dict) or not isinstance(described.get("fingerprint"), str):
        return False
    mtime = described.get("mtime_ns")
    return (source.fingerprint() == described["fingerprint"]
            and source.mtime_ns == (mtime if type(mtime) is int else None))
