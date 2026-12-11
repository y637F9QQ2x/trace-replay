"""Opening a trace: reuse a valid cache, or index the text into a new one.

:func:`load_trace` is what the plugin and scripts call.  With a cache path, a cache that
matches the trace file (same fingerprint and architecture choice) is opened at once;
otherwise the trace is indexed into that path first.  Without a cache path the index
goes to an anonymous temporary file that disappears when the trace is closed.
"""

from __future__ import annotations

import os
import tempfile
from typing import Callable, Optional

from .errors import CacheError
from .indexer import IndexOptions, build_cache_file, index_trace
from .source import open_source
from .tracedb import TraceDB

__all__ = ("CACHE_SUFFIX", "cache_matches", "load_trace")

CACHE_SUFFIX = ".trcache"
"""The file name suffix of a cache kept next to its trace."""


def cache_matches(db: TraceDB, trace_path: str, options: Optional[IndexOptions] = None) -> bool:
    """Whether ``db`` was built from the file at ``trace_path`` with the same architecture choice."""
    options = options or IndexOptions()
    if db.forced_architecture != options.architecture:
        return False
    try:
        with open_source(trace_path) as source:
            return source.fingerprint() == db.source_fingerprint
    except (OSError, ValueError):
        return False


def load_trace(
    trace_path: str,
    cache_path: Optional[str] = None,
    options: Optional[IndexOptions] = None,
    progress: Optional[Callable[[int, int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> tuple:
    """``(TraceDB, reused)`` for the trace at ``trace_path``.

    ``reused`` is True when an existing cache was opened without reading the trace.
    Raises :class:`~.errors.ParseError` when the trace holds nothing usable,
    :class:`~.errors.Cancelled` when ``cancelled()`` turns True, and :class:`OSError`
    when a file cannot be read or written.
    """
    if cache_path is not None:
        if os.path.isfile(cache_path):
            try:
                db = TraceDB.open(cache_path)
            except CacheError:
                db = None
            if db is not None:
                if cache_matches(db, trace_path, options):
                    return db, True
                db.close()
        build_cache_file(trace_path, cache_path, options, progress, cancelled)
        return TraceDB.open(cache_path), False
    handle = tempfile.TemporaryFile()
    try:
        with open_source(trace_path) as source:
            index_trace(source, handle, options, progress, cancelled)
        return TraceDB.from_file(handle, owns=True), False
    except BaseException:
        handle.close()
        raise
