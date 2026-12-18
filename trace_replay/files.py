"""Opening trace and cache files, and writing new caches: the plugin's only file system access.

The core (:mod:`.core`) reads and writes only the file objects it is handed and never
opens, creates or removes a file by name.  This module does that for the plugin and for
scripts:

* :func:`open_source` opens a trace file (a regular file only, without blocking on a
  named pipe);
* :func:`open_cache` opens a cache file as a :class:`~.core.tracedb.TraceDB`;
* :func:`build_cache_file` indexes a trace into a new cache file;
* :func:`load_trace` reuses a cache that matches the trace, or indexes the trace again.

It imports only the standard library and the core, so scripts can use it outside
Binary Ninja.  It deletes exactly one kind of file: the ``.partial`` cache file that
:func:`build_cache_file` created itself in the same call.  It removes that file when
indexing fails or is cancelled (see :func:`_remove_own_partial_file`), and on Windows,
when the finished file cannot be renamed over a cache that is still open, opens it so
that the system deletes it once it is closed (see :func:`_open_deleted_on_close`).
"""

from __future__ import annotations

import os
import stat
import tempfile
from typing import BinaryIO, Callable, Optional

from .core.errors import CacheError, ParseError
from .core.indexer import IndexOptions, index_trace
from .core.loader import CACHE_SUFFIX, cache_matches_source, toc_matches_source
from .core.source import TraceSource, basename
from .core.store import CacheReader
from .core.tracedb import DEFAULT_CACHE_BYTES, TraceDB

__all__ = ("CACHE_SUFFIX", "PARTIAL_SUFFIX", "build_cache_file", "cache_matches", "load_trace", "open_cache",
           "open_source")

PARTIAL_SUFFIX = ".partial"
"""The suffix of the unfinished cache file :func:`build_cache_file` writes before renaming it."""


# ------------------------------------------------------------------------ opening


def _open_without_blocking(path: str, flags: int) -> int:
    """``os.open`` with ``O_NONBLOCK`` where the system has it: opening a named pipe then returns at once."""
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0))


def open_source(path: str) -> TraceSource:
    """Open the trace file at ``path`` (:class:`OSError` if it cannot be opened).

    Only a regular file is accepted (:class:`~.core.errors.ParseError` otherwise): a pipe
    or a device such as ``/dev/zero`` can stream without end.  The file is opened without
    blocking (which changes nothing for a regular file), so a named pipe with no writer
    is refused at once instead of hanging the open.
    """
    raw = open(path, "rb", opener=_open_without_blocking)
    try:
        status = os.fstat(raw.fileno())
        if not stat.S_ISREG(status.st_mode):
            raise ParseError(f"{basename(path) or path} is not a regular file")
        return TraceSource(raw, basename(path), status.st_size, mtime_ns=status.st_mtime_ns)
    except BaseException:
        raw.close()
        raise


def open_cache(path: str, cache_bytes: int = DEFAULT_CACHE_BYTES) -> TraceDB:
    """Open the cache file at ``path`` (:class:`~.core.errors.CacheError` when it is not a valid cache).

    The returned :class:`TraceDB` owns the file and closes it in :meth:`TraceDB.close`.
    """
    handle = open(path, "rb")
    try:
        return TraceDB.from_file(handle, owns=True, cache_bytes=cache_bytes)
    except BaseException:
        handle.close()
        raise


def _open_owned(handle: BinaryIO) -> TraceDB:
    """A :class:`TraceDB` that owns the open cache file ``handle`` (closed here when it is not a valid cache)."""
    try:
        return TraceDB.from_file(handle, owns=True)
    except BaseException:
        handle.close()
        raise


def cache_matches(db: TraceDB, trace_path: str, options: Optional[IndexOptions] = None) -> bool:
    """Whether ``db`` was built from the file at ``trace_path`` with the same architecture choice.

    See :func:`~.core.loader.cache_matches_source`; a trace that cannot be opened never matches.
    """
    try:
        with open_source(trace_path) as source:
            return cache_matches_source(db, source, options)
    except (OSError, ValueError):
        return False


def _open_matching_cache(cache_path: str, trace_path: str, options: Optional[IndexOptions]) -> Optional[TraceDB]:
    """The cache at ``cache_path`` when it was built from the trace at ``trace_path`` (None otherwise).

    Only the table of contents is read before the cache is compared with the trace (see
    :func:`~.core.loader.toc_matches_source`): a cache planted beside the trace is not
    inflated unless it describes that very file, and one that is invalid anyway is None.
    """
    handle = open(cache_path, "rb")
    try:
        reader = CacheReader(handle)
        try:
            with open_source(trace_path) as source:
                matches = toc_matches_source(reader.toc, source, options)
        except (OSError, ValueError):
            matches = False  # indexing it says why it cannot be read
        if matches:
            return TraceDB(reader, handle)
    except CacheError:
        pass
    except BaseException:
        handle.close()
        raise
    handle.close()
    return None


# ------------------------------------------------------------------------ writing


def _open_deleted_on_close(path: str, flags: int) -> int:
    """``os.open`` with Windows' ``O_TEMPORARY``: the system deletes the file once its last handle closes.

    The second (and last) way the plugin deletes a file; see the ALLOW-LIST below.  It is
    only ever the opener of the finished ``.partial`` file :func:`build_cache_file` created
    in the same call; anything not named ``*.partial`` is refused with :class:`ValueError`.
    """
    if not basename(path).endswith(PARTIAL_SUFFIX):
        raise ValueError(f"refusing to open {path!r} for deletion: only an unfinished cache file is ever deleted")
    return os.open(path, flags | os.O_TEMPORARY)


def build_cache_file(
    trace_path: str,
    cache_path: str,
    options: Optional[IndexOptions] = None,
    progress: Optional[Callable[[int, int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
    *,
    locked: Optional[list] = None,
) -> dict:
    """Index the trace at ``trace_path`` into the cache file ``cache_path``; returns the table of contents.

    The trace is opened (and checked to be a regular file) before anything is created.
    The cache is written to a new, uniquely named ``<cache name>.<random>.partial`` file
    beside ``cache_path`` (created exclusively, so a file or link planted under a fixed
    name is never followed, and two runs never share one) and renamed into place only
    when complete, so an interrupted run never leaves a cache that looks valid; on
    failure or cancellation only that partial file, created by this call, is removed.

    On Windows a cache file that an open trace still reads cannot be replaced.  With a
    ``locked`` list, the finished file is then not discarded: it is opened (for reading,
    deleted by the system when that handle is closed) and appended to ``locked``, and
    ``cache_path`` keeps the old cache.  Without the list the :class:`PermissionError`
    is raised as before.
    """
    folder = os.path.dirname(cache_path) or "."
    with open_source(trace_path) as source:  # validate the trace before touching the cache folder
        os.makedirs(folder, exist_ok=True)
        handle, partial = tempfile.mkstemp(dir=folder, prefix=os.path.basename(cache_path) + ".",
                                           suffix=PARTIAL_SUFFIX)
        try:
            with os.fdopen(handle, "w+b") as sink:
                toc = index_trace(source, sink, options, progress, cancelled)
            try:
                os.replace(partial, cache_path)
            except PermissionError:
                if locked is None or not hasattr(os, "O_TEMPORARY"):
                    raise
                locked.append(open(partial, "rb", opener=_open_deleted_on_close))
        except BaseException:
            _remove_own_partial_file(partial)  # the file mkstemp created for this call, never another
            raise
    return toc


# ----------------------------------------------------------- the one file deletion
#
# ALLOW-LIST.  Two functions in the plugin delete a file, both only the path
# tempfile.mkstemp has just returned to build_cache_file in the same call (a new file
# with a random name, created exclusively by that call).  Never pass either any other path.
#
# * _remove_own_partial_file: tests/test_engineering_rules.py allows os.remove in this
#   one function, and tests/test_files.py checks that build_cache_file is its only
#   caller.  It runs only when that call failed before renaming the file into place.
# * _open_deleted_on_close (above): tests/test_engineering_rules.py allows O_TEMPORARY
#   (the system's delete-on-close) in this one function, and tests/test_files.py checks
#   that build_cache_file is its only user, as the opener of that same partial file.  It
#   runs only on Windows, when the finished file cannot be renamed over an open cache.


def _remove_own_partial_file(path: str) -> None:
    """Remove the unfinished cache file :func:`build_cache_file` created in this call (a missing file is fine).

    Anything not named ``*.partial`` is refused with :class:`ValueError` and left alone.
    """
    if not basename(path).endswith(PARTIAL_SUFFIX):
        raise ValueError(f"refusing to remove {path!r}: only an unfinished cache file is ever removed")
    try:
        os.remove(path)
    except OSError:
        pass


# ------------------------------------------------------------------------ loading


def load_trace(
    trace_path: str,
    cache_path: Optional[str] = None,
    options: Optional[IndexOptions] = None,
    progress: Optional[Callable[[int, int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> tuple:
    """``(TraceDB, reused)`` for the trace at ``trace_path``.

    With ``cache_path``, a cache there that matches the trace file (same fingerprint,
    modification time and architecture choice) is opened at once; otherwise the trace
    is indexed into that path first.  Without ``cache_path`` the index goes to an
    anonymous temporary file that disappears when the trace is closed.

    ``reused`` is True when an existing cache was opened without reading the trace.
    Raises :class:`~.core.errors.ParseError` when the trace holds nothing usable,
    :class:`~.core.errors.Cancelled` when ``cancelled()`` turns True, and :class:`OSError`
    when a file cannot be read or written.
    """
    if cache_path is not None:
        if os.path.isfile(cache_path):
            db = _open_matching_cache(cache_path, trace_path, options)
            if db is not None:
                return db, True
        locked: list = []
        build_cache_file(trace_path, cache_path, options, progress, cancelled, locked=locked)
        if locked:
            # The old cache is held open by a loaded trace (Windows): use the new index from
            # its unrenamed file rather than indexing the whole trace a second time.
            return _open_owned(locked[0]), False
        return open_cache(cache_path), False
    handle = tempfile.TemporaryFile()
    try:
        with open_source(trace_path) as source:
            index_trace(source, handle, options, progress, cancelled)
        return TraceDB.from_file(handle, owns=True), False
    except BaseException:
        handle.close()
        raise
