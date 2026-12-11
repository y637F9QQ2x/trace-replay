"""Exceptions the core raises on purpose."""

from __future__ import annotations

from typing import Optional

__all__ = ("CacheError", "Cancelled", "ParseError", "TraceReplayError")


class TraceReplayError(Exception):
    """Base class of every error Tenet Trace Explorer raises on purpose."""


class ParseError(TraceReplayError, ValueError):
    """The trace text cannot be used: no instruction, no program counter, unknown architecture.

    Malformed *lines* never raise: they are skipped and counted.  ``line`` is the 1-based
    line number of the problem when one line is to blame.
    """

    def __init__(self, message: str, line: Optional[int] = None) -> None:
        super().__init__(message if line is None else f"line {line}: {message}")
        self.reason = message
        self.line = line


class CacheError(TraceReplayError):
    """A trace cache file is unreadable, truncated, corrupt, stale or of another format version."""


class Cancelled(TraceReplayError):
    """A long operation was cancelled by the user."""
