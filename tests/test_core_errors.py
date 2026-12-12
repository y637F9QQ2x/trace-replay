"""The exceptions the core raises on purpose."""

from __future__ import annotations

import pytest

from trace_replay.core.errors import CacheError, Cancelled, ParseError, TraceReplayError


def test_parse_error_names_its_line():
    error = ParseError("x", line=3)
    assert str(error) == "line 3: x" and error.reason == "x" and error.line == 3
    plain = ParseError("no instruction")
    assert str(plain) == "no instruction" and plain.reason == "no instruction" and plain.line is None


def test_the_error_hierarchy():
    assert issubclass(ParseError, TraceReplayError) and issubclass(ParseError, ValueError)
    assert issubclass(CacheError, TraceReplayError) and not issubclass(CacheError, ValueError)
    assert issubclass(Cancelled, TraceReplayError) and not issubclass(Cancelled, ValueError)
    assert issubclass(TraceReplayError, Exception)


@pytest.mark.parametrize("kind", [ParseError, CacheError, Cancelled])
def test_one_handler_catches_them_all(kind):
    with pytest.raises(TraceReplayError):
        raise kind("failed")
