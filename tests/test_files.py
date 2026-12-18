"""The file system side, outside the core: opening traces and caches, writing caches, loading traces."""

from __future__ import annotations

import ast
import gzip
import inspect
import io
import os
import struct
import zlib

import pytest

from helpers import cache_bytes, fixture_text, read_toc
from trace_replay import files
from trace_replay.core import indexer
from trace_replay.core.errors import CacheError, Cancelled, ParseError
from trace_replay.core.indexer import IndexOptions
from trace_replay.core.source import SAMPLE_BYTES, fingerprint
from trace_replay.files import (
    CACHE_SUFFIX,
    PARTIAL_SUFFIX,
    build_cache_file,
    cache_matches,
    load_trace,
    open_cache,
    open_source,
)

TEXT = "eax=0x1,eip=0x10\neip=0x11,mr=0x20:00\n\neip=0x12"


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "run.trace"
    path.write_text(fixture_text("x86_frame.trace"))
    return path


# -- open_source ---------------------------------------------------------------------------------


def test_source_fingerprint_matches_the_function(tmp_path):
    path = tmp_path / "trace.txt"
    path.write_bytes(TEXT.encode())
    with open_source(str(path)) as source:
        assert source.name == "trace.txt"
        assert source.fingerprint() == fingerprint(io.BytesIO(TEXT.encode()))


def test_open_source_missing_file(tmp_path):
    with pytest.raises(OSError):
        open_source(str(tmp_path / "missing.trace"))


def test_open_source_refuses_what_is_not_a_regular_file(tmp_path):
    """A device or a pipe can stream without end (``/dev/zero``); ``os.devnull`` is a device on every OS."""
    with pytest.raises(ParseError, match="not a regular file"):
        open_source(os.devnull)
    with pytest.raises(OSError):  # a directory cannot be opened as a file at all
        open_source(str(tmp_path))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="named pipes are a POSIX feature")
def test_open_source_refuses_a_named_pipe_without_hanging(tmp_path):
    """open() of a FIFO with no writer blocks forever; the file is opened without blocking, then refused."""
    import threading

    fifo = tmp_path / "trace.fifo"
    os.mkfifo(str(fifo))
    outcome = []

    def attempt() -> None:
        try:
            open_source(str(fifo))
            outcome.append("opened")
        except ParseError as exc:
            outcome.append(str(exc))
        except BaseException as exc:  # reported below
            outcome.append(repr(exc))

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(10)
    if worker.is_alive():  # unblock the stuck open so the test run can end
        with open(str(fifo), "wb"):
            pass
        worker.join(10)
        pytest.fail("open_source blocked on a named pipe")
    assert outcome == ["trace.fifo is not a regular file"]


def test_trace_sources_know_the_modification_time(tmp_path):
    path = tmp_path / "trace.txt"
    path.write_bytes(TEXT.encode())
    with open_source(str(path)) as source:
        assert source.mtime_ns == os.stat(path).st_mtime_ns


def test_open_source_closes_the_file_on_failure(tmp_path):
    path = tmp_path / "t.gz"
    path.write_bytes(b"\x1f\x8b\x08\x00garbage")
    with pytest.raises(ParseError):
        open_source(str(path))
    path.rename(tmp_path / "moved.gz")  # Windows would refuse while a handle is open


# -- open_cache ----------------------------------------------------------------------------------


def test_open_cache_owns_its_file(tmp_path):
    path = tmp_path / "x.trcache"
    path.write_bytes(cache_bytes(fixture_text("x86_frame.trace")))
    with open_cache(str(path)) as db:
        assert db.step_count == 21
        handle = db._owned
        assert handle is not None and not handle.closed
    assert db._owned is None and handle.closed
    path.rename(tmp_path / "moved.trcache")  # the handle is closed


def test_open_cache_closes_the_file_of_an_invalid_cache(tmp_path):
    bad = tmp_path / "bad.trcache"
    bad.write_bytes(b"not a cache at all, sorry" * 4)
    with pytest.raises(CacheError):
        open_cache(str(bad))
    bad.rename(tmp_path / "moved.trcache")  # Windows would refuse while a handle is open
    with pytest.raises(OSError):
        open_cache(str(tmp_path / "missing.trcache"))


# -- build_cache_file ----------------------------------------------------------------------------


def test_build_cache_file(tmp_path):
    trace = tmp_path / "run.trace"
    trace.write_text(fixture_text("x86_frame.trace"))
    folder = tmp_path / "nested" / "folder"
    cache = folder / "run.trcache"
    toc = build_cache_file(str(trace), str(cache))
    assert toc["steps"] == 21
    assert cache.is_file() and not list(folder.glob("*.partial"))
    assert sorted(path.name for path in folder.iterdir()) == ["run.trcache"]
    with open_cache(str(cache)) as db:
        assert db.step_count == 21 and db.source_name == "run.trace"


def test_build_cache_file_removes_the_partial_file(tmp_path, monkeypatch):
    bad = tmp_path / "bad.trace"
    bad.write_text("nothing useful\n")
    cache = tmp_path / "bad.trcache"
    with pytest.raises(ParseError):
        build_cache_file(str(bad), str(cache))
    assert not cache.exists() and not list(tmp_path.glob("*.partial"))
    monkeypatch.setattr(indexer, "PROGRESS_LINES", 1)
    good = tmp_path / "good.trace"
    good.write_text(fixture_text("x86_frame.trace"))
    with pytest.raises(Cancelled):
        build_cache_file(str(good), str(cache), cancelled=lambda: True)
    assert not cache.exists() and not list(tmp_path.glob("*.partial"))
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bad.trace", "good.trace"]


def test_a_partial_file_another_run_left_is_never_touched(tmp_path):
    """The cache is written to a new, uniquely named file: a '<cache>.partial' of another run survives."""
    trace = tmp_path / "run.trace"
    trace.write_text(fixture_text("x86_frame.trace"))
    bad = tmp_path / "bad.trace"
    bad.write_text("nothing useful\n")
    cache = tmp_path / "run.trcache"
    other = tmp_path / "run.trcache.partial"
    other.write_bytes(b"another run is writing this")
    with pytest.raises(ParseError):
        build_cache_file(str(bad), str(cache))
    assert other.read_bytes() == b"another run is writing this"
    build_cache_file(str(trace), str(cache))
    assert other.read_bytes() == b"another run is writing this" and cache.is_file()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bad.trace", "run.trace", "run.trcache",
                                                                 "run.trcache.partial"]


def test_a_link_planted_at_the_partial_name_is_not_followed(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"precious")
    trace = tmp_path / "run.trace"
    trace.write_text(fixture_text("x86_frame.trace"))
    cache = tmp_path / "run.trcache"
    try:
        os.symlink(str(victim), str(tmp_path / "run.trcache.partial"))
    except (AttributeError, NotImplementedError, OSError):
        pytest.skip("symbolic links cannot be created here")
    build_cache_file(str(trace), str(cache))
    assert victim.read_bytes() == b"precious" and cache.is_file()
    with open_cache(str(cache)) as db:
        assert db.step_count == 21


def test_a_missing_trace_creates_no_folder(tmp_path):
    """The trace is opened before the cache folder is made: a bad or remembered path creates nothing."""
    with pytest.raises(OSError):
        build_cache_file(str(tmp_path / "missing.trace"), str(tmp_path / "a" / "b" / "c.trcache"))
    assert list(tmp_path.iterdir()) == []


# -- the one file deletion -------------------------------------------------------------------------


def test_the_deletion_helper_ignores_a_missing_partial_file(tmp_path):
    files._remove_own_partial_file(str(tmp_path / ("missing" + PARTIAL_SUFFIX)))


def test_the_deletion_helper_refuses_anything_but_a_partial_file(tmp_path):
    for name in ("run.trcache", "run.trace", "partial", "x.partial.bak"):
        kept = tmp_path / name
        kept.write_bytes(b"keep me")
        with pytest.raises(ValueError, match="only an unfinished cache file"):
            files._remove_own_partial_file(str(kept))
        assert kept.read_bytes() == b"keep me"


def test_the_deletion_helper_is_only_given_the_file_mkstemp_just_created(tmp_path, monkeypatch):
    """build_cache_file removes exactly the path its own mkstemp call returned, and nothing else."""
    created, removed = [], []
    real_mkstemp, real_remove = files.tempfile.mkstemp, files._remove_own_partial_file

    def recording_mkstemp(*args, **kwargs):
        handle, path = real_mkstemp(*args, **kwargs)
        created.append(path)
        return handle, path

    def recording_remove(path):
        removed.append(path)
        real_remove(path)

    monkeypatch.setattr(files.tempfile, "mkstemp", recording_mkstemp)
    monkeypatch.setattr(files, "_remove_own_partial_file", recording_remove)
    bad = tmp_path / "bad.trace"
    bad.write_text("nothing useful\n")
    with pytest.raises(ParseError):
        build_cache_file(str(bad), str(tmp_path / "bad.trcache"))
    assert len(created) == 1 and removed == created and not os.path.exists(created[0])
    good = tmp_path / "good.trace"
    good.write_text(fixture_text("x86_frame.trace"))
    build_cache_file(str(good), str(tmp_path / "good.trcache"))
    assert len(created) == 2 and removed == created[:1]  # a successful build removes nothing


def test_build_cache_file_is_the_only_caller_of_the_deletion_helper():
    tree = ast.parse(inspect.getsource(files))
    callers = set()
    for function in [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]:
        for node in ast.walk(function):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_remove_own_partial_file":
                callers.add(function.name)
    assert callers == {"build_cache_file"}


def test_the_delete_on_close_opener_is_only_used_on_the_partial_file_mkstemp_created():
    """build_cache_file is its only user, as the opener of the very path its mkstemp call returned."""
    tree = ast.parse(inspect.getsource(files))
    users = {}
    for function in [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]:
        for node in ast.walk(function):
            if isinstance(node, ast.Name) and node.id == "_open_deleted_on_close":
                users.setdefault(function.name, []).append(node)
    assert set(users) == {"build_cache_file"} and len(users["build_cache_file"]) == 1
    (builder,) = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                  and node.name == "build_cache_file"]
    opens = [node for node in ast.walk(builder) if isinstance(node, ast.Call)
             and any(isinstance(keyword.value, ast.Name) and keyword.value.id == "_open_deleted_on_close"
                     for keyword in node.keywords)]
    assert len(opens) == 1
    (call,) = opens
    assert isinstance(call.func, ast.Name) and call.func.id == "open"
    assert isinstance(call.args[0], ast.Name) and call.args[0].id == "partial"
    assert [keyword.arg for keyword in call.keywords] == ["opener"]
    bindings = [node for node in ast.walk(builder) if isinstance(node, ast.Assign)
                and any(isinstance(element, ast.Name) and element.id == "partial"
                        for target in node.targets for element in ast.walk(target))]
    assert len(bindings) == 1  # partial is bound once, from tempfile.mkstemp
    value = bindings[0].value
    assert isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
    assert value.func.attr == "mkstemp" and getattr(value.func.value, "id", None) == "tempfile"


def test_the_delete_on_close_opener_refuses_anything_but_a_partial_file(tmp_path):
    kept = tmp_path / "run.trcache"
    kept.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="only an unfinished cache file"):
        files._open_deleted_on_close(str(kept), os.O_RDONLY)
    assert kept.read_bytes() == b"keep me"


# -- cache_matches and load_trace ------------------------------------------------------------------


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


def test_a_planted_cache_is_compared_with_the_trace_before_any_table_is_loaded(trace, tmp_path, monkeypatch):
    """A cache someone put beside the trace used to be fully inflated before it was found not to fit."""
    other = tmp_path / "other.trace"
    other.write_text(fixture_text("x64_wtf.trace"))
    cache = str(trace) + CACHE_SUFFIX
    build_cache_file(str(other), cache)  # a valid cache, of another trace
    with open(cache, "rb") as handle:
        planted = read_toc(handle.read())[0]["source"]["fingerprint"]
    opened = []
    original = files.TraceDB.__init__

    def recording(self, reader, *args, **kwargs):
        opened.append(reader.toc["source"]["fingerprint"])
        original(self, reader, *args, **kwargs)

    monkeypatch.setattr(files.TraceDB, "__init__", recording)
    db, reused = load_trace(str(trace), cache)
    assert not reused and db.step_count == 21
    assert planted not in opened and len(opened) == 1  # only the cache built for this trace was loaded
    db.close()
    opened.clear()
    db, reused = load_trace(str(trace), cache)
    assert reused and opened == [db.source_fingerprint]
    db.close()


def test_a_cache_too_large_for_memory_is_indexed_again(trace, monkeypatch):
    cache = str(trace) + CACHE_SUFFIX
    load_trace(str(trace), cache)[0].close()
    original = files.TraceDB._load
    failures = iter([MemoryError()])

    def exhausted(self, reader):
        failure = next(failures, None)
        if failure is not None:
            raise failure
        original(self, reader)

    monkeypatch.setattr(files.TraceDB, "_load", exhausted)
    db, reused = load_trace(str(trace), cache)  # the MemoryError is a CacheError: indexed again, not a failure
    assert not reused and db.step_count == 21
    db.close()


def test_an_unreadable_trace_beside_a_cache_is_reported_by_indexing(trace, monkeypatch):
    cache = str(trace) + CACHE_SUFFIX
    load_trace(str(trace), cache)[0].close()
    trace.write_bytes(b"\x1f\x8b" + b"\x00" * 64)  # a damaged gzip header: the cache is not reused
    with pytest.raises(ParseError, match="cannot be read"):
        load_trace(str(trace), cache)


def test_a_corrupt_cache_is_replaced(trace):
    cache = trace.parent / ("run.trace" + CACHE_SUFFIX)
    cache.write_bytes(b"garbage" * 10)
    db, reused = load_trace(str(trace), str(cache))
    assert not reused and db.step_count == 21
    db.close()


def test_a_crafted_deeply_nested_cache_is_rebuilt(trace):
    """A cache whose table of contents nests too deeply for json.loads must not make the trace unloadable."""
    cache = trace.parent / ("run.trace" + CACHE_SUFFIX)
    packed = zlib.compress(b"[" * 200000)
    header = b"TRREPLAY" + struct.pack("<II", 1, 0)
    cache.write_bytes(header + packed + struct.pack("<8sQII", b"TRRTOC01", len(header), len(packed), zlib.crc32(packed)))
    db, reused = load_trace(str(trace), str(cache))
    assert not reused and db.step_count == 21 and db.registers(11).value("eax") == 0x7D0
    db.close()
    db, reused = load_trace(str(trace), str(cache))  # the bad file was replaced
    assert reused
    db.close()


def test_a_same_size_edit_outside_the_sampled_regions_is_indexed_again(tmp_path):
    """The fingerprint samples 64 KiB at the start, middle and end; the modification time catches the rest."""
    path = tmp_path / "big.trace"
    lines = [f"eax={index:#010x},eip={0x401000 + 4 * (index % 16):#x}\n" for index in range(16000)]
    text = "".join(lines)
    size = len(text)
    assert size > 6 * SAMPLE_BYTES
    path.write_bytes(text.encode("ascii"))
    cache = str(path) + CACHE_SUFFIX
    load_trace(str(path), cache)[0].close()
    offset = 0
    target = 0
    for index, line in enumerate(lines):  # a line that lies wholly between the first two samples
        if offset > SAMPLE_BYTES + 1024:
            target = index
            break
        offset += len(line)
    assert SAMPLE_BYTES < offset and offset + len(lines[target]) < size // 2 - SAMPLE_BYTES // 2
    lines[target] = lines[target].replace(f"eax={target:#010x}", f"eax={target | 0x10000000:#010x}")
    edited = "".join(lines)
    assert len(edited) == size and edited != text
    status = os.stat(path)
    path.write_bytes(edited.encode("ascii"))
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 5_000_000_000))
    db, reused = load_trace(str(path), cache)
    assert not reused and db.register(target, "eax") == target | 0x10000000
    db.close()
    db, reused = load_trace(str(path), cache)
    assert reused
    db.close()


def test_a_cache_without_the_modification_time_is_rebuilt_once(trace):
    from helpers import rewrite_toc

    cache = trace.parent / ("run.trace" + CACHE_SUFFIX)
    load_trace(str(trace), str(cache))[0].close()
    raw = cache.read_bytes()
    assert type(read_toc(raw)[0]["source"]["mtime_ns"]) is int
    cache.write_bytes(rewrite_toc(raw, lambda toc: toc["source"].pop("mtime_ns")))  # as 1.0.0 wrote it
    with open_cache(str(cache)) as old:
        assert old.source_mtime is None and not cache_matches(old, str(trace))
    db, reused = load_trace(str(trace), str(cache))
    assert not reused
    db.close()
    db, reused = load_trace(str(trace), str(cache))
    assert reused
    db.close()


def test_without_a_cache_file(trace, tmp_path):
    db, reused = load_trace(str(trace))
    assert not reused and db.step_count == 21
    db.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.trace"]


def test_failures_propagate(tmp_path, trace, monkeypatch):
    bad = tmp_path / "bad.trace"
    bad.write_text("nothing here\n")
    with pytest.raises(ParseError):
        load_trace(str(bad))
    with pytest.raises(ParseError):
        load_trace(str(bad), str(bad) + CACHE_SUFFIX)
    with pytest.raises(OSError):
        load_trace(str(tmp_path / "missing.trace"))
    monkeypatch.setattr(indexer, "PROGRESS_LINES", 1)
    with pytest.raises(Cancelled):
        load_trace(str(trace), None, None, None, lambda: True)


def test_gzip_traces_load(tmp_path):
    path = tmp_path / "run.trace.gz"
    path.write_bytes(gzip.compress(fixture_text("arm_thumb.trace").encode()))
    db, _ = load_trace(str(path), str(path) + CACHE_SUFFIX)
    assert db.arch.name == "arm" and db.step_count == 9
    db.close()


def test_cache_matches(trace, tmp_path):
    cache = str(trace) + CACHE_SUFFIX
    load_trace(str(trace), cache)[0].close()
    with open_cache(cache) as db:
        assert cache_matches(db, str(trace))
        assert not cache_matches(db, str(trace), IndexOptions(architecture="arm"))
        assert not cache_matches(db, str(tmp_path / "missing"))
        assert not cache_matches(db, os.devnull)  # not a regular file


# -- a cache held open by a loaded trace ----------------------------------------------------------


def _partial_files(folder) -> list:
    return [name for name in os.listdir(folder) if name.endswith(PARTIAL_SUFFIX)]


@pytest.mark.skipif(not hasattr(os, "O_TEMPORARY"), reason="only Windows refuses to replace an open file")
def test_reloading_a_changed_trace_while_its_old_cache_is_open_indexes_once(trace, tmp_path, monkeypatch):
    """Windows: the attached trace holds the old cache open, so the new one cannot be renamed over it."""
    cache = str(tmp_path / ("run.trace" + CACHE_SUFFIX))
    first, reused = load_trace(str(trace), cache)
    assert not reused
    with open(trace, "a") as handle:
        handle.write("eip=0x401000\n")
    passes = []
    real_index = files.index_trace
    monkeypatch.setattr(files, "index_trace", lambda *args: passes.append(None) or real_index(*args))
    second, reused = load_trace(str(trace), cache)  # used to raise PermissionError after a full pass
    assert not reused and second.step_count == first.step_count + 1 and len(passes) == 1
    assert len(_partial_files(tmp_path)) == 1  # the new index, read from its unrenamed file
    second.close()
    assert _partial_files(tmp_path) == []  # deleted by the system once closed
    first.close()
    third, reused = load_trace(str(trace), cache)  # nothing holds the old cache now: it is replaced
    assert not reused and third.step_count == first.step_count + 1 and len(passes) == 2
    third.close()
    assert _partial_files(tmp_path) == []


def test_a_refused_rename_without_the_locked_list_still_fails_cleanly(trace, tmp_path, monkeypatch):
    def refuse(source, target):
        raise PermissionError(13, "Access is denied", target)

    monkeypatch.setattr(files.os, "replace", refuse)
    cache = tmp_path / "run.trcache"
    with pytest.raises(PermissionError):
        build_cache_file(str(trace), str(cache))
    assert _partial_files(tmp_path) == [] and not cache.exists()
    if not hasattr(os, "O_TEMPORARY"):  # elsewhere there is no delete-on-close file to fall back to
        with pytest.raises(PermissionError):
            build_cache_file(str(trace), str(cache), locked=[])
        assert _partial_files(tmp_path) == []
