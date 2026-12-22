"""The streaming indexer: steps, attribution, statistics, architectures, segments, progress.

Writing a cache file on disk is ``trace_replay.files`` (``tests/test_files.py``).
"""

from __future__ import annotations

import io

import pytest

from helpers import cache_bytes, fixture_text, open_text, read_toc
from trace_replay.core import indexer
from trace_replay.core.errors import Cancelled, ParseError
from trace_replay.core.indexer import IndexOptions, TraceStats, index_trace
from trace_replay.core.parser import READ, WRITE, ParseLimits
from trace_replay.core.source import TraceSource
from trace_replay.core.tracedb import TraceDB


def toc_of(text: str, **options) -> dict:
    return read_toc(cache_bytes(text, **options))[0]


def test_damaged_fixture_statistics():
    db = open_text(fixture_text("x86_damaged.trace"))
    stats = db.stats
    assert stats.lines == 13
    assert stats.steps == db.step_count == 8
    assert stats.blank_lines == 2
    assert stats.malformed_lines == 3
    assert stats.bad_fields == 8
    assert stats.overlong_lines == 0
    assert stats.accesses == 3 and stats.access_bytes == 5
    assert stats.problems == 11
    assert any("no readable field" in warning for warning in stats.warnings)
    assert any("2 unreadable fields" in warning for warning in stats.warnings)
    assert db.arch.name == "x86"
    assert db.register_names[-1] == "eflags"  # an extra register after the table
    assert db.registers(0).value("eflags") == 0x246
    assert db.registers(6).value("eflags") == 0x202
    assert db.registers(3).value("eax") == 0x11  # the spaced-out line was read


def test_accesses_belong_to_the_previous_step():
    db = open_text("eax=0x1,eip=0x10\neip=0x12,mw=0x100:01\neip=0x14,mr=0x100:01,mw=0x200:02\neip=0x16\n")
    assert [(a.kind, a.address) for a in db.accesses(0)] == [(WRITE, 0x100)]
    assert [(a.kind, a.address) for a in db.accesses(1)] == [(READ, 0x100), (WRITE, 0x200)]
    assert db.accesses(2) == () and db.accesses(3) == ()


def test_first_line_accesses_are_reads_of_step_zero():
    db = open_text("eax=0x1,eip=0x10,mw=0x100:aa\neip=0x12\n")
    (access,) = db.accesses(0)
    assert access.kind == READ and access.address == 0x100 and access.data == b"\xaa"


def test_restated_values_are_not_changes():
    db = open_text("eax=0x1,ebx=0x2,eip=0x10\neax=0x1,ebx=0x3,eip=0x10\neip=0x11\n")
    assert db.registers(1).changed_names() == ("ebx",)
    assert db.registers(2).changed_names() == ("eip",)
    assert set(db.registers(0).changed_names()) == {"eax", "ebx", "eip"}


def test_a_register_given_twice_on_a_line_keeps_the_last_value():
    db = open_text("eax=0x1,eip=0x10\neax=0x5,eax=0x6,eip=0x11\neax=0x6,eax=0x6,eip=0x12\n")
    assert db.registers(1).value("eax") == 6 and db.registers(1).changed_names() == ("eax", "eip")
    assert db.registers(2).value("eax") == 6 and db.registers(2).changed_names() == ("eip",)


def test_other_spellings_take_the_slow_path_and_are_remembered():
    text = "EAX=0x1,EIP=0x10\nEAX=0x2,EIP=0x11\n eax =0x3,Eip=0x12\n"
    db = open_text(text)
    assert [db.registers(step).value("eax") for step in range(3)] == [1, 2, 3]
    assert db.register_names.count("eax") == 1


def test_unknown_registers_become_extras_until_the_limit():
    names = ",".join(f"q{index}=0x{index:x}" for index in range(70))
    db = open_text(f"rax=0x1,rip=0x10,{names}\nrip=0x11\n", limits=ParseLimits(max_registers=20))
    assert len(db.register_names) == 20
    assert db.stats.dropped_registers == 70 - 3
    assert any("dropped" in warning for warning in db.stats.warnings)


def test_dropped_register_warnings_name_the_line_that_gave_the_register():
    """Lines held while the architecture was undecided were replayed with the number of the line that decided it."""
    lines = [",".join(f"q{index}=0x1" for index in range(70)) + ",pc=0x1000"]  # line 1: 71 names
    lines += ["pc=0x1004"] * 20
    lines.append("pc=0x1008,z1=0x1,z2=0x2")  # line 22, still undecided
    lines += ["pc=0x100c"] * 60  # the architecture is decided at line 64
    lines.append("pc=0x1010,z3=0x3")  # line 83, read after the decision
    db = open_text("\n".join(lines) + "\n")
    assert db.arch.name == "generic" and len(db.register_names) == 64
    warnings = [warning for warning in db.stats.warnings if "dropped" in warning]
    assert warnings[:7] == [f"line 1: register 'q{index}' dropped (more than 64 registers)" for index in range(63, 70)]
    assert "line 22: register 'z1' dropped (more than 64 registers)" in warnings
    assert "line 22: register 'z2' dropped (more than 64 registers)" in warnings
    assert "line 83: register 'z3' dropped (more than 64 registers)" in warnings
    assert not any(warning.startswith("line 64:") for warning in warnings)


def test_the_first_line_memory_count_is_recorded():
    assert toc_of("rax=0x0,rip=0x1000,mr=0x10:01,mr=0x20:02\nrip=0x1004,mw=0x10:05\n")["snapshot_accesses"] == 2
    assert toc_of("rax=0x0,rip=0x1000\nrip=0x1004,mw=0x10:05\n")["snapshot_accesses"] == 0


def test_forced_architecture():
    db = open_text("pc=0x10,r0=0x1\npc=0x14\n", architecture="aarch64")
    assert db.arch.name == "aarch64"
    assert db.register_names[:3] == ("x0", "x1", "x2")
    assert db.register(0, "r0") == 1  # an extra register: r0 is not an AArch64 name
    toc = toc_of("pc=0x10\n", architecture="arm")
    assert toc["options"]["architecture"] == "arm" and toc["architecture"]["name"] == "arm"


def test_detection_waits_for_a_decisive_line():
    text = "pc=0x10,sp=0x100\n" * 3 + "x0=0x1,pc=0x14\n"
    db = open_text(text)
    assert db.arch.name == "aarch64" and db.step_count == 4


def test_unknown_architecture_falls_back_to_generic():
    text = "zero=0x0,v0=0x5,sp=0x100,pc=0x80001000\n" + "pc=0x80001004\n" * 3
    db = open_text(text, detect_lines=2)
    assert db.arch.name == "generic"
    assert db.register_names == ("zero", "v0", "sp", "pc")
    assert db.pc(3) == 0x80001004


def test_short_undecided_trace_is_decided_at_the_end():
    db = open_text("pc=0x10,sp=0x1\npc=0x12\n")
    assert db.arch.name == "generic" and db.step_count == 2


def test_no_program_counter_name():
    with pytest.raises(ParseError, match="no program counter register"):
        open_text("a=0x1,b=0x2\n" * 70)


def test_program_counter_never_given():
    with pytest.raises(ParseError, match="never gives the program counter"):
        open_text("eax=0x1\neax=0x2\n", architecture="x86")


def test_nothing_usable():
    with pytest.raises(ParseError, match="no instruction"):
        open_text("")
    with pytest.raises(ParseError, match="no instruction"):
        open_text("garbage\n\n,,,\n")


def test_program_counter_known_late():
    db = open_text("eax=0x1\neax=0x2\neax=0x3,eip=0x10\neip=0x11\n", architecture="x86")
    assert db.pc_known_from == 2
    assert db.pc(0) is None and db.pc(2) == 0x10
    assert db.registers(1).pc is None


def test_segments_by_step_count_and_by_bytes():
    text = "".join(f"eax={index:#x},eip={0x10 + index:#x},mw=0x100:{'00' * 64}\n" for index in range(50))
    by_steps = open_text(text, segment_steps=8)
    assert by_steps.segment_count == 7
    assert [by_steps.segment_span(n)[1] for n in range(7)] == [8] * 6 + [2]
    by_bytes = open_text(text, segment_bytes=200)
    assert by_bytes.segment_count > 7
    assert sum(by_bytes.segment_span(n)[1] for n in range(by_bytes.segment_count)) == 50
    for db in (by_steps, by_bytes):
        assert [db.registers(step).value("eax") for step in range(50)] == list(range(50))
        assert all(db.accesses(step)[0].address == 0x100 for step in range(49))


def test_overlong_lines_are_counted(tmp_path):
    text = "eax=0x1,eip=0x10\n" + "eax=" + "1" * 300 + "\neip=0x11\n"
    db = open_text(text, limits=ParseLimits(max_line_bytes=100))
    assert db.stats.overlong_lines == 1 and db.step_count == 2
    assert any("longer than" in warning for warning in db.stats.warnings)


def test_warnings_are_capped():
    text = "eax=0x1,eip=0x10\n" + "junk\n" * 30
    db = open_text(text, limits=ParseLimits(max_warnings=5))
    assert len(db.stats.warnings) == 5 and db.stats.malformed_lines == 30


def test_the_cache_keeps_at_most_a_thousand_warnings():
    """A script may raise max_warnings; the table of contents still stays small (the counts stay exact)."""
    text = "eax=0x1,eip=0x10\n" + "junk\n" * 3000
    raw = cache_bytes(text, limits=ParseLimits(max_warnings=5000))
    assert len(read_toc(raw)[0]["stats"]["warnings"]) == indexer.MAX_STORED_WARNINGS == 1000
    db = TraceDB.from_file(io.BytesIO(raw))
    assert len(db.stats.warnings) == 1000 and db.stats.malformed_lines == 3000 and db.stats.lines == 3001


def test_progress_and_cancellation(monkeypatch):
    monkeypatch.setattr(indexer, "PROGRESS_LINES", 10)
    text = "".join(f"eip={0x10 + index:#x}\n" for index in range(35))
    calls = []
    source = TraceSource(io.BytesIO(text.encode()), "t")
    index_trace(source, io.BytesIO(), IndexOptions(architecture="x86"), lambda *args: calls.append(args))
    assert [steps for _, _, steps in calls] == [10, 20, 30, 35]
    assert calls[-1][0] == calls[-1][1] == len(text)
    flags = iter([False, True])
    with pytest.raises(Cancelled):
        index_trace(TraceSource(io.BytesIO(text.encode()), "t"), io.BytesIO(), IndexOptions(architecture="x86"),
                    None, lambda: next(flags))


def test_table_of_contents():
    toc = toc_of(fixture_text("x64_wtf.trace"), segment_steps=4)
    assert toc["architecture"]["name"] == "x86_64"
    assert toc["steps"] == 13 and toc["segments"] == 4 and toc["segment_steps"] == 4
    assert toc["pc_known_from"] == 0
    assert toc["source"]["name"] == "test.trace" and toc["source"]["fingerprint"]
    assert toc["index"]["exec_pages"] == 2  # the code page 0x140001000 and the library page
    assert set(toc["arrays"]) >= {"seg_first", "checkpoints", "exec_pages", "mem_writes"}


def test_index_options_validation():
    for options in (
        dict(architecture="mips"),
        dict(segment_steps=0),
        dict(segment_steps=(1 << 20) + 1),
        dict(segment_bytes=0),
        dict(detect_lines=0),
        dict(level=10),
    ):
        with pytest.raises(ValueError):
            IndexOptions(**options)


def test_stats_json_round_trip():
    stats = TraceStats(lines=3, steps=2, warnings=("a",))
    assert TraceStats.from_json(stats.to_json()) == stats
    assert TraceStats.from_json(None) is None
    assert TraceStats.from_json({"lines": 1}) is None
    bad = stats.to_json()
    bad["steps"] = -1
    assert TraceStats.from_json(bad) is None
    bad = stats.to_json()
    bad["warnings"] = "x"
    assert TraceStats.from_json(bad) is None
    bad = stats.to_json()
    bad["warnings"] = [1]
    assert TraceStats.from_json(bad) is None
    bad = stats.to_json()
    bad["lines"] = True
    assert TraceStats.from_json(bad) is None


def test_cancel_during_the_index_transposition_is_honoured():
    """The read loop polls only every PROGRESS_LINES lines: a Cancel pressed after it must still stop the build."""
    text = fixture_text("x86_frame.trace")
    pressed = []

    def cancelled():
        pressed.append(None)
        return True  # pressed while the page indexes are built

    with pytest.raises(Cancelled):
        index_trace(TraceSource(io.BytesIO(text.encode("latin-1")), "t.trace"), io.BytesIO(), None, None, cancelled)
    assert pressed


def test_lines_cut_at_the_field_limit_are_counted(monkeypatch):
    """The fields past the limit of a line counted as one bad field, and the report showed that count as exact."""
    from trace_replay.core import indexer as module
    from trace_replay.core.session import TraceSession

    monkeypatch.setattr(module, "MAX_LINE_FIELDS", 4)
    text = "eax=0x1,esp=0x1000,eip=0x401000\n" + "eip=0x401001," + ",".join(["eax=0x2"] * 10) + "\n"
    db = open_text(text, architecture="x86")
    assert db.stats.truncated_lines == 1 and db.stats.bad_fields == 1
    assert TraceStats.from_json(db.stats.to_json()) == db.stats
    report = TraceSession(db).summary_markdown()
    assert "| Unreadable fields (skipped) | at least 1 |" in report
    assert "| Lines cut at the field limit (the rest skipped) | 1 |" in report
    earlier = db.stats.to_json()
    del earlier["truncated_lines"]  # a cache written by an earlier release
    assert TraceStats.from_json(earlier).truncated_lines == 0
    for bad in (-1, True, "1"):
        broken = db.stats.to_json()
        broken["truncated_lines"] = bad
        assert TraceStats.from_json(broken) is None
    plain = TraceSession(open_text("eip=0x401000,eax=zz\n", architecture="x86")).summary_markdown()
    assert "| Unreadable fields (skipped) | 1 |" in plain and "Lines cut" not in plain


def test_undecided_lines_cut_at_the_field_limit_are_counted(monkeypatch):
    from trace_replay.core import indexer as module
    from trace_replay.core import parser

    monkeypatch.setattr(module, "MAX_LINE_FIELDS", 4)
    monkeypatch.setattr(parser, "MAX_LINE_FIELDS", 4)
    db = open_text("rax=0x1,rsp=0x1000,rip=0x401000," + ",".join(["rbx=0x2"] * 10) + "\nrip=0x401001\n")
    assert db.stats.truncated_lines == 1


def test_a_bare_carriage_return_in_a_byte_mode_line_is_reported():
    """A trace with classic CR line breaks was read as one line, with no hint why."""
    db = open_text("eax=0x1,esp=0x1000,eip=0x401000\neip=0x401001\reip=0x401002\n", architecture="x86")
    assert any("line 2: holds a carriage return" in warning for warning in db.stats.warnings)
    crlf = open_text("eax=0x1,esp=0x1000,eip=0x401000\r\neip=0x401001\r\n", architecture="x86")
    assert not any("carriage return" in warning for warning in crlf.stats.warnings)
