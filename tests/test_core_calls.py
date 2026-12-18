"""Stepping over calls and back over returns."""

from __future__ import annotations

import pytest

import tracegen
from helpers import open_fixture, open_text
from trace_replay.core import calls
from trace_replay.core.arch import LINK_CALLS
from trace_replay.core.calls import MAX_CANDIDATES, call_return, return_from, step_over_backward, step_over_forward
from trace_replay.core.errors import Cancelled
from trace_replay.core.parser import WRITE


def old_return_from(db, step):
    """The search :func:`return_from` used before 1.0.1, kept as the reference for its results."""
    if not 1 <= step < db.step_count:
        return None
    pc, previous_pc = db.pc(step), db.pc(step - 1)
    sp = db.registers(step).values[db.sp_index] if db.sp_index >= 0 else None
    if pc is None or previous_pc is None or sp is None or 0 < pc - previous_pc <= 15:
        return None
    if db.arch.call_convention == LINK_CALLS:
        before = step
        for _ in range(MAX_CANDIDATES):
            sites = [db.prev_execution(pc - distance, before) for distance in (4, 2) if pc >= distance]
            found = max((site for site in sites if site is not None), default=None)
            if found is None:
                return None
            if call_return(db, found) == (pc, sp):
                return found
            before = found
        return None
    size = db.arch.pointer_size
    slot = (sp - size) & ((1 << (8 * size)) - 1)
    before = step - 1
    for _ in range(MAX_CANDIDATES):
        candidate = db.prev_access(slot, before, WRITE, size)
        if candidate is None:
            return None
        if call_return(db, candidate) == (pc, sp):
            return candidate
        before = candidate
    return None


def test_x86_call_and_return():
    db = open_fixture("x86_frame.trace", segment_steps=4)
    assert call_return(db, 6) == (0x401018, 0x19FF64)
    assert step_over_forward(db, 6) == 13
    assert return_from(db, 13) == 6
    assert step_over_backward(db, 13) == 6
    for step in (0, 5, 7, 12):  # push ebp, push eax, callee prologue, ret
        assert call_return(db, step) is None
    assert step_over_forward(db, 0) == 1
    assert step_over_backward(db, 1) == 0
    # the return into the library has no matching call in the trace
    assert return_from(db, 18) is None and step_over_backward(db, 18) == 17
    assert step_over_forward(db, 20) == 20 and step_over_forward(db, 25) == 20
    assert step_over_backward(db, 0) == 0
    assert call_return(db, 20) is None and return_from(db, 0) is None


def test_x64_call_and_return():
    db = open_fixture("x64_wtf.trace", segment_steps=2)
    assert call_return(db, 7) == (0x140001017, 0x14FF00)
    assert step_over_forward(db, 7) == 10
    assert return_from(db, 10) == 7
    assert step_over_forward(db, 4) == 5  # a rep iteration is not a call


def test_thumb_call_and_return():
    db = open_fixture("arm_thumb.trace")
    assert call_return(db, 2) == (0x10408, 0xBEFFF0F8)
    assert step_over_forward(db, 2) == 5
    assert return_from(db, 5) == 2 and step_over_backward(db, 5) == 2
    assert return_from(db, 8) is None


def test_aarch64_call_and_return():
    db = open_fixture("aarch64_frida.trace")
    assert call_return(db, 3) == (0x400510, 0x7FFFFFF0E0)
    assert step_over_forward(db, 3) == 6
    assert return_from(db, 6) == 3
    assert call_return(db, 7) is None  # ldp changes lr but is not a call
    assert return_from(db, 9) is None


def test_call_that_never_returns():
    db = open_text("eax=0x0,esp=0x1000,eip=0x401000\nesp=0xffc,eip=0x402000,mw=0xffc:05104000\neip=0x402001\n")
    assert call_return(db, 0) == (0x401005, 0x1000)
    assert step_over_forward(db, 0) == 1


def test_no_stack_pointer_means_no_calls():
    db = open_text("pc=0x10,a0=0x1\npc=0x20\npc=0x14\n", detect_lines=1)
    assert db.sp_index == -1
    assert call_return(db, 0) is None and step_over_forward(db, 0) == 1
    assert return_from(db, 2) is None and step_over_backward(db, 2) == 1


def test_unknown_values_are_not_calls():
    db = open_text("eax=0x0,eip=0x401000\nesp=0xffc,eip=0x402000,mw=0xffc:05104000\n", architecture="x86")
    assert call_return(db, 0) is None  # esp unknown at step 0
    db = open_text("esp=0x1000\nesp=0xffc,eip=0x402000\neip=0x402001\n", architecture="x86")
    assert call_return(db, 0) is None  # pc unknown at step 0
    assert return_from(db, 1) is None


def test_link_register_restated_with_the_same_value_is_a_repeated_call():
    # A call repeated from one site writes the return address lr already holds.
    db = open_text("x0=0x0,sp=0x100,lr=0x404,pc=0x400\nlr=0x404,pc=0x500\npc=0x404\n")
    assert call_return(db, 0) == (0x404, 0x100)


def test_unchanged_link_register_at_a_fall_through_is_not_a_call():
    # Thumb: a branch not taken at 0x400 falls through to the call site at 0x402 while lr
    # still holds 0x404 from an earlier call there; the 4-byte instruction at 0x3fc too.
    db = open_text("r0=0x0,sp=0x100,lr=0x405,pc=0x3fc\npc=0x400\npc=0x402\n")
    assert db.arch.link_register == "lr"
    assert call_return(db, 0) is None and call_return(db, 1) is None


THUMB_RETURN_BEFORE_SHORT_CALL = (
    # Thumb: ``0x3fe: it eq; popeq {pc}``-style return (or a taken branch), then a 2-byte
    # ``0x400: blx r3`` whose return address 0x402 stays in lr after the first call.
    "r0=0x0,r3=0x600,sp=0x100,lr=0x0,pc=0x3fe\n"  # 0: falls through
    "pc=0x400\n"  # 1: blx r3 (lr written)
    "lr=0x403,pc=0x600\n"  # 2: callee
    "pc=0x402\n"  # 3: back at the return address
    "pc=0x3fe\n"  # 4: taken: returns to 0x800 with lr still 0x403
    "sp=0x108,pc=0x800\n"  # 5
    "sp=0x100,pc=0x3fe\n"  # 6: falls through
    "pc=0x400\n"  # 7: blx r3 again (lr rewritten with the same value)
    "pc=0x600\n"  # 8
    "pc=0x402\n"  # 9
    "pc=0x404\n"  # 10
)


def test_unchanged_link_register_after_a_short_thumb_call_is_not_a_call_before_it():
    db = open_text(THUMB_RETURN_BEFORE_SHORT_CALL)
    assert db.arch.link_register == "lr" and db.arch.name != "aarch64"
    assert call_return(db, 1) == (0x402, 0x100)
    assert call_return(db, 4) is None  # 0x402 - 4, but the 2-byte call at 0x400 wrote lr
    assert step_over_forward(db, 4) == 5 and step_over_forward(db, 4, lambda: False) == 5
    assert call_return(db, 7) == (0x402, 0x100)  # a repeated call from the same site still is one
    assert step_over_forward(db, 7) == 9
    assert return_from(db, 9) == 7 and step_over_backward(db, 9) == 7
    assert return_from(db, 3) == 1
    assert return_from(db, 5) is None


def test_repeated_four_byte_thumb_call_with_an_unchanged_link_register():
    # Thumb ``0x400: bl 0x600`` (4 bytes) twice: 0x402 is inside it and never runs.
    db = open_text("r0=0x0,sp=0x100,lr=0x0,pc=0x3fe\npc=0x400\nlr=0x405,pc=0x600\npc=0x404\n"
                   "pc=0x3fe\npc=0x400\npc=0x600\npc=0x404\npc=0x406\n")
    assert db.arch.name != "aarch64"
    assert call_return(db, 1) == (0x404, 0x100) and call_return(db, 5) == (0x404, 0x100)
    assert step_over_forward(db, 5) == 7 and return_from(db, 7) == 5


def _aarch64_call_loop(iterations: int) -> str:
    """``L: nop; bl leaf; subs; b.ne L`` with ``leaf: add; ret``: lr is logged only on the first call."""
    lines = ["x0=0x%x,x1=0x0,lr=0x0,sp=0x7ffff000,pc=0x400100,nzcv=0x0" % iterations]
    for index in range(iterations):
        left = iterations - index - 1
        lines += ["pc=0x400104", "lr=0x400108,pc=0x400200" if index == 0 else "pc=0x400200",
                  "x1=0x%x,pc=0x400204" % (index + 1), "pc=0x400108", "x0=0x%x,pc=0x40010c" % left]
        lines.append("pc=0x400100" if left else "pc=0x400110")
    return "\n".join(lines) + "\n"


def test_repeated_link_calls_from_one_site_are_stepped_over():
    db = open_text(_aarch64_call_loop(3))
    assert db.arch.name == "aarch64"
    for call in (1, 7, 13):  # the bl of each iteration
        assert db.pc(call) == 0x400104
        assert call_return(db, call) == (0x400108, 0x7ffff000)
        assert step_over_forward(db, call) == call + 3  # past the callee, at the return address
        assert return_from(db, call + 3) == call  # this iteration's call, not the first one
        assert step_over_backward(db, call + 3) == call


def test_generic_link_architecture_without_lr_in_table():
    db = open_text("pc=0x10,sp=0x1\npc=0x20\n", detect_lines=1)
    assert db.arch.link_register is None and call_return(db, 0) is None


def test_return_search_gives_up(monkeypatch):
    db = open_fixture("x86_frame.trace")
    monkeypatch.setattr(calls, "MAX_CANDIDATES", 0)
    assert step_over_forward(db, 6) == 7
    assert return_from(db, 13) is None


def test_link_return_search_gives_up(monkeypatch):
    db = open_fixture("aarch64_frida.trace")
    monkeypatch.setattr(calls, "MAX_CANDIDATES", 0)
    assert return_from(db, 6) is None


def test_link_call_site_mismatch_keeps_searching():
    # 0x40050c runs twice: once as a plain instruction with another stack pointer, once as the call
    text = "\n".join([
        "x0=0x0,sp=0x200,lr=0x0,pc=0x40050c",
        "sp=0x100,pc=0x400510",
        "pc=0x40050c",
        "lr=0x400510,pc=0x400600",
        "pc=0x400510",
    ]) + "\n"
    db = open_text(text)
    assert call_return(db, 2) == (0x400510, 0x100)
    assert return_from(db, 4) == 2


@pytest.mark.parametrize("name, segment_steps", [("x86_frame.trace", 4), ("x64_wtf.trace", 2),
                                                 ("arm_thumb.trace", 3), ("aarch64_frida.trace", 2)])
def test_the_return_search_gives_the_old_results_at_every_step(name, segment_steps):
    db = open_fixture(name, segment_steps=segment_steps)
    for step in range(db.step_count + 1):
        assert return_from(db, step) == old_return_from(db, step), step


@pytest.mark.parametrize("arch", ["arm", "aarch64"])
def test_the_link_return_search_gives_the_old_results_on_generated_traces(arch):
    generated = tracegen.generate(arch, 1500, 13, call_share=0.08)
    db = open_text(generated.text, segment_steps=32)
    for step in range(db.step_count):
        assert return_from(db, step) == old_return_from(db, step), step


def aarch64_loop_trace(iterations: int = 300) -> str:
    """A loop whose head 0x400100 is a branch target: 0x4000fc runs before it every time but is not a call.

    The last line returns to 0x400100 from a function, with a stack pointer no execution of
    0x4000fc had, so Step Over Backward finds no call.
    """
    lines = ["x0=0x0,sp=0x7ffff000,lr=0x0,pc=0x4000fc"]
    for index in range(iterations):
        lines += [f"x0={index:#x},pc=0x400100", "pc=0x400104", "pc=0x400108", "pc=0x4000fc"]
    lines += ["sp=0x7fffe000,pc=0x400500", "pc=0x400100"]
    return "\n".join(lines) + "\n"


def test_aarch64_step_over_backward_never_searches_for_two_byte_calls(monkeypatch):
    db = open_text(aarch64_loop_trace(), segment_steps=16)
    assert db.arch.name == "aarch64"
    last = db.step_count - 1
    assert db.pc(last) == 0x400100 and db.pc(last - 1) == 0x400500
    queries = []
    original = db.prev_execution

    def counting(address, step, cancelled=None):
        found = original(address, step, cancelled)
        queries.append((address, step, found))
        return found

    monkeypatch.setattr(db, "prev_execution", counting)
    assert step_over_backward(db, last) == last - 1
    assert queries and all(address == 0x400100 - 4 for address, _, _ in queries)  # never pc - 2
    misses = [query for query in queries if query[2] is None]
    assert len(misses) <= 1  # each address is followed back past its first execution once
    assert len(queries) == 301 + 1  # every execution of the site once, then one search that finds nothing


def test_link_return_search_misses_each_address_once(monkeypatch):
    """ARM (A32/Thumb) still looks 2 and 4 bytes back, but an address that runs no earlier is dropped."""
    lines = ["r0=0x0,sp=0x1000,lr=0x0,pc=0x10ffc"]
    for index in range(50):  # Thumb code: 0x10ffc and 0x10ffe both run before 0x11000, neither is a call
        lines += ["pc=0x10ffe", "pc=0x11000", f"r0={index:#x},pc=0x10ffc"]
    lines += ["pc=0x12000", "pc=0x11000"]  # a jump back to 0x11000 that no call explains
    db = open_text("\n".join(lines) + "\n", segment_steps=8)
    assert db.arch.name == "arm"
    queries = []
    original = db.prev_execution

    def counting(address, step, cancelled=None):
        found = original(address, step, cancelled)
        queries.append((address, found))
        return found

    monkeypatch.setattr(db, "prev_execution", counting)
    step = db.step_count - 1
    assert return_from(db, step) is None
    for address in (0x11000 - 4, 0x11000 - 2):
        assert sum(1 for queried, found in queries if queried == address and found is None) <= 1
        assert sum(1 for queried, found in queries if queried == address and found is not None) == 51 - (address & 2) // 2
    monkeypatch.undo()
    assert old_return_from(db, step) is None


def test_call_searches_can_be_cancelled():
    db = open_text(aarch64_loop_trace(), segment_steps=4)
    with pytest.raises(Cancelled):
        step_over_backward(db, db.step_count - 1, lambda: True)
    x86 = open_fixture("x86_frame.trace", segment_steps=4)
    with pytest.raises(Cancelled):
        step_over_forward(x86, 6, lambda: True)
    with pytest.raises(Cancelled):
        return_from(x86, 13, lambda: True)
    assert step_over_forward(x86, 6, lambda: False) == 13 and step_over_backward(x86, 13, lambda: False) == 6


def _stdcall_trace(popped: int, logged_read: bool = True) -> str:
    """``push 1`` at 0x401000, ``call 0x402000`` at 0x401002, the callee ``ret popped`` (``ret`` for 0)."""
    read = ",mr=0x19fef8:07104000" if logged_read else ""
    return ("eax=0x0,esp=0x19ff00,eip=0x401000\n"  # 0: push 1
            "esp=0x19fefc,eip=0x401002,mw=0x19fefc:01000000\n"  # 1: call 0x402000 (returns to 0x401007)
            "esp=0x19fef8,eip=0x402000,mw=0x19fef8:07104000\n"  # 2: ret / ret 4
            f"esp={0x19fefc + popped:#x},eip=0x401007{read}\n"  # 3: back after the call
            "eip=0x401008\n")


@pytest.mark.parametrize("popped", [0, 4, 0xFFFC])
def test_x86_callee_cleanup_returns_are_stepped_over(popped):
    """``ret N`` (stdcall, thiscall, fastcall: every 32-bit Windows API) leaves esp N bytes above its value at the call."""
    db = open_text(_stdcall_trace(popped), architecture="x86")
    assert call_return(db, 1) == (0x401007, 0x19FEFC)
    assert step_over_forward(db, 1) == 3  # not into the callee
    assert return_from(db, 3) == 1 and step_over_backward(db, 3) == 1
    assert step_over_forward(db, 1, lambda: False) == 3 and step_over_backward(db, 3, lambda: False) == 1


def test_a_return_with_a_lower_or_far_higher_stack_pointer_is_another_frame():
    # a deeper (recursive) execution of the return address has a lower esp; past 64 KiB higher is no ret N
    for esp in (0x19FEF8, 0x19FEFC + 0x10000, 0x19FEFC + 0x10004):
        text = _stdcall_trace(0).replace("esp=0x19fefc,eip=0x401007", f"esp={esp:#x},eip=0x401007")
        db = open_text(text, architecture="x86")
        assert step_over_forward(db, 1) == 2, hex(esp)
        assert step_over_backward(db, 3) == 2, hex(esp)


def test_a_callee_cleanup_return_without_a_logged_read_steps_back_one_instruction():
    """Without the return's read the slot is taken as a plain ``ret``'s: no call is claimed by guesswork."""
    db = open_text(_stdcall_trace(4, logged_read=False), architecture="x86")
    assert step_over_forward(db, 1) == 3  # the forward search needs no read
    assert return_from(db, 3) is None and step_over_backward(db, 3) == 2
    plain = open_text(_stdcall_trace(0, logged_read=False), architecture="x86")
    assert return_from(plain, 3) == 1


def test_x64_callee_cleanup_returns_are_stepped_over():
    text = ("rax=0x0,rsp=0x14ff00,rip=0x140001000\n"
            "rsp=0x14fef8,rip=0x140002000,mw=0x14fef8:0510004001000000\n"  # 0: call (5 bytes)
            "rsp=0x14ff10,rip=0x140001005,mr=0x14fef8:0510004001000000\n"  # 1: ret 0x10
            "rip=0x140001006\n")
    db = open_text(text, architecture="x86_64")
    assert call_return(db, 0) == (0x140001005, 0x14FF00)
    assert step_over_forward(db, 0) == 2 and return_from(db, 2) == 0


@pytest.mark.parametrize("arch", ["x86", "x86_64"])
def test_generated_callee_cleanup_calls(arch):
    generated = tracegen.generate(arch, 3000, 21, call_share=0.08, callee_pops=0.5)
    db = open_text(generated.text, segment_steps=50)
    popped = [(call, ret) for call, ret in generated.calls
              if db.registers(ret + 1).values[db.sp_index] != db.registers(call).values[db.sp_index]]
    assert len(generated.calls) > 100 and len(popped) > 30
    forward = sum(step_over_forward(db, call) == ret + 1 for call, ret in generated.calls)
    backward = sum(step_over_backward(db, ret + 1) == call for call, ret in generated.calls)
    # a random jump can land on a return address with a stack pointer that fits: allow a rare miss
    assert forward >= 0.97 * len(generated.calls) and backward >= 0.97 * len(generated.calls)
    assert sum(step_over_forward(db, call) == ret + 1 for call, ret in popped) >= 0.97 * len(popped)


@pytest.mark.parametrize("arch", ["x86", "x86_64", "arm", "aarch64"])
def test_generated_calls(arch):
    generated = tracegen.generate(arch, 3000, 9, call_share=0.08)
    db = open_text(generated.text, segment_steps=50)
    assert len(generated.calls) > 100
    forward = sum(step_over_forward(db, call) == ret + 1 for call, ret in generated.calls)
    backward = sum(step_over_backward(db, ret + 1) == call for call, ret in generated.calls)
    # a random jump can land on a return address with the same stack pointer: allow a rare miss
    assert forward >= 0.97 * len(generated.calls) and backward >= 0.97 * len(generated.calls)
