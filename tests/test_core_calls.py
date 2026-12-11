"""Stepping over calls and back over returns."""

from __future__ import annotations

import pytest

import tracegen
from helpers import open_fixture, open_text
from trace_replay.core import calls
from trace_replay.core.calls import call_return, return_from, step_over_backward, step_over_forward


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


def test_link_register_must_change():
    db = open_text("x0=0x0,sp=0x100,lr=0x404,pc=0x400\nlr=0x404,pc=0x500\npc=0x404\n")
    assert call_return(db, 0) is None  # lr re-stated with the same value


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


@pytest.mark.parametrize("arch", ["x86", "x86_64", "arm", "aarch64"])
def test_generated_calls(arch):
    generated = tracegen.generate(arch, 3000, 9, call_share=0.08)
    db = open_text(generated.text, segment_steps=50)
    assert len(generated.calls) > 100
    forward = sum(step_over_forward(db, call) == ret + 1 for call, ret in generated.calls)
    backward = sum(step_over_backward(db, ret + 1) == call for call, ret in generated.calls)
    # a random jump can land on a return address with the same stack pointer: allow a rare miss
    assert forward >= 0.97 * len(generated.calls) and backward >= 0.97 * len(generated.calls)
