"""Call-level navigation: stepping over calls, forwards and backwards.

Without disassembling, a call is recognised from what the trace shows it did:

* x86 / x86-64 (the return address is pushed): the instruction wrote one pointer at the
  new stack pointer (one pointer below the old one), the value written is 1..15 bytes
  past the instruction, and the next instruction is not that address.
* ARM / AArch64 (the return address goes to the link register): the next step has a
  link register value 2 or 4 bytes past the instruction (the Thumb bit cleared), and
  the next instruction is neither that address nor the instruction's fall-through.
  The value need not be new: a call repeated from the same site writes the value the
  link register already holds, which a trace does not log as a change.  An unchanged
  value 4 bytes past an A32/Thumb instruction is not taken as a call when the
  instruction 2 bytes past it has run before: that is a 2-byte Thumb call, the one that
  wrote the value, and the instruction before it (a taken branch or conditional
  return) is not a call.

Stepping over a call goes to the first later step that runs the return address with
the stack pointer back at its value before the call.  Stepping backwards over a return
finds the call it returns from the same way, in reverse.  Both searches take a
``cancelled()`` callback, passed on to every trace query they make.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

from .arch import LINK_CALLS
from .parser import WRITE

if TYPE_CHECKING:  # pragma: no cover
    from .tracedb import TraceDB

__all__ = ("MAX_CANDIDATES", "call_return", "return_from", "step_over_backward", "step_over_forward")

MAX_CANDIDATES = 4096
"""Executions of a return address (or call site) examined before giving up."""


def _sp(db: "TraceDB", step: int) -> Optional[int]:
    if db.sp_index < 0:
        return None
    return db.registers(step).values[db.sp_index]


def call_return(db: "TraceDB", step: int, cancelled: Optional[Callable[[], bool]] = None) -> Optional[tuple]:
    """``(return address, stack pointer before the call)`` when step ``step`` runs a call, else None.

    ``cancelled()`` is passed on to the trace query an unchanged link register needs.
    """
    if not 0 <= step < db.step_count - 1 or db.sp_index < 0:
        return None
    here, there = db.registers(step), db.registers(step + 1)
    pc, next_pc, sp = here.pc, there.pc, here.values[db.sp_index]
    if pc is None or next_pc is None or sp is None:
        return None
    if db.arch.call_convention == LINK_CALLS:
        link = db.arch.link_register
        if link not in db.register_names:
            return None
        link_index = db.register_names.index(link)
        value = there.values[link_index]
        if value is None:
            return None
        target = value & ~1
        if target - pc not in (2, 4) or next_pc == target:
            return None
        if not there.is_changed(link_index):
            if next_pc - pc in (2, 4):
                # An unchanged link register at an instruction that falls through is a stale
                # return address, e.g. a Thumb branch not taken 2 bytes before a call site.
                return None
            if (target - pc == 4 and db.arch.name != "aarch64"
                    and db.prev_execution(pc + 2, step, cancelled) is not None):
                # pc + 2 is the middle of a 4-byte call at pc, which never runs as an
                # instruction; having run, it is the 2-byte Thumb call that wrote the stale
                # value, and the instruction at pc (a taken branch or return) is no call.
                return None
        return target, sp
    size = db.arch.pointer_size
    new_sp = there.values[db.sp_index]
    if new_sp is None or new_sp != (sp - size) & ((1 << (8 * size)) - 1):
        return None
    for access in db.accesses(step):
        if access.kind & WRITE and access.address == new_sp and access.length == size:
            target = int.from_bytes(access.data, "little")
            if 0 < target - pc <= 15 and next_pc != target:
                return target, sp
    return None


def step_over_forward(db: "TraceDB", step: int, cancelled: Optional[Callable[[], bool]] = None) -> int:
    """The step where the call at ``step`` has returned; the next step when ``step`` is not a call.

    The last step stays where it is; a call that does not return within the trace is
    stepped into (the next step).
    """
    if step >= db.step_count - 1:
        return db.step_count - 1
    found = call_return(db, step, cancelled)
    if found is None:
        return step + 1
    target, sp = found
    candidate: Optional[int] = step
    for _ in range(MAX_CANDIDATES):
        candidate = db.next_execution(target, candidate, cancelled)  # type: ignore[arg-type]
        if candidate is None:
            break
        if _sp(db, candidate) == sp:
            return candidate
    return step + 1


def return_from(db: "TraceDB", step: int, cancelled: Optional[Callable[[], bool]] = None) -> Optional[int]:
    """The step of the call that the instruction before ``step`` returned from, or None.

    The previous instruction must have jumped to ``pc(step)``, and a call recognised by
    :func:`call_return` must name that address as its return address with the same
    stack pointer.
    """
    if not 1 <= step < db.step_count:
        return None
    pc, previous_pc, sp = db.pc(step), db.pc(step - 1), _sp(db, step)
    if pc is None or previous_pc is None or sp is None or 0 < pc - previous_pc <= 15:
        return None
    if db.arch.call_convention == LINK_CALLS:
        # The call sites 4 (and, for A32/Thumb, 2) bytes before the return address, merged
        # latest first.  Each address is followed back past its last execution only once,
        # and is dropped when it runs no earlier: no search that found nothing is repeated.
        distances = (4,) if db.arch.name == "aarch64" else (4, 2)  # AArch64 calls are always 4 bytes
        pending: dict = {}
        for distance in distances:
            if pc >= distance:
                site = db.prev_execution(pc - distance, step, cancelled)
                if site is not None:
                    pending[distance] = site
        for _ in range(MAX_CANDIDATES):
            if not pending:
                return None
            distance = max(pending, key=pending.__getitem__)
            found = pending[distance]
            if call_return(db, found, cancelled) == (pc, sp):
                return found
            following = db.prev_execution(pc - distance, found, cancelled)
            if following is None:
                del pending[distance]
            else:
                pending[distance] = following
        return None
    size = db.arch.pointer_size
    slot = (sp - size) & ((1 << (8 * size)) - 1)
    before = step - 1
    for _ in range(MAX_CANDIDATES):
        candidate = db.prev_access(slot, before, WRITE, size, cancelled)
        if candidate is None:
            return None
        if call_return(db, candidate, cancelled) == (pc, sp):
            return candidate
        before = candidate
    return None


def step_over_backward(db: "TraceDB", step: int, cancelled: Optional[Callable[[], bool]] = None) -> int:
    """The call that the previous instruction returned from; else the previous step."""
    if step <= 0:
        return 0
    found = return_from(db, step, cancelled)
    return found if found is not None else step - 1
