"""Register tables of the architectures Tenet traces are recorded for, and their detection.

A Tenet trace names registers in lower or upper case (``rax=0x1``, ``EIP=0x401000``).
Each :class:`ArchSpec` lists the registers shown for an architecture, in display order,
the spellings tracers use for the same register (``x29`` and ``fp`` on AArch64), the
program counter and stack pointer, and how a call saves its return address (pushed on
the stack, or written to a link register).  Registers a trace logs that are not in the
table (flags, segment registers) are kept as extra registers after the table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = (
    "AARCH64",
    "ARCHITECTURES",
    "ARM",
    "ArchSpec",
    "LINK_CALLS",
    "STACK_CALLS",
    "X86",
    "X86_64",
    "architecture_by_name",
    "architecture_for_binary_ninja",
    "detect_architecture",
    "generic_architecture",
)

STACK_CALLS = "stack"
"""A call pushes its return address (x86, x86-64)."""
LINK_CALLS = "link"
"""A call writes its return address to a link register (ARM, AArch64)."""

PC_CANDIDATES = ("pc", "rip", "eip", "ip")
SP_CANDIDATES = ("sp", "rsp", "esp")


@dataclass(frozen=True)
class ArchSpec:
    """One architecture: its registers in display order and how to read them."""

    name: str
    """Short identifier (``x86``, ``x86_64``, ``arm``, ``aarch64`` or ``generic``)."""
    title: str
    """Human-readable name."""
    pointer_size: int
    pc: str
    sp: str
    registers: tuple
    """Canonical register names (lower case) in display order; includes ``pc`` and ``sp``."""
    aliases: tuple = ()
    """``(spelling, canonical name)`` pairs for other names of the same register."""
    optional: tuple = ()
    """Registers some tracers log (flags), placed after the table when a trace has them."""
    binary_ninja: tuple = ()
    """Binary Ninja architecture names that run this register set."""
    link_register: Optional[str] = None
    signature: tuple = ()
    """Names that identify the architecture in a trace (shared names are left out)."""

    @property
    def call_convention(self) -> str:
        return LINK_CALLS if self.link_register else STACK_CALLS

    @property
    def value_digits(self) -> int:
        """Hex digits of a pointer-sized value."""
        return self.pointer_size * 2

    def canonical(self, name: str) -> str:
        """The canonical spelling of a register name (lower case, aliases resolved)."""
        key = name.strip().lower()
        for alias, target in self.aliases:
            if alias == key:
                return target
        return key


X86 = ArchSpec(
    name="x86",
    title="x86",
    pointer_size=4,
    pc="eip",
    sp="esp",
    registers=("eax", "ebx", "ecx", "edx", "ebp", "esp", "esi", "edi", "eip"),
    optional=("eflags",),
    binary_ninja=("x86",),
    signature=("eip", "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp"),
)

X86_64 = ArchSpec(
    name="x86_64",
    title="x86-64",
    pointer_size=8,
    pc="rip",
    sp="rsp",
    registers=(
        "rax", "rbx", "rcx", "rdx", "rbp", "rsp", "rsi", "rdi",
        "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "rip",
    ),
    optional=("rflags", "eflags"),
    binary_ninja=("x86_64",),
    signature=("rip", "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "rflags"),
)

ARM = ArchSpec(
    name="arm",
    title="ARM (AArch32)",
    pointer_size=4,
    pc="pc",
    sp="sp",
    registers=(
        "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr", "pc",
    ),
    aliases=(("r13", "sp"), ("r14", "lr"), ("r15", "pc"), ("sb", "r9"), ("sl", "r10"), ("fp", "r11"), ("ip", "r12")),
    optional=("cpsr",),
    binary_ninja=("armv7", "thumb2", "armv7eb", "thumb2eb"),
    link_register="lr",
    signature=("r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "cpsr"),
)

AARCH64 = ArchSpec(
    name="aarch64",
    title="AArch64",
    pointer_size=8,
    pc="pc",
    sp="sp",
    registers=tuple(f"x{index}" for index in range(29)) + ("fp", "lr", "sp", "pc"),
    aliases=(("x29", "fp"), ("x30", "lr")),
    optional=("nzcv", "cpsr"),
    binary_ninja=("aarch64",),
    link_register="lr",
    signature=tuple(f"x{index}" for index in range(31)) + ("nzcv",),
)

ARCHITECTURES = (X86, X86_64, ARM, AARCH64)

_NAME_ALIASES = (
    ("x86", X86),
    ("i386", X86),
    ("i686", X86),
    ("x86_64", X86_64),
    ("x86-64", X86_64),
    ("x64", X86_64),
    ("amd64", X86_64),
    ("arm", ARM),
    ("armv7", ARM),
    ("thumb2", ARM),
    ("aarch32", ARM),
    ("aarch64", AARCH64),
    ("arm64", AARCH64),
)


def architecture_by_name(name: str) -> Optional[ArchSpec]:
    """The architecture called ``name`` (``x64``, ``amd64``, ``arm64`` and similar accepted)."""
    key = name.strip().lower()
    for alias, spec in _NAME_ALIASES:
        if alias == key:
            return spec
    return None


def architecture_for_binary_ninja(name: Optional[str]) -> Optional[ArchSpec]:
    """The register table for a Binary Ninja architecture name (``x86_64``, ``thumb2``)."""
    if not name:
        return None
    for spec in ARCHITECTURES:
        if name in spec.binary_ninja:
            return spec
    return None


def detect_architecture(names: Iterable[str]) -> Optional[ArchSpec]:
    """The architecture whose distinctive register names the trace uses most, or None.

    Names shared by several architectures (``pc``, ``sp``, ``r8``) do not count; a tie
    is undecided.
    """
    seen = {str(name).strip().lower() for name in names}
    scores = sorted(((len(seen.intersection(spec.signature)), index) for index, spec in enumerate(ARCHITECTURES)), reverse=True)
    best, runner_up = scores[0], scores[1]
    if best[0] == 0 or best[0] == runner_up[0]:
        return None
    return ARCHITECTURES[best[1]]


def generic_architecture(names: Iterable[str], pointer_size: int = 8, limit: int = 64) -> Optional[ArchSpec]:
    """A register table made from the names a trace uses, for an architecture not listed above.

    Needs a program counter among the names (``pc``, ``rip``, ``eip`` or ``ip``); None
    otherwise.  Registers keep the order in which they were first seen; past ``limit``
    names (at least 2), only the program counter and stack pointer are still taken.
    """
    seen: dict = {}
    for name in names:
        key = str(name).strip().lower()
        if key:
            seen.setdefault(key, None)
    ordered = list(seen)
    pc = next((name for name in PC_CANDIDATES if name in seen), None)
    if pc is None:
        return None
    sp = next((name for name in SP_CANDIDATES if name in seen), "")
    if len(ordered) > limit:
        required = {pc, sp} - {""}
        room = max(2, limit) - len(required)
        kept = []
        for name in ordered:
            if name in required:
                kept.append(name)
            elif room > 0:
                kept.append(name)
                room -= 1
        ordered = kept
    return ArchSpec(
        name="generic",
        title="Unknown architecture",
        pointer_size=pointer_size if pointer_size in (4, 8) else 8,
        pc=pc,
        sp=sp,
        registers=tuple(ordered),
    )
