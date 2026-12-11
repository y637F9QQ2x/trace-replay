"""Register tables and architecture detection."""

from __future__ import annotations

import pytest

from trace_replay.core.arch import (
    AARCH64,
    ARCHITECTURES,
    ARM,
    LINK_CALLS,
    STACK_CALLS,
    X86,
    X86_64,
    architecture_by_name,
    architecture_for_binary_ninja,
    detect_architecture,
    generic_architecture,
)


@pytest.mark.parametrize("spec", ARCHITECTURES, ids=lambda spec: spec.name)
def test_tables_are_consistent(spec):
    assert spec.pc in spec.registers and spec.sp in spec.registers
    assert len(set(spec.registers)) == len(spec.registers) <= 64
    assert all(name == name.lower() for name in spec.registers)
    for alias, target in spec.aliases:
        assert target in spec.registers and alias not in spec.registers
    assert not set(spec.optional) & set(spec.registers)
    assert spec.value_digits == 2 * spec.pointer_size
    assert spec.binary_ninja
    if spec.link_register:
        assert spec.link_register in spec.registers and spec.call_convention == LINK_CALLS
    else:
        assert spec.call_convention == STACK_CALLS


def test_register_counts():
    assert len(X86.registers) == 9
    assert len(X86_64.registers) == 17
    assert len(ARM.registers) == 16
    assert len(AARCH64.registers) == 33  # x0-x28, fp, lr, sp, pc


def test_canonical_names():
    assert AARCH64.canonical("X29") == "fp"
    assert AARCH64.canonical(" x30 ") == "lr"
    assert AARCH64.canonical("x0") == "x0"
    assert ARM.canonical("R15") == "pc"
    assert ARM.canonical("r13") == "sp"
    assert ARM.canonical("fp") == "r11"
    assert X86_64.canonical("RIP") == "rip"


@pytest.mark.parametrize(
    "names, expected",
    [
        (["eax", "ebx", "ecx", "edx", "ebp", "esp", "esi", "edi", "eip"], X86),
        (["EIP"], X86),
        (["rax", "rip", "r8", "r15"], X86_64),
        (["rip"], X86_64),
        (["r0", "r1", "sp", "lr", "pc", "cpsr"], ARM),
        (["x0", "x1", "fp", "lr", "sp", "pc"], AARCH64),
        (["x29", "x30", "pc"], AARCH64),
    ],
)
def test_detection(names, expected):
    assert detect_architecture(names) is expected


@pytest.mark.parametrize("names", [[], ["pc", "sp"], ["r8", "r9", "r10"], ["foo", "bar"]])
def test_ambiguous_or_unknown_names_are_undecided(names):
    assert detect_architecture(names) is None


def test_a_tie_is_undecided():
    assert detect_architecture(["eax", "rax"]) is None


def test_generic_architecture():
    spec = generic_architecture(["zero", "at", "V0", "sp", "pc", "at"])
    assert spec is not None
    assert spec.name == "generic" and spec.pc == "pc" and spec.sp == "sp"
    assert spec.registers == ("zero", "at", "v0", "sp", "pc")
    assert spec.pointer_size == 8 and spec.call_convention == STACK_CALLS
    assert generic_architecture(["a0", "ip"], pointer_size=4).pointer_size == 4
    assert generic_architecture(["a0", "ip"], pointer_size=3).pointer_size == 8
    assert generic_architecture(["a0", "ip"]).sp == ""
    assert generic_architecture(["a0", "a1"]) is None
    assert generic_architecture(["", "pc"]).registers == ("pc",)


@pytest.mark.parametrize(
    "name, expected",
    [("x86", X86), ("i386", X86), ("x64", X86_64), ("AMD64", X86_64), ("x86-64", X86_64), ("arm", ARM),
     ("thumb2", ARM), ("arm64", AARCH64), ("aarch64", AARCH64), ("mips", None)],
)
def test_architecture_by_name(name, expected):
    assert architecture_by_name(name) is expected


@pytest.mark.parametrize(
    "name, expected",
    [("x86", X86), ("x86_64", X86_64), ("armv7", ARM), ("thumb2", ARM), ("thumb2eb", ARM), ("aarch64", AARCH64),
     ("mips32", None), ("", None), (None, None)],
)
def test_architecture_for_binary_ninja(name, expected):
    assert architecture_for_binary_ninja(name) is expected
