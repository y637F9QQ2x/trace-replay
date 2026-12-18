"""Synthetic Tenet traces with known ground truth, and a brute-force reference model.

:func:`generate` simulates a small program (straight-line code, jumps, calls and
returns, loads, stores and read-modify-write accesses in a stack, a data area and a
heap, some code in a "library" outside the binary) and writes the trace a tracer would
produce for it.  :class:`Reference` reads a trace the slow, obvious way - every step's
full state and accesses - so tests can compare
:class:`~trace_replay.core.tracedb.TraceDB` answers with it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from trace_replay.core.arch import AARCH64, ARM, X86, X86_64, ArchSpec
from trace_replay.core.parser import READ, WRITE, parse_line

ARCHES = {"x86": X86, "x86_64": X86_64, "arm": ARM, "aarch64": AARCH64}
CODE_BASES = {"x86": 0x401000, "x86_64": 0x140001000, "arm": 0x10000, "aarch64": 0x400000}
LIBRARY_BASES = {"x86": 0x77001000, "x86_64": 0x7FF8A0001000, "arm": 0xB6F01000, "aarch64": 0x7F80001000}
STACK_TOPS = {"x86": 0x0019FF00, "x86_64": 0x14FF00, "arm": 0xBEFFF000, "aarch64": 0x7FFFFFF000}
DATA_BASES = {"x86": 0x00420000, "x86_64": 0x140020000, "arm": 0x30000, "aarch64": 0x420000}
HEAP_BASES = {"x86": 0x02000000, "x86_64": 0x20000000, "arm": 0x60000, "aarch64": 0x10000000}
NOISE = ("", "   ", "#comment", "garbage!", "mr=zz:00", ",,,", "rax=0xZZ", "mw=0x10", "=", "pc=-0x5")


@dataclass
class Generated:
    arch: ArchSpec
    lines: list
    code_base: int
    library_base: int
    stack_top: int
    data_base: int
    heap_base: int
    calls: list = field(default_factory=list)
    """``(call step, return step)`` of every simulated call that returned (steps of the instructions)."""
    lengths: dict = field(default_factory=dict)
    """Instruction length at every code address the simulation executed."""

    @property
    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


def _fmt(value: int) -> str:
    return f"{value:#x}"


def generate(arch_name: str = "x86_64", steps: int = 500, seed: int = 1, *, upper_data: bool = False,
             noise: bool = False, library_share: float = 0.1, big_accesses: bool = True,
             call_share: float = 0.06, callee_pops: float = 0.0) -> Generated:
    """A trace of ``steps`` steps for ``arch_name`` (``x86``, ``x86_64``, ``arm``, ``aarch64``).

    ``callee_pops`` is the share of x86/x86-64 returns that also pop their arguments
    (``ret N``, as stdcall, thiscall and fastcall functions do): the stack pointer then
    comes back 4 to 64 bytes above its value before the call.
    """
    rng = random.Random(seed)
    arch = ARCHES[arch_name]
    size = arch.pointer_size
    mask = (1 << (8 * size)) - 1
    variable = arch_name.startswith("x86")
    code, library = CODE_BASES[arch_name], LIBRARY_BASES[arch_name]
    stack_top, data, heap = STACK_TOPS[arch_name], DATA_BASES[arch_name], HEAP_BASES[arch_name]
    general = [name for name in arch.registers if name not in (arch.pc, arch.sp, arch.link_register)]
    regs = {name: rng.getrandbits(8 * size) for name in general}
    regs[arch.sp] = stack_top
    if arch.link_register:
        regs[arch.link_register] = code + 0x40
    memory: dict = {}
    lengths: dict = {}

    def length_at(address: int) -> int:
        if address not in lengths:
            lengths[address] = rng.choice((1, 2, 3, 4, 5, 6, 7)) if variable else 4
        return lengths[address]

    def read_bytes(address: int, count: int) -> bytes:
        out = bytearray()
        for byte in range(address, address + count):
            if byte not in memory:
                memory[byte] = rng.getrandbits(8)
            out.append(memory[byte])
        return bytes(out)

    def write_bytes(address: int, count: int) -> bytes:
        out = bytes(rng.getrandbits(8) for _ in range(count))
        for offset, value in enumerate(out):
            memory[address + offset] = value
        return out

    def hexdata(content: bytes) -> str:
        return content.hex().upper() if upper_data else content.hex()

    pc = code
    lines = [",".join(f"{name}={_fmt(regs[name])}" for name in arch.registers if name != arch.pc) + f",{arch.pc}={_fmt(pc)}"]
    call_stack: list = []  # (return address, sp before the call, call step)
    calls: list = []
    for executing in range(steps - 1):
        changes: dict = {}
        accesses: list = []
        sp = regs[arch.sp]
        next_pc = pc + length_at(pc)
        roll = rng.random()
        if roll < call_share and len(call_stack) < 6:
            target = (library if rng.random() < library_share else code) + rng.randrange(0, 0x3000, 4)
            return_address = next_pc
            if arch.link_register:
                changes[arch.link_register] = return_address
            else:
                slot = (sp - size) & mask
                changes[arch.sp] = slot
                value = return_address.to_bytes(size, "little")
                for offset, byte in enumerate(value):
                    memory[slot + offset] = byte
                accesses.append(("mw", slot, value))
            call_stack.append((return_address, sp, executing))
            next_pc = target
        elif roll < 2 * call_share and call_stack:
            return_address, old_sp, call_step = call_stack.pop()
            if arch.link_register:
                if regs[arch.link_register] != return_address:
                    changes[arch.link_register] = return_address  # restored before the return
            else:
                slot = (old_sp - size) & mask
                if callee_pops:
                    # A real return jumps to the address it reads: a stack write that hit the slot
                    # since the call (the simulation does not avoid it) is undone, as a tracer would
                    # never show a return read that disagrees with where it went.
                    for offset, byte in enumerate(return_address.to_bytes(size, "little")):
                        memory[slot + offset] = byte
                accesses.append(("mr", slot, read_bytes(slot, size)))
            returned_sp = old_sp
            if callee_pops and not arch.link_register and rng.random() < callee_pops:
                returned_sp = (old_sp + 4 * rng.randint(1, 16)) & mask  # ret N: the arguments go too
            if sp != returned_sp:
                changes[arch.sp] = returned_sp
            next_pc = return_address
            calls.append((call_step, executing))
        elif roll < 0.2:
            base = library if pc >= library else code
            next_pc = base + rng.randrange(0, 0x3000, 2 if variable else 4)
        else:
            for name in rng.sample(general, rng.choice((0, 1, 1, 2, 3))):
                changes[name] = rng.getrandbits(8 * size)
            if rng.random() < 0.5:
                region = rng.choice(("stack", "data", "heap"))
                base = {"stack": sp - 0x80, "data": data, "heap": heap}[region]
                address = base + rng.randrange(0, 0x100)
                width = rng.choice((1, 2, 4, 8, 8, 16))
                if big_accesses and rng.random() < 0.02:
                    width = rng.choice((64, 256, 4097))
                op = rng.random()
                if op < 0.45:
                    accesses.append(("mr", address, read_bytes(address, width)))
                elif op < 0.85:
                    accesses.append(("mw", address, write_bytes(address, width)))
                elif op < 0.95:
                    read_bytes(address, width)
                    accesses.append(("mrw", address, write_bytes(address, width)))
                else:
                    other = data + rng.randrange(0, 0x100)
                    accesses.append(("mr", other, read_bytes(other, width)))
                    accesses.append(("mw", address, write_bytes(address, width)))
            if rng.random() < 0.03:
                changes[arch.sp] = (sp - rng.choice((8, 16, 32))) & mask
        for name, value in changes.items():
            regs[name] = value
        fields = [f"{name}={_fmt(value)}" for name, value in changes.items()]
        fields.append(f"{arch.pc}={_fmt(next_pc)}")
        fields.extend(f"{kind}={_fmt(address)}:{hexdata(content)}" for kind, address, content in accesses)
        rng.shuffle(fields)
        lines.append(",".join(fields))
        pc = next_pc
        if noise and rng.random() < 0.03:
            lines.append(rng.choice(NOISE))
    return Generated(arch, lines, code, library, stack_top, data, heap, calls, lengths)


def write_large(path: str, steps: int, seed: int = 1, loop: int = 4096) -> int:
    """Stream an x86-64 trace of ``steps`` lines to ``path`` without keeping it in memory.

    The program runs a loop of ``loop`` instructions over and over: each iteration reads
    and writes a sliding window of a stack and a buffer, so the page index sees both hot
    and cold memory.  Returns the file size.
    """
    rng = random.Random(seed)
    code, stack, buffer = 0x140001000, 0x14F000, 0x20000000
    regs = ["rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8", "r9"]
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write(",".join(f"{name}=0x0" for name in X86_64.registers if name not in ("rip", "rsp"))
                     + f",rsp={stack:#x},rip={code:#x}\n")
        lines = []
        for step in range(1, steps):
            position = step % loop
            fields = [f"{regs[step % len(regs)]}={rng.getrandbits(32):#x}", f"rip={code + 4 * position:#x}"]
            if step % 3 == 0:
                fields.append(f"mr={stack - 8 * (position % 64):#x}:{rng.getrandbits(64):016x}")
            if step % 5 == 0:
                fields.append(f"mw={buffer + 8 * (step % 100003):#x}:{rng.getrandbits(64):016x}")
            lines.append(",".join(fields))
            if len(lines) >= 10000:
                handle.write("\n".join(lines) + "\n")
                lines.clear()
        if lines:
            handle.write("\n".join(lines) + "\n")
        return handle.tell()


class Reference:
    """The obvious model of a trace: every step's state and accesses, computed in full."""

    def __init__(self, text: str, arch: ArchSpec) -> None:
        self.arch = arch
        self.pcs: list = []
        self.states: list = []
        self.changed: list = []
        self.accesses: list = []  # per step: (kind, address, data) made by the step's instruction
        regs: dict = {}
        pc: Optional[int] = None
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            registers, accesses, _ = parse_line(line)
            if not registers and not accesses:
                continue
            step = len(self.pcs)
            if accesses and step:
                self.accesses[step - 1].extend(accesses)
            changed = set()
            for name, value in registers:
                name = arch.canonical(name)
                if name == arch.pc:
                    if pc != value:
                        changed.add(name)
                    pc = value
                    continue
                if name not in regs or regs[name] != value:
                    changed.add(name)
                regs[name] = value
            self.pcs.append(pc)
            self.states.append(dict(regs))
            self.changed.append(changed)
            self.accesses.append([(READ, address, data) for _, address, data in accesses] if not step else [])
        self.steps = len(self.pcs)

    def _touches(self, step: int, address: int, length: int, kinds: int) -> bool:
        return any(
            kind & kinds and start < address + length and start + len(data) > address
            for kind, start, data in self.accesses[step]
        )

    def next_access(self, address: int, step: int, kinds: int, length: int = 1) -> Optional[int]:
        return next((s for s in range(step + 1, self.steps) if self._touches(s, address, length, kinds)), None)

    def prev_access(self, address: int, step: int, kinds: int, length: int = 1) -> Optional[int]:
        return next((s for s in range(min(step - 1, self.steps - 1), -1, -1) if self._touches(s, address, length, kinds)), None)

    def next_execution(self, address: int, step: int) -> Optional[int]:
        return next((s for s in range(step + 1, self.steps) if self.pcs[s] == address), None)

    def prev_execution(self, address: int, step: int) -> Optional[int]:
        return next((s for s in range(min(step - 1, self.steps - 1), -1, -1) if self.pcs[s] == address), None)

    def memory(self, step: int, address: int, length: int) -> tuple:
        """``(values, states)`` per byte: state 0 unknown, 1 known, 2 inferred from a later read."""
        values = [0] * length
        states = [0] * length
        written_now = set()
        for kind, start, data in self.accesses[step]:
            if kind & WRITE:
                written_now.update(range(start, start + len(data)))
        for byte in range(address, address + length):
            slot = byte - address
            found = None
            for kind, start, data in self.accesses[step]:
                if kind == READ and start <= byte < start + len(data) and byte not in written_now:
                    found = data[byte - start]
                    break
            if found is None:
                for earlier in range(step - 1, -1, -1):
                    # the memory after an instruction: its (last) write of the byte, else what it read
                    written = [data[byte - start] for kind, start, data in self.accesses[earlier]
                               if kind & WRITE and start <= byte < start + len(data)]
                    read = [data[byte - start] for kind, start, data in self.accesses[earlier]
                            if not kind & WRITE and start <= byte < start + len(data)]
                    if written or read:
                        found = (written or read)[-1]
                        break
            if found is not None:
                values[slot], states[slot] = found, 1
                continue
            if byte in written_now:
                continue
            for later in range(step + 1, self.steps):
                touching = [(kind, start, data) for kind, start, data in self.accesses[later]
                            if start <= byte < start + len(data)]
                if not touching:
                    continue
                if not any(kind & WRITE for kind, _, _ in touching):
                    kind, start, data = touching[0]
                    values[slot], states[slot] = data[byte - start], 2
                break
        return values, states
