"""TraceDB against the TRUE machine state of a simulated program (not a re-implementation of the rules).

``tracegen.Reference`` re-derives TraceDB's answers from the trace text with the same
rules, so a rule both get wrong goes unnoticed.  Here a small machine is simulated
instead: every byte of memory has a defined value from the start, instructions read,
write and read-modify-write it, and the trace is what a tracer logs (fields in random
order on each line, as tracers differ).  Every register value and every byte TraceDB
calls known or inferred must equal the simulated machine's, and the classification and
the navigation queries must match a brute-force scan of what the simulation did.
"""

from __future__ import annotations

import bisect
import hashlib
import random

import pytest

from helpers import open_text
from trace_replay.core.model import INFERRED, KNOWN, UNKNOWN
from trace_replay.core.parser import READ, READ_WRITE, WRITE

KIND_NAMES = {READ: "mr", WRITE: "mw", READ_WRITE: "mrw"}
REGIONS = (0x7000, 0x7040, 0x7FF8, 0x9FF8)
"""Access bases; some accesses cross a 64-byte line or a 4 KiB page."""
WINDOWS = ((0x7000, 96), (0x7FF0, 48), (0x9FF0, 48))


def initial_byte(address: int) -> int:
    """The value of a byte before anything wrote it (defined for every address)."""
    return hashlib.blake2b(address.to_bytes(8, "little"), digest_size=1).digest()[0]


class Machine:
    """A simulated run: true registers, true memory, the accesses each instruction made, and its trace."""

    def __init__(self, seed: int, steps: int) -> None:
        rng = random.Random(seed)
        self.writes: dict = {}  # byte -> ([steps], [values]) of the writes, in step order
        self.accesses: list = [[]]  # per step: (kind, address, data) made by that step's instruction
        names = ["rax", "rbx", "rcx", "rdx", "rsp"]
        registers = {name: rng.getrandbits(64) for name in names}
        pc = 0x401000
        first = ",".join(f"{name}={registers[name]:#x}" for name in names) + f",rip={pc:#x}"
        if rng.random() < 0.5:  # some tracers show memory on the first line
            address = 0x7000 + rng.randrange(64)
            data = self.read(address, 4, 0)
            self.accesses[0].append((READ, address, data))
            first += f",mr={address:#x}:{data.hex()}"
        lines = [first]
        self.pcs = [pc]
        self.registers = [dict(registers)]
        for step in range(steps - 1):  # the instruction of `step` runs now
            fields = []
            for name in rng.sample(names, rng.choice((0, 0, 1, 2))):
                registers[name] = rng.getrandbits(64)
                fields.append(f"{name}={registers[name]:#x}")
            made = self._instruction(rng, step)
            for kind, address, data in made:
                if kind & WRITE:
                    for offset, value in enumerate(data):
                        steps_list, values = self.writes.setdefault(address + offset, ([], []))
                        steps_list.append(step)
                        values.append(value)
            pc = 0x401000 + rng.randrange(0x40) * 4 if rng.random() < 0.2 else pc + rng.choice((1, 2, 3, 5))
            fields.append(f"rip={pc:#x}")
            fields.extend(f"{KIND_NAMES[kind]}={address:#x}:{data.hex()}" for kind, address, data in made)
            rng.shuffle(fields)  # a read may be logged after the write of the same instruction
            lines.append(",".join(fields))
            self.accesses[step].extend(made)
            self.accesses.append([])
            self.pcs.append(pc)
            self.registers.append(dict(registers))
        self.text = "\n".join(lines) + "\n"
        self.steps = len(self.pcs)

    def _instruction(self, rng: random.Random, step: int) -> list:
        """The accesses of one instruction (at most one write)."""
        base = rng.choice(REGIONS) + rng.randrange(24)
        width = rng.choice((1, 2, 4, 8, 16))
        fresh = bytes(rng.getrandbits(8) for _ in range(width))
        roll = rng.random()
        if roll < 0.25:
            return [(READ, base, self.read(base, width, step))]
        if roll < 0.45:
            return [(WRITE, base, fresh)]
        if roll < 0.60:  # read-modify-write logged as the old value read and the new one written
            return [(READ, base, self.read(base, width, step)), (WRITE, base, fresh)]
        if roll < 0.70:  # read-modify-write logged as one access with the new value
            return [(READ_WRITE, base, fresh)]
        if roll < 0.80:  # read one place, write another (they may overlap)
            other = rng.choice(REGIONS) + rng.randrange(24)
            return [(READ, other, self.read(other, width, step)), (WRITE, base, fresh)]
        return []

    def value(self, address: int, step: int) -> int:
        """The true value of a byte when step ``step`` starts (before its instruction runs)."""
        steps_list, values = self.writes.get(address, ((), ()))
        index = bisect.bisect_left(steps_list, step) - 1
        return values[index] if index >= 0 else initial_byte(address)

    def read(self, address: int, width: int, step: int) -> bytes:
        return bytes(self.value(address + offset, step) for offset in range(width))

    def touches(self, step: int, byte: int) -> list:
        return [kind for kind, start, data in self.accesses[step] if start <= byte < start + len(data)]

    def timeline(self, byte: int) -> tuple:
        """``(steps, kinds)``: every step whose instruction touches ``byte``, and the access kinds it uses."""
        cache = self.__dict__.setdefault("_timelines", {})
        if byte not in cache:
            steps, kinds = [], []
            for step in range(self.steps):
                touched = self.touches(step, byte)
                if touched:
                    steps.append(step)
                    kinds.append(touched)
            cache[byte] = (steps, kinds)
        return cache[byte]

    def expected_state(self, step: int, byte: int) -> int:
        """Known: touched by an earlier instruction, or read (not written) by this one.  Inferred:
        otherwise not written by this one, and the next instruction to touch it only reads it."""
        steps, kinds = self.timeline(byte)
        index = bisect.bisect_left(steps, step)
        now = kinds[index] if index < len(steps) and steps[index] == step else []
        written_now = any(kind & WRITE for kind in now)
        if (READ in now and not written_now) or index > 0:
            return KNOWN
        later = index + 1 if now else index
        if not written_now and later < len(steps):
            return INFERRED if all(kind == READ for kind in kinds[later]) else UNKNOWN
        return UNKNOWN

    def next_access(self, address: int, length: int, step: int, kinds: int):
        return next((s for s in range(max(step + 1, 0), self.steps) if self._hits(s, address, length, kinds)), None)

    def prev_access(self, address: int, length: int, step: int, kinds: int):
        return next((s for s in range(min(step - 1, self.steps - 1), -1, -1) if self._hits(s, address, length, kinds)),
                    None)

    def _hits(self, step: int, address: int, length: int, kinds: int) -> bool:
        return any(kind & kinds and start < address + length and address < start + len(data)
                   for kind, start, data in self.accesses[step])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("segment_steps", [1, 7, 4096])
def test_state_matches_the_simulated_machine(seed, segment_steps):
    machine = Machine(seed, 180)
    db = open_text(machine.text, segment_steps=segment_steps, cache_size=1 << 15)
    assert db.step_count == machine.steps
    for step in range(machine.steps):
        state = db.registers(step)
        assert state.pc == machine.pcs[step]
        assert {name: state.value(name) for name in machine.registers[step]} == machine.registers[step]
        made = sorted((access.kind, access.address, access.data) for access in db.accesses(step))
        assert made == sorted(machine.accesses[step]), step
        for start, length in WINDOWS:
            snapshot = db.memory(step, start, length, budget=1 << 20)
            assert snapshot.complete
            for offset in range(length):
                byte = start + offset
                assert snapshot.known[offset] == machine.expected_state(step, byte), (step, hex(byte))
                if snapshot.known[offset]:
                    assert snapshot.data[offset] == machine.value(byte, step), (step, hex(byte))


@pytest.mark.parametrize("seed", [5, 6])
def test_navigation_matches_the_simulated_machine(seed):
    machine = Machine(seed, 240)
    db = open_text(machine.text, segment_steps=5)
    rng = random.Random(seed)
    for _ in range(400):
        address = rng.choice(REGIONS) + rng.randrange(-4, 44)
        length = rng.choice((1, 1, 2, 4, 8, 32))
        step = rng.randrange(-1, machine.steps + 1)
        kinds = rng.choice((READ, WRITE, READ_WRITE))
        assert db.next_access(address, step, kinds, length) == machine.next_access(address, length, step, kinds)
        assert db.prev_access(address, step, kinds, length) == machine.prev_access(address, length, step, kinds)
    for _ in range(200):
        pc, step = rng.choice(machine.pcs), rng.randrange(-1, machine.steps + 1)
        expected_next = next((s for s in range(step + 1, machine.steps) if machine.pcs[s] == pc), None)
        expected_prev = next((s for s in range(min(step - 1, machine.steps - 1), -1, -1) if machine.pcs[s] == pc), None)
        assert db.next_execution(pc, step) == expected_next
        assert db.prev_execution(pc, step) == expected_prev


@pytest.mark.parametrize("line", ["mr=0x100:11,mw=0x100:22", "mw=0x100:22,mr=0x100:11",
                                  "mw=0x100:22,mr=0x0ff:0011", "mrw=0x100:22,mr=0x100:11"])
def test_a_write_wins_over_a_read_of_the_same_instruction_in_any_order(line):
    """``add [mem], r`` logs the old value read and the new value written; afterwards memory holds the new one."""
    db = open_text(f"eax=0x1,eip=0x10\neip=0x12,{line}\neip=0x14\n")  # line 1 holds the accesses of step 0
    for step in (1, 2):
        after = db.memory(step, 0x100, 1)
        assert after.known[0] == KNOWN and after.data == b"\x22"
    during = db.memory(0, 0x100, 1)  # the instruction itself: it writes the byte, whose old value is not shown
    assert during.access[0] & WRITE and during.after == b"\x22" and during.known[0] == UNKNOWN


def test_a_later_write_of_the_same_step_wins_over_an_earlier_one():
    db = open_text("eax=0x1,eip=0x10\neip=0x12,mw=0x100:11,mw=0x100:22\neip=0x14\n")
    assert db.memory(1, 0x100, 1).data == b"\x22"
