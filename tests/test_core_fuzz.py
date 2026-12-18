"""Seeded mutation fuzzing: parsers and readers succeed or raise only their own errors."""

from __future__ import annotations

import gzip
import io
import random
import struct
import zlib

import tracegen
from helpers import cache_bytes, fixture_text
from trace_replay.core import indexer
from trace_replay.core.arch import X86_64
from trace_replay.core.errors import CacheError, ParseError
from trace_replay.core.indexer import MAX_SPELLING_LENGTH, IndexOptions, index_trace
from trace_replay.core.parser import SPLIT_WINDOW, parse_line
from trace_replay.core.segment import SegmentBuilder, decode_segment
from trace_replay.core.source import TraceSource, _GzipReader
from trace_replay.core.store import CacheWriter
from trace_replay.core.tracedb import TraceDB

ITERATIONS = 2000
ALPHABET = "0123456789abcdefABCDEFxX=:,;mrwpcsiax \t-_.#é\x00"


def mutate_text(rng: random.Random, text: str) -> str:
    chars = list(text)
    for _ in range(rng.randint(1, 6)):
        action = rng.random()
        if not chars:
            chars = list(rng.choice(ALPHABET) * 3)
        position = rng.randrange(len(chars))
        if action < 0.3:
            chars[position] = rng.choice(ALPHABET)
        elif action < 0.5:
            del chars[position]
        elif action < 0.7:
            chars.insert(position, rng.choice(ALPHABET))
        elif action < 0.8:
            chars = chars[:position]
        elif action < 0.9:
            chars.insert(position, rng.choice([",", "=", ":", "\n", ",,", "mw=", "0x" + "f" * rng.randint(1, 40)]))
        else:
            start = rng.randrange(len(chars))
            chars[position:position] = chars[start:start + rng.randint(1, 30)]
    return "".join(chars)


def mutate_bytes(rng: random.Random, data: bytes) -> bytes:
    raw = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        action = rng.random()
        if not raw:
            break
        position = rng.randrange(len(raw))
        if action < 0.45:
            raw[position] ^= 1 << rng.randrange(8)
        elif action < 0.6:
            raw[position] = rng.choice((0, 0xFF, 0x7F, 0x80))
        elif action < 0.75:
            del raw[position:position + rng.randint(1, 64)]
        elif action < 0.85:
            raw = raw[:position]
        else:
            width = rng.choice((4, 8))
            raw[position:position + width] = rng.getrandbits(8 * width).to_bytes(width, "little")
    return bytes(raw)


def test_parse_line_never_raises():
    rng = random.Random(1001)
    seeds = [line for name in ("x86_frame.trace", "x64_wtf.trace", "x86_damaged.trace", "aarch64_frida.trace")
             for line in fixture_text(name).splitlines() if line]
    for _ in range(ITERATIONS * 2):
        line = mutate_text(rng, rng.choice(seeds))
        registers, accesses, bad = parse_line(line)
        assert bad >= 0
        for name, value in registers:
            assert isinstance(name, str) and 0 <= value < 1 << 64
        for kind, address, data in accesses:
            assert kind in (1, 2, 3) and data and address + len(data) <= 1 << 64


def test_fast_tokenizer_agrees_with_the_reference_parser():
    rng = random.Random(1002)
    builder = indexer._Builder(CacheWriter(io.BytesIO()), IndexOptions(architecture="x86_64"))
    seeds = [line for line in fixture_text("x64_wtf.trace").splitlines() if line]
    seeds += ["RAX=0x1,Rip=0x2", " rax = 0x5 ,mw=0x10:00", "eflags=0x246,rflags=0x2", "mR=0x1:02"]
    # lines longer than SPLIT_WINDOW are split a field at a time: both paths are compared
    long_seeds = [",".join(["rax=0x1", "mw=0x10:00", "rip=0x2", "bogus", ""] * 2000),
                  ",".join([" RAX = 0x5 ", "mR=0x20:0102", ",", "zz=0xGG", "eflags=0x246"] * 1500)]
    assert all(len(seed) > SPLIT_WINDOW for seed in long_seeds)
    seeds += long_seeds
    for _ in range(ITERATIONS):
        line = mutate_text(rng, rng.choice(seeds)).strip()
        fast_registers, fast_accesses, fast_bad = builder._tokenize(line)
        registers, accesses, bad = parse_line(line)
        assert fast_accesses == accesses, line
        assert fast_bad == bad, line
        expected = []
        for name, value in registers:
            index = builder.index_of.get(X86_64.canonical(name), builder.index_of.get(name))
            expected.append((index, value))
        assert [(index, value) for index, value in fast_registers] == expected, line


PADDING = " \t\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0"
"""Characters ``str.strip`` removes around a field's name."""


def test_whitespace_padded_names_agree_with_the_reference_parser():
    """Padded names read alike on both paths, and only short spellings are remembered."""
    rng = random.Random(1007)
    builder = indexer._Builder(CacheWriter(io.BytesIO()), IndexOptions(architecture="x86_64"))
    names = ["rax", "RAX", "rbx", "Rip", "eflags", "r15", "q1", "mr", "mw"]

    def padding() -> str:
        return "".join(rng.choice(PADDING) for _ in range(rng.choice((0, 1, 3, 40, 300))))

    for _ in range(ITERATIONS):
        fields = []
        for _ in range(rng.randint(1, 8)):
            name = rng.choice(names)
            if name in ("mr", "mw"):
                value = f"{rng.randrange(1 << 32):#x}:{rng.randbytes(rng.randint(1, 8)).hex()}"
            elif rng.random() < 0.05:
                value = "0xGG"
            else:
                value = f"{rng.getrandbits(64):#x}"
            fields.append(f"{padding()}{name}{padding()}={value}")
        line = ",".join(fields).strip()
        fast_registers, fast_accesses, fast_bad = builder._tokenize(line)
        registers, accesses, bad = parse_line(line)
        assert fast_accesses == accesses, line
        assert fast_bad == bad, line
        assert len(fast_registers) == len(registers), line
        expected = []
        for name, value in registers:
            index = builder.index_of.get(X86_64.canonical(name), builder.index_of.get(name))
            expected.append((index, value))
        assert fast_registers == expected, line
    assert max(len(key) for key in builder.index_of) <= MAX_SPELLING_LENGTH


def test_indexing_damaged_traces():
    rng = random.Random(1003)
    texts = [fixture_text(name) for name in ("x86_frame.trace", "x64_wtf.trace", "arm_thumb.trace", "aarch64_frida.trace")]
    texts.append(tracegen.generate("x86", 40, 3).text)
    for iteration in range(ITERATIONS):
        text = mutate_text(rng, rng.choice(texts))
        options = IndexOptions(segment_steps=rng.choice((1, 2, 5, 4096)), detect_lines=rng.choice((1, 4, 64)))
        sink = io.BytesIO()
        try:
            index_trace(TraceSource(io.BytesIO(text.encode("utf-8", "surrogatepass")), "f"), sink, options)
        except ParseError:
            continue
        db = TraceDB.from_file(sink)
        for step in {0, db.step_count - 1, rng.randrange(db.step_count)}:
            db.registers(step)
            db.accesses(step)
            db.memory(step, rng.choice((0x19FF60, 0x14FF00, 0x20000, 0)), 32)
        address = rng.choice((0x401000, 0x140001010, 0x19FF6C, 0x2000))
        db.next_access(address, rng.randrange(-1, db.step_count), 3, rng.randint(1, 16))
        db.prev_access(address, rng.randrange(0, db.step_count + 1), 3)
        db.next_execution(address, -1)
        db.prev_execution(address, db.step_count)


def test_reading_damaged_caches():
    rng = random.Random(1004)
    caches = [
        cache_bytes(fixture_text("x86_frame.trace"), segment_steps=4),
        cache_bytes(fixture_text("x64_wtf.trace"), segment_steps=3),
        cache_bytes(tracegen.generate("aarch64", 60, 2).text, segment_steps=16),
    ]
    opened = 0
    for _ in range(ITERATIONS):
        data = mutate_bytes(rng, rng.choice(caches))
        try:
            db = TraceDB.from_file(io.BytesIO(data))
        except CacheError:
            continue
        opened += 1
        try:
            for step in (0, db.step_count - 1, rng.randrange(db.step_count)):
                db.registers(step)
                db.accesses(step)
                db.memory(step, 0x19FF60, 16)
            db.next_access(0x19FF6C, -1)
            db.prev_access(0x19FF6C, db.step_count)
            db.next_execution(0x401000, -1)
            db.execution_density(0x401000, 8)
            db.access_density(0x19FF6C, 4, 3, 8)
            db.sample(2)
        except CacheError:
            pass
    assert opened  # some mutations land in unused bytes and still open


def test_indexing_damaged_containers():
    """Byte-level damage to the gzip and UTF-16 containers ends in a cache or a ParseError, nothing else."""
    rng = random.Random(1006)
    texts = [fixture_text(name) for name in ("x86_frame.trace", "x64_wtf.trace", "arm_thumb.trace", "aarch64_frida.trace")]
    containers = (
        lambda text: gzip.compress(text.encode("utf-8")),
        lambda text: text.encode("utf-16"),  # with a byte-order mark
        lambda text: gzip.compress(text.encode("utf-16")),
    )
    built = 0
    for _ in range(ITERATIONS):
        data = mutate_bytes(rng, rng.choice(containers)(rng.choice(texts)))
        sink = io.BytesIO()
        try:
            index_trace(TraceSource(io.BytesIO(data), "f"), sink)
        except ParseError:
            continue
        built += 1
        db = TraceDB.from_file(sink)
        db.registers(db.step_count - 1)
        db.next_execution(0x401000, -1)
    assert built  # damage in unused bytes (or in the data of one line) still gives a trace


def test_the_gzip_reader_agrees_with_the_standard_library():
    """Damaged gzip files: the streaming reader gives the same bytes as ``gzip.decompress`` or a ParseError."""
    rng = random.Random(1008)
    texts = [fixture_text(name).encode("utf-8") for name in ("x86_frame.trace", "x64_wtf.trace", "aarch64_frida.trace")]

    def container(data: bytes) -> bytes:
        choice = rng.randrange(4)
        if choice == 0:
            return gzip.compress(data, rng.choice((1, 6, 9)))
        if choice == 1:  # several members, some empty, with padding between them
            cut = rng.randrange(len(data) + 1)
            return gzip.compress(data[:cut]) + gzip.compress(b"") + bytes(rng.randrange(8)) + gzip.compress(data[cut:])
        if choice == 2:  # a file name and a comment in the header
            raw = bytearray(gzip.compress(data))
            raw[3] |= 8 | 16
            return bytes(raw[:10]) + b"run.trace\x00a comment\x00" + bytes(raw[10:])
        return gzip.compress(data) + bytes(rng.randrange(1, 40))

    agreed = 0
    for _ in range(ITERATIONS):
        data = container(rng.choice(texts))
        if rng.random() < 0.6:
            data = mutate_bytes(rng, data)
        try:
            expected = gzip.decompress(data)
        except (OSError, EOFError, zlib.error):
            expected = None
        try:
            mine = io.BufferedReader(_GzipReader(io.BytesIO(data))).read()
        except ParseError:
            mine = None
        assert mine == expected  # the same bytes, or both refuse the file
        agreed += expected is not None
        try:
            with TraceSource(io.BytesIO(data), "f") as source:
                list(source.lines())
        except ParseError:
            pass
    assert agreed > ITERATIONS // 10


def _toc_text(raw: bytes) -> tuple:
    _, offset, length, _ = struct.unpack("<8sQII", raw[-24:])
    return zlib.decompress(raw[offset:offset + length]).decode("utf-8"), offset


def _with_toc_text(raw: bytes, offset: int, text: str) -> bytes:
    packed = zlib.compress(text.encode("utf-8", "surrogatepass"))
    return raw[:offset] + packed + struct.pack("<8sQII", b"TRRTOC01", offset, len(packed), zlib.crc32(packed))


def test_reading_caches_with_damaged_tables_of_contents():
    """The JSON of a table of contents, damaged with a valid checksum: the reader raises only CacheError."""
    rng = random.Random(1007)
    caches = [
        cache_bytes(fixture_text("x86_frame.trace"), segment_steps=4),
        cache_bytes(tracegen.generate("aarch64", 60, 2).text, segment_steps=16),
    ]
    tocs = [(raw,) + _toc_text(raw) for raw in caches]
    opened = 0
    for _ in range(ITERATIONS):
        raw, text, offset = rng.choice(tocs)
        data = _with_toc_text(raw, offset, mutate_text(rng, text))
        try:
            db = TraceDB.from_file(io.BytesIO(data))
        except CacheError:
            continue
        opened += 1
        try:
            for step in (0, db.step_count - 1):
                db.registers(step)
                db.accesses(step)
                db.memory(step, 0x19FF60, 16)
            db.next_access(0x19FF6C, -1)
            db.prev_execution(0x401000, db.step_count)
        except CacheError:
            pass
    assert opened  # changes to unchecked text (a file name, a warning) still open


def test_decoding_damaged_segments():
    rng = random.Random(1005)
    builder = SegmentBuilder(0, [1, 2, 3], 0b11)
    for offset in range(40):
        builder.pcs.append(0x1000 + offset * 4)
        builder.masks.append(0b100 | (offset & 1))
        if offset & 1:
            builder.values.append(offset)
        if offset % 5 == 0:
            builder.add_access(offset, 1 + offset % 3, 0x2000 + offset, bytes([offset]) * (1 + offset % 7))
    raw = builder.encode(3)
    for _ in range(ITERATIONS):
        data = mutate_bytes(rng, raw)
        try:
            segment = decode_segment(data, 0, 0, 40, 3, 2)
        except CacheError:
            continue
        for offset in (0, 39, rng.randrange(40)):
            segment.registers_at(offset, [1, 2, 3], 0b11)
            segment.access_range(offset)
        segment.pc_offsets(0x1000)
        segment.accesses_on_page(2)
