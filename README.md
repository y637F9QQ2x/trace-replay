# Tenet Trace Explorer

Explore execution traces in [Tenet](https://github.com/gaasedelen/tenet)'s text format
inside Binary Ninja: scrub a timeline of the whole run, see the registers and memory at
any instruction, and jump to the previous or next read or write of any address.

A Tenet trace is a text file with one line per executed instruction: the registers the
instruction changed, then the memory it touched.

```
eax=0x0,ebx=0x7ffd8000,ecx=0x0,edx=0x0,ebp=0x19ff80,esp=0x19ff74,esi=0x0,edi=0x0,eip=0x401000
esp=0x19ff70,eip=0x401001,mw=0x19ff70:80ff1900
ebp=0x19ff70,eip=0x401003
eax=0x3e8,eip=0x401012,mr=0x404000:e8030000
```

Tenet's own Pin and QEMU tracers write this format, and so do
[what the fuzz (wtf)](https://github.com/0vercl0k/wtf) (`--trace-type=tenet`), a
PANDA-based tracer listed in Tenet's tracer documentation, and simple scripts for other
emulators and instrumentation frameworks. Tenet Trace Explorer loads such a trace
against the binary open in Binary Ninja.

The original Frida tracer of [Frinet](https://github.com/synacktiv/frinet) (its `legacy`
branch; the current Frinet writes its own binary format, which is not read here) places
the program counter differently, so its traces load one step off (see Limitations).

## Relation to Tenet

[Tenet](https://github.com/gaasedelen/tenet), by Markus Gaasedelen, is an IDA Pro plugin
and the reference for exploring these traces. Binary Ninja users have asked for something
similar: the Binary Ninja
[plugin wish list](https://github.com/Vector35/binaryninja-api/discussions/626) (#626)
lists "Tenet support for BN", and an initial port has been proposed to Tenet itself in
[gaasedelen/tenet pull request #20](https://github.com/gaasedelen/tenet/pull/20).
Tenet Trace Explorer is independent of Tenet and covers only part of what Tenet offers.
It reads the documented trace format with its own code and does not use, replace or
speak for Tenet.

## Installation

Clone or copy this repository into your Binary Ninja user plugins folder
(**Plugins > Open Plugin Folder...**) and restart Binary Ninja:

```
git clone https://github.com/y637F9QQ2x/trace-replay
```

The folder name does not matter. There are no dependencies beyond the Python standard
library and Binary Ninja's Python 3 (3.10 or newer); Binary Ninja build 10601 or newer
is required.

## Quick start

1. Open the binary the trace was recorded from.
2. Run **Plugins > Tenet Trace Explorer > Load Trace...** (or press **Load...** in the
   **Tenet Trace** sidebar) and choose the trace. It is indexed in a background task
   (with progress and a cancel button in the status bar). By default the index is cached
   next to the trace (`trace_replay.cacheLocation`), so loading the same trace again
   reuses it instead of reading the text again.
3. The view jumps to the first instruction and highlights it. Click or drag in the
   timeline, use the buttons or the commands below to move through the trace.

## The sidebar

Open it from the sidebar icon (a small bar chart) on the right. It follows the view
that is shown, so every open binary keeps its own trace.

| Part | What it shows and does |
| --- | --- |
| Timeline | The whole trace from left to right. Darker stretches run code outside the binary (libraries, the kernel). Blue marks the runs of the instruction under the cursor in the disassembly, red and green the writes and reads of the selected memory, yellow the bookmarks, orange the current step. Click or drag to move; the mouse wheel steps one instruction. |
| Buttons | Step back over a return, step back, step forward, step over a call, previous and next run of the instruction under the cursor (or of the current one), and bookmark the step. |
| Step | The current step number; type one and press Enter to go there. |
| Registers | The state before the current instruction runs; values changed by the previous instruction are red. Double-click a value to show that address in the memory view. |
| Memory | 256 bytes as the trace shows them at the current step. Green bytes are read by the current instruction, red ones are written (the new value is in the tooltip), grey ones are known only from a later read, and `??` means the trace has not shown that byte yet. Type an address (a number, a register name such as `rsp`, or a symbol of the binary) and press Enter, or click a byte to select it; the two Access buttons after the list then go to the previous or next read, write or either (chosen in the list) of the selected byte. |
| Status line | The step, the program counter (and where it lies in the binary), and what the current instruction reads and writes. |

## Commands

All commands are under **Plugins > Tenet Trace Explorer**, in the command palette and
in the right-click menu, and can be bound to keys under Edit > Preferences > Keybindings.

| Command | What it does |
| --- | --- |
| Load Trace... | Loads a trace (plain text or gzip-compressed) for this binary in the background and opens it in the sidebar. |
| Reload Last Trace | Shows the path of the trace this database used last time and loads it again once you confirm. Only a local absolute path is reloaded (a drive path such as `C:\traces\run.log` on Windows, a path from `/` elsewhere): a network, device or relative path saved in the database (`\\host\share\...`, `\??\UNC\host\share\...`) is refused before anything is opened; open such a trace with Load Trace... |
| Close Trace | Closes the trace of this binary and removes the highlight. |
| Trace Summary | Reports the architecture, step and access counts, the mapping onto the binary, the most executed pages, the bookmarks and any lines that could not be read. |
| Go to Step... | Moves to a step number. |
| Step Forward / Step Backward | Moves one instruction. |
| Step Over | On a call, moves to where it returns; otherwise one instruction forward. |
| Step Over Backward | Right after a return, moves back to the call it returned from; otherwise one instruction back. |
| Skip to Binary Code | Moves forward to the next instruction that belongs to the binary, skipping library code. |
| Skip Back to Binary Code | Moves back to the previous instruction that belongs to the binary, skipping library code. |
| Next Execution Here / Previous Execution Here | Moves to the next or previous time the instruction at the cursor runs. |
| Next Access to Address... / Previous Access to Address... | Asks for an address, a size (1 to 65,536 bytes) and the kind of access (read or write, write, read) and moves to the next or previous instruction that accesses it. |
| Set Trace Base... | Says where the binary was loaded in the traced process (the address of its first byte at run time). |
| Infer Trace Base | Works the load address out again from the trace (see below). |
| Toggle Bookmark | Bookmarks the current step, or removes its bookmark. |
| Next Bookmark / Previous Bookmark | Moves to the next or previous bookmark. |

Navigation that finds nothing (an address never written again, an instruction that
does not run again) says so and leaves the position unchanged. The searches behind Step
Over, Step Over Backward, Skip to Binary Code, Skip Back to Binary Code, the execution
and access commands (and the sidebar's buttons for them) and Infer Trace Base run as
background tasks that can be cancelled from the status bar; the trace moves when the
search is done, unless it was moved meanwhile.

## Steps, registers and memory

A *step* is one line of the trace: step *t* is the moment before the instruction at the
program counter of line *t* runs. The registers shown at step *t* are the values on that
line and before it. The memory accesses written on line *t + 1* were made by the
instruction of step *t* (the tracer logs them when the next instruction starts), so
they belong to step *t*: **Next Access to Address...** stops on the instruction that
reads or writes, and stepping once more shows the new value. This is how Tenet's Pin
tracer and wtf write their traces: each line holds the address of the next instruction
and what the previous one did.

The trace only records memory that instructions touched, and the bytes it logs are the
content after the instruction ran. So at step *t* a byte is:

* **known** when an earlier instruction read or wrote it (its last logged value), or the
  current instruction reads it without writing it;
* **known from a later read** (grey) when the next instruction to touch it only reads it:
  the value is assumed unchanged since step *t*, which holds unless something outside the
  traced thread (the kernel filling a buffer, another thread) wrote it in between;
* **unknown** (`??`) otherwise, including the old value of a byte the current
  instruction writes.

When one instruction both reads and writes a byte (`add [mem], eax`, logged as an `mr`
and an `mw` of the same address), the memory after it holds the written value, whatever
the order of the two fields on the line: the format leaves the order of fields open.

Traces from some tracers put memory on their first line (before any instruction ran);
those bytes are read as known at step 0.

## Mapping the trace onto the binary

Traces record run-time addresses. When the program ran at another base than the one
the binary is analysed at (address space layout randomisation, a position-independent
executable at `0x5555...`), every address of the main module is off by the same amount.
On the first load the extension finds that offset: it tries the page-aligned offsets
that put the executed code inside the binary's executable segments and checks each
against the binary with instruction lengths taken from the trace (two consecutive
program counters 1 to 15 bytes apart give the length of the first instruction), keeping
the offset whose lengths match. An offset is accepted when it puts at least a quarter of
the executed code inside the binary and at least three quarters of the checked
instruction lengths match (with no length to check, only offset 0 with at least half of
the code inside the binary). Otherwise trace addresses are taken as they are and the
log says that the load address was not inferred; **Set Trace Base...** then sets it by
hand.

Code outside the binary (shared libraries, the kernel) has no counterpart in the view:
the view does not move while the trace runs there, and the timeline shades it. The
memory view and the address prompts use trace (run-time) addresses; a symbol of the
binary typed into them is converted to its run-time address. A name that is also a hex
number (`add`, `_add`, `face`) is read as the binary's symbol when it has one; write
`0x` in front for the number.

The offset and the bookmarks are saved in the database, per trace, and restored when the
same trace is loaded again (an offset that cannot be read is worked out again instead).
At most 32 traces are kept per database (the least recently used go first), each with at
most 10,000 bookmarks whose notes hold up to 500 characters. Saved state larger than
these limits can produce (about 1.9 GB) did not come from this extension; it is left in
the database unread and unchanged.

## Large traces

Traces are often gigabytes of text. The trace is read in one streaming pass and never
held in memory: every 4,096 steps (fewer when they carry a lot of memory data) form a
*segment*, which is compressed and written to the cache file at once, together with a
checkpoint of the full register state at its first step. What stays in memory is a few
hundred bytes per segment (its table entry and register checkpoint) and a few dozen per
4 KiB page each segment touches, for the sorted page index of executions and memory
accesses. Reading the trace back:

* the state at any step is a binary search for its segment, then at most 63 register
  changes replayed from a snapshot;
* previous/next access and execution searches look up the page in the sorted index (with
  a bit per 64-byte line), then check only the segments that touch that line;
* only the segments being looked at are decompressed; recently used ones are kept, up to
  about 64 MB.

On a desktop machine (Python 3.14, Windows), a synthetic x86-64 trace of 20 million
lines (931 MB, short lines with a memory access on about every second line) indexed in
about a minute (57 to 71 seconds over two runs, 280,000 to 350,000 lines per second);
the cache was 326 MB, about a third of the text; reopening it took 13 to 17 ms; the
state at a step, a 256-byte memory window, or a previous/next access or execution
lookup took about 2 ms (median; 5 ms at the 90th percentile). Peak traced Python memory
while indexing 3 million lines stayed under 2 MB (`TRACE_REPLAY_PERF=1` runs that
benchmark). Traces with long lines and many large memory accesses index more slowly.

Damaged or hostile input has hard limits. Lines over 64 MiB are skipped, and at most
65,536 fields of a line are read (the rest is skipped and counted), or 262,144 counting
empty ones; a long line is split one field at a time. A gzip file is read a piece at a
time (so loading it can be cancelled anywhere), with header fields of at most 64 KiB and
at most 1,024 empty members in a row. Register names beyond the 64 kept are not
remembered, at most 16,384 fields or 8 MiB of memory data are held while the
architecture is being detected, and a segment is closed by its encoded size (register
changes and access records included), not only by its step count. The page index costs
a few dozen bytes per (segment, page) pair while reading and about a hundred more per
distinct page at the end, so a trace that touches more than 16,777,216 (segment, page)
pairs is refused with an error instead of running out of memory.

A cache file is checked before anything in it is decompressed: its table of contents may
hold at most 1 MiB, a segment at most 256 MiB and no more steps than the segment size it
was written with, each table at most 256 MiB and all the tables loaded on opening at
most 512 MiB together (a trace that would need more is refused while it is indexed). A
cache found beside a trace is compared with that trace from its table of contents alone,
before any table is decompressed, and one that does not fit, is damaged or does not fit
in memory is replaced by indexing the trace again.

## Trace format details

* Fields are separated by commas; empty fields (which wtf writes when the program counter
  did not change) are ignored. Register names are case-insensitive; values are hex,
  with or without `0x`, at most 64 bits.
* `mr=`, `mw=` and `mrw=` give a hex address, a colon and the bytes as hex digit pairs
  (upper or lower case).
* A line with no readable field is skipped and counted, while a damaged field is dropped
  and the rest of its line is still read. Accesses over 1 MiB are skipped too (the line and
  field limits are under [Large traces](#large-traces)). The **Trace Summary** lists the
  first problems with their line numbers.
* Plain text (ASCII or UTF-8, with or without a byte-order mark), UTF-16 with a
  byte-order mark, and gzip-compressed files are read.
* Register sets: x86 (`eax` ... `eip`), x86-64 (`rax` ... `r15`, `rip`), ARM (`r0` ...
  `r12`, `sp`, `lr`, `pc`; `r13`-`r15`, `sb`, `sl`, `fp`, `ip` accepted) and AArch64
  (`x0` ... `x28`, `fp`, `lr`, `sp`, `pc`; `x29` and `x30` accepted). The set is detected
  from the register names; other registers in the trace (flags, segment registers) are
  shown after the table, up to 64 registers. A trace for another architecture is read
  when it names its program counter `pc`, `rip`, `eip` or `ip`; its first 64 register
  names are kept (always including the program counter and stack pointer) and the rest
  are skipped and counted.
* The order of the fields on a line does not matter, except that a register given twice,
  or a byte written twice by one instruction, keeps its last value.

## Settings

| Setting | Title | Default | Effect |
| --- | --- | --- | --- |
| `trace_replay.cacheLocation` | Trace Cache Location | Next to the trace | Where the index of a trace is kept: next to the trace as `<trace>.trcache`, in the Binary Ninja user folder (`trace_replay_cache`), or nowhere (a temporary file, indexed again on every load). When the cache cannot be written (a read-only folder), the trace is indexed into a temporary file and the log says so. |
| `trace_replay.architecture` | Trace Architecture | Automatic | The register set: detected from the register names, or forced to x86, x86_64, arm or aarch64. |
| `trace_replay.followView` | Follow the Current Instruction | on | Moves the view to the current instruction whenever the trace position changes. |
| `trace_replay.highlightInstruction` | Highlight the Current Instruction | on | Highlights the current instruction (an automatic highlight, not saved as a user change). |
| `trace_replay.autoRebase` | Infer the Load Address | on | Works the load offset out on the first load of a trace. |

## Scripting

The core is plain Python 3.10+ with no dependencies. With this repository's folder on
`sys.path` (outside Binary Ninja, for batch work on traces), `trace_replay.files` opens a
trace through its cache:

```python
from trace_replay.files import load_trace
from trace_replay.core.parser import WRITE

db, reused = load_trace("run.trace", "run.trace.trcache")
print(db.arch.title, db.step_count)
state = db.registers(1000)                        # the state before step 1000 runs
print(hex(state.pc), state.value("rsp"), state.changed_names())
print(db.accesses(1000))                          # what the instruction of step 1000 reads and writes
step = db.next_access(0x7FFE0010, 1000, WRITE, 8) # the next write of those 8 bytes, or None
if step is not None:
    memory = db.memory(step, 0x7FFE0000, 64)      # the bytes, and which of them are known
print(db.next_execution(0x401000, 1000))
db.close()
```

Inside Binary Ninja the extension is imported under the name of its folder, so in the
Python console the loaded trace of the current view is reached through `sys.modules`:

```python
import sys
adapter = next(m for n, m in sys.modules.items() if n.endswith(".trace_replay.bn_adapter"))
session = adapter.CONTROLLER.session(bv)          # a TraceSession, or None
session.seek(1234); print(session.status())
```

A `TraceSession` offers `seek`, `step_forward`, `step_over_forward`, `go_to_execution`,
`go_to_access`, `register_rows`, `memory_rows`, `timeline` and more; its `db` is the
`TraceDB` used above.

## Limitations

* Memory is only what the trace shows: bytes no instruction touched are unknown, and
  writes made outside the traced thread (system calls filling buffers, other threads,
  devices) are invisible, as in any trace.
* The sidebar's memory view looks for the last access of each byte in at most 64
  segments back (about 262,000 steps with the default segment size), and as far ahead
  for a later read; a byte touched only further away shows `??`, and the status line
  says when that limit was reached. `TraceDB.memory` and `TraceSession.memory_rows` in
  scripts look 512 segments each way by default (a `budget` argument changes it).
  The bytes each segment touches are remembered after the first look, so a repeated
  view of the same memory does not decode those segments again.
* A next/previous execution or access search that finds nothing (an instruction that
  never runs again, a byte never touched again) decodes every segment that touches that
  64-byte line, which can take seconds on a large trace with busy code or data next to
  it; it runs as a cancellable background task.
* Skip to Binary Code and Skip Back to Binary Code search at most 4,096 segments (about
  16.7 million steps with the default segment size); when no instruction of the binary
  turns up within them, the command says that the search stopped there.
* Call-level navigation recognises calls from their effects (a pushed return address on
  x86/x86-64, a new link register value on ARM/AArch64) and returns by the stack pointer
  coming back (on x86/x86-64 up to 65,535 bytes higher, for a callee that pops its
  arguments with `ret N`; stepping back over such a return needs the trace to log the
  return address the `ret` read); unusual control flow (exceptions, `longjmp`, tail calls
  into code that never returns) falls back to single steps.
* Traces from the original Frida tracer of Frinet (its `legacy` branch) put each
  instruction's own address on the line together with that instruction's results, where
  Tenet's Pin tracer and wtf put the address of the *next* instruction (see
  [Steps, registers and memory](#steps-registers-and-memory)). They load, but this
  extension does not adjust for that convention, so their registers and memory accesses
  show up one step off.
* One trace per binary view, one thread per trace; the `.tt` files Tenet's IDA plugin
  writes are not read (load the text trace instead).
* For traces longer than 32,768 steps the timeline shades library code per segment of
  4,096 steps rather than per step; run markers for an instruction that runs in more than
  8 segments (and access markers for memory touched in more than 8) are drawn per
  segment, since the sidebar redraws them on every step.

## Prior art

This extension builds on the work below, with sincere thanks to the people behind it.

* [Tenet](https://github.com/gaasedelen/tenet) (gaasedelen/tenet, MIT), by Markus
  Gaasedelen, created this trace format, its tracers and the way of exploring a trace
  (timeline, registers, memory, previous and next access) that this extension follows in
  a small way. Tenet remains the reference tool for exploring such traces (in IDA Pro),
  and its tracer documentation (`tracers/README.md`) is the specification read here.
* [what the fuzz (wtf)](https://github.com/0vercl0k/wtf) (0vercl0k/wtf, MIT), by Axel
  Souchet, writes Tenet traces with `--trace-type=tenet`, and the PANDA-based tracer
  contributed by Andrew Fasano (listed in Tenet's tracer documentation) records them too.
* [Frinet](https://github.com/synacktiv/frinet) (synacktiv/frinet, MIT), by Synacktiv,
  began as a fork of Tenet; the Frida tracer on its `legacy` branch writes the same text
  format.
* [binja_traceflow](https://github.com/redthing1/binja_traceflow) (redthing1/binja_traceflow,
  no license stated), a trace replay plugin for Binary Ninja for stepping through a
  binary's control flow, and [binja_rewind](https://github.com/redthing1/binja_rewind)
  (redthing1/binja_rewind, no license stated), which brings record-and-replay
  (time-travel) debugging to Binary Ninja with the w1tn3ss engine, are Binary Ninja
  projects in this area and well worth a look.
* Binary Ninja's own debugger, by Vector 35, replays WinDbg time-travel traces and rr
  recordings, which record far more than a Tenet trace.
* The test traces imitate the line syntax of Tenet's tracers, wtf and the legacy tracer
  of Frinet; all fixtures in `tests/fixtures` are hand-written synthetic data (see
  `tests/fixtures/PROVENANCE.md`).

No code from these projects is used; this implementation follows the public Tenet trace
format documentation. Tenet Trace Explorer is a modest, partial and independent helper:
it is not affiliated with or endorsed by the Tenet project, Markus Gaasedelen, Synacktiv,
Axel Souchet, redthing1 or Vector 35, and the name Tenet appears in it only to say which
trace format it reads. Any mistakes in it are its own.

## Development

The logic lives in `trace_replay/core/` and uses only the Python standard library: the
line format (`parser`), reading trace text (`source`), register tables (`arch`), the
streaming indexer and its segments and page index (`indexer`, `segment`, `pageindex`),
the cache container (`store`), queries (`tracedb`), cache reuse (`loader`), rebasing
(`rebase`), call-level navigation (`calls`) and the session the views are built from
(`session`). The core reads and writes only the file objects it is handed;
`trace_replay/files.py` opens trace and cache files and writes new caches (it deletes
only the unfinished `.partial` cache file it has just created: when indexing fails or is
cancelled, and on Windows, when the finished file cannot replace a cache that is still
open, it is used from that file and the system deletes it once the trace is closed).
`trace_replay/bn_adapter.py` translates between Binary Ninja and the core,
`trace_replay/plugin.py` registers the settings and commands, and
`trace_replay/sidebar.py` draws the sidebar (it is imported only when Binary Ninja runs
with its user interface).

```
python -m pytest tests/
python -m coverage run -m pytest tests/ && python -m coverage report
```

The tests run against fake `binaryninja`, `binaryninjaui` and `PySide6` modules in
`tests/fake_binaryninja/`. `tests/test_api_conformance.py` checks the fake's signatures
and enum values against the Python sources of an installed Binary Ninja (and the
sidebar's names against its native `binaryninjaui`), and `tests/test_qt_conformance.py`
checks every name of the fake PySide6 against PySide6's type stubs; both are skipped when
no installation is found, as on CI. Queries are compared with a brute-force model on
synthetic traces of all four architectures (`tests/tracegen.py`) and with the true
registers and memory of a simulated machine whose tracer writes the fields of each line
in random order (`tests/test_core_groundtruth.py`); the parsers and cache readers are
fuzzed with fixed seeds, hostile inputs are checked for bounded memory
(`tests/test_core_hostile.py`), and the core keeps over 90% line and branch coverage.

Tests that depend on the machine they run on are skipped unless asked for, so CI runs
only the self-contained ones:

| Variable | Effect |
| --- | --- |
| `TRACE_REPLAY_PERF=1` | Runs the multi-million-line indexing and query benchmark, and checks the wall-clock bound of the saved-state pruning test (`test_pruning_crafted_state_is_linear`); by default that test checks the work it does, not the time. |
| `TRACE_REPLAY_PERF_STEPS` | Number of lines for that benchmark (default 3,000,000). |
| `BN_API_PATH` | Directory containing the `binaryninja` package to check the fake API against (otherwise the usual install locations are searched). |
| `PYSIDE6_STUBS` | Directory of PySide6 type stubs to check the fake PySide6 against. |

## License

Third-party material: `.github/workflows/release.yml` is the release workflow of
[Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT), copied
unchanged as that file invites plugin authors to do. The test traces in `tests/fixtures`
are synthetic files written for this repository (`tests/fixtures/PROVENANCE.md`); no
third-party data is bundled.

MIT, see [LICENSE](LICENSE).
