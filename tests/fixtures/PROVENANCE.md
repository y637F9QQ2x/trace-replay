# Test fixtures: provenance

Every file in this folder was hand-written for this repository as synthetic test data.
None was recorded from a real program, produced by a tracer, or copied from another
project: the register values, addresses and memory bytes are invented, and each file
only follows the public line syntax of the Tenet trace format (`<reg>=<hex value>`,
`mr=` / `mw=` / `mrw=` `<hex address>:<hex bytes>`) as described in Tenet's tracer
documentation. No third-party data is included. The files are covered by this
repository's MIT license (see `LICENSE` at the repository root).

| File | What it imitates |
| --- | --- |
| `x86_frame.trace` | A small x86 function call with a stack frame, written in the line style of Tenet's Pin tracer (the program counter of the next instruction on each line). |
| `x64_wtf.trace` | An x86-64 sequence with a `rep stos`-like loop, in the style wtf's `--trace-type=tenet` output uses (empty fields where the program counter did not change). |
| `arm_thumb.trace` | A short ARM Thumb call and return using the link register. |
| `aarch64_frida.trace` | A short AArch64 call and return (the name refers to Frida-based tracers such as the legacy tracer of Frinet); it names `fp`/`lr` and also their `x29`/`x30` aliases. |
| `x86_damaged.trace` | Deliberately malformed lines (bad hex, missing values, stray text) for the error-handling tests. |

The larger traces the tests use are generated at test time by `tests/tracegen.py` (also
written for this repository) and are never stored.
