"""Pure-Python core of Tenet Trace Explorer (standard library only, no Binary Ninja imports).

The core never opens, creates or removes a file by name: it reads and writes the file
objects it is handed.  ``trace_replay.files`` (outside the core) opens trace and cache
files for the plugin and for scripts.

Modules:

``parser``     the Tenet trace line format (register and memory fields); a damaged field is skipped, not its line
``source``     reading trace text (plain, gzip, UTF-8 or UTF-16) one line at a time
``arch``       register tables for x86, x86-64, ARM and AArch64, and their detection
``indexer``    one streaming pass from trace text to a cache
``segment``    segments of consecutive steps: encoding, decoding and lookups
``pageindex``  the sorted page index of executions and memory accesses
``store``      the cache container (zlib-compressed arrays, table of contents, trailer)
``tracedb``    queries: state at a step, memory, previous/next execution and access
``loader``     whether an existing cache still fits its trace
``rebase``     mapping trace addresses onto the binary (slide inference)
``calls``      stepping over calls, forwards and backwards
``session``    the explored trace: position, mapping, bookmarks, and view models
``bookmarks``  named steps
``model``      query results
``textfmt``    text formatting and address parsing
``errors``     the exceptions raised on purpose
"""
