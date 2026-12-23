"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "trace_replay")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, name) for name in ("bn_adapter.py", "plugin.py", "sidebar.py")}
UI_FILES = {os.path.join(PACKAGE, "sidebar.py")}
"""The only module that imports binaryninjaui and PySide6; it is itself imported lazily."""
DELETE_ALLOWED = {(os.path.join(PACKAGE, "files.py"), "_remove_own_partial_file")}
"""The one file deletion: the unfinished cache file that ``files.build_cache_file`` created in the
same call (its only caller, checked in ``tests/test_files.py``)."""
DELETE_ON_CLOSE_ALLOWED = {(os.path.join(PACKAGE, "files.py"), "_open_deleted_on_close")}
"""The one delete-on-close open (Windows ``O_TEMPORARY``): the finished cache file that
``files.build_cache_file`` created in the same call (its only user, checked in ``tests/test_files.py``)."""
DELETE_ON_CLOSE_NAMES = {"O_TEMPORARY", "FILE_FLAG_DELETE_ON_CLOSE", "FILE_DELETE_ON_CLOSE"}


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    """``(level, module, imported names)`` of every import statement."""
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_the_required_layout_exists():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {
        "__init__.py",
        "trace_replay/__init__.py",
        "trace_replay/bn_adapter.py",
        "trace_replay/plugin.py",
        "trace_replay/sidebar.py",
        "trace_replay/files.py",
        "trace_replay/core/__init__.py",
        "trace_replay/core/errors.py",
        "trace_replay/core/parser.py",
        "trace_replay/core/source.py",
        "trace_replay/core/arch.py",
        "trace_replay/core/indexer.py",
        "trace_replay/core/segment.py",
        "trace_replay/core/pageindex.py",
        "trace_replay/core/store.py",
        "trace_replay/core/tracedb.py",
        "trace_replay/core/loader.py",
        "trace_replay/core/rebase.py",
        "trace_replay/core/calls.py",
        "trace_replay/core/session.py",
        "trace_replay/core/bookmarks.py",
        "trace_replay/core/model.py",
        "trace_replay/core/textfmt.py",
    } <= names
    tests = {_rel(path) for path in TEST_FILES}
    assert {
        "tests/conftest.py",
        "tests/fake_binaryninja/binaryninja/__init__.py",
        "tests/fake_binaryninja/binaryninjaui/__init__.py",
        "tests/fake_binaryninja/PySide6/QtWidgets.py",
        "tests/test_adapter.py",
        "tests/test_plugin.py",
        "tests/test_sidebar.py",
        "tests/test_manifest.py",
        "tests/test_registration.py",
        "tests/test_core_fuzz.py",
        "tests/test_files.py",
    } <= tests
    for module in ("parser", "source", "arch", "indexer", "segment", "pageindex", "store", "tracedb", "loader",
                   "rebase", "calls", "session", "bookmarks", "model", "textfmt", "errors"):
        assert f"tests/test_core_{module}.py" in tests, module
    fixtures = os.listdir(os.path.join(ROOT, "tests", "fixtures"))
    assert {"x86_frame.trace", "x64_wtf.trace", "arm_thumb.trace", "aarch64_frida.trace", "PROVENANCE.md"} <= set(
        fixtures)


def test_every_fixture_is_small_synthetic_and_documented():
    """Bundled test data: own synthetic files under 64 KiB, each listed in PROVENANCE.md with its licence."""
    folder = os.path.join(ROOT, "tests", "fixtures")
    with open(os.path.join(folder, "PROVENANCE.md"), encoding="utf-8") as handle:
        provenance = handle.read()
    flat = " ".join(provenance.split())
    assert "MIT" in flat and "hand-written" in flat and "No third-party" in flat
    names = sorted(name for name in os.listdir(folder) if name != "PROVENANCE.md")
    assert names, "no fixtures"
    for name in names:
        path = os.path.join(folder, name)
        assert os.path.isfile(path) and os.path.getsize(path) <= 64 * 1024, name
        assert f"`{name}`" in provenance, f"{name} is not listed in tests/fixtures/PROVENANCE.md"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top not in ("binaryninja", "binaryninjaui", "PySide6"), f"{_rel(path)} imports {top}"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports the non-stdlib module {module}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_never_mentions_binaryninja_imports(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "import binaryninja" not in source and "from binaryninja" not in source


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "trace_replay", f"{_rel(path)} imports its own package absolutely"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        elif top in ("binaryninjaui", "PySide6"):
            assert path in UI_FILES, f"{_rel(path)} must not import {top}"
        else:
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


def test_the_ui_module_is_imported_lazily():
    """Headless Binary Ninja raises on ``import binaryninjaui``: only a function may import the sidebar."""
    for path in PACKAGE_FILES:
        tree = _tree(path)
        top_level = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
        for node in top_level:
            for _, module, names in _imports(node):
                assert "sidebar" not in module.split(".") and "sidebar" not in names, f"{_rel(path)} imports the sidebar"
    plugin = _tree(os.path.join(PACKAGE, "plugin.py"))
    functions = [node for node in ast.walk(plugin) if isinstance(node, ast.FunctionDef)]
    assert any("sidebar" in names for function in functions for _, _, names in _imports(function))


def test_entry_point_has_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1
    assert first.module == "trace_replay.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {
    "subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc", "requests",
    "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio",
}
DANGEROUS_OS = {"system", "popen", "spawnl", "spawnv", "execv", "execve", "execl", "startfile", "fork", "remove",
                "unlink", "rmdir", "removedirs"}


def _functions_with_calls(tree: ast.AST):
    for function in [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                yield function.name, node


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_network_or_telemetry(path):
    tree = _tree(path)
    for level, module, _ in _imports(tree):
        assert level or module.split(".")[0] not in DANGEROUS_MODULES, f"{_rel(path)} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in DANGEROUS_CALLS, f"{_rel(path)}:{node.lineno} calls {func.id}"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "importlib":
                    assert func.attr != "import_module", f"{_rel(path)}:{node.lineno}"
                if func.attr in ("unlink", "rmtree"):
                    raise AssertionError(f"{_rel(path)}:{node.lineno} deletes files")
    for name, node in _functions_with_calls(tree):
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "os":
            if func.attr in DANGEROUS_OS:
                assert (path, name) in DELETE_ALLOWED, f"{_rel(path)}:{node.lineno} calls os.{func.attr}"


DANGEROUS_OS_EXTRA = {
    "spawnle", "spawnlp", "spawnlpe", "spawnve", "spawnvp", "spawnvpe", "execle", "execlp", "execlpe", "execvp",
    "execvpe", "posix_spawn", "posix_spawnp", "forkpty", "kill", "killpg", "abort", "rename", "renames", "replace",
    "truncate", "ftruncate", "symlink", "link", "chmod", "chown", "lchown",
}
"""More process, signal and file-changing functions of ``os``, checked however ``os`` is imported."""
OS_ALLOWED = DELETE_ALLOWED | {(os.path.join(PACKAGE, "files.py"), "build_cache_file", "replace")}
"""``(file, function)`` pairs (any of the functions above) or ``(file, function, name)`` triples allowed:
the deletion of the own partial file, and the rename of the finished cache file into place."""


OS_MODULES = frozenset({"os", "nt", "posix"})
"""``os`` and the platform modules it re-exports its functions from."""


def _dangerous_os_uses(tree: ast.AST) -> list:
    """``(line, function or None, name)`` of each use of a dangerous ``os`` function: ``os.<name>(...)``
    through any name ``os`` (or ``nt``/``posix``) is bound to (``import os as o``, ``import os.path``),
    ``getattr(os, "<name>")`` and ``from os import <name>`` (always reported: the imported name hides
    where it comes from)."""
    dangerous = DANGEROUS_OS | DANGEROUS_OS_EXTRA
    aliases = set()
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.partition(".")[0]
                if top not in OS_MODULES:
                    continue
                if alias.asname is None:  # ``import os.path`` binds ``os`` too
                    aliases.add(top)
                elif alias.name in OS_MODULES:  # ``import os.path as p`` binds the submodule only
                    aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module in OS_MODULES:
            found.extend((node.lineno, None, alias.name) for alias in node.names
                         if alias.name in dangerous or alias.name == "*")
    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    owner = {}
    for function in sorted(functions, key=lambda node: node.lineno):  # the innermost function wins
        for node in ast.walk(function):
            owner[id(node)] = function.name
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func, name = node.func, None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in aliases:
            name = func.attr
        elif (isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2
              and isinstance(node.args[0], ast.Name) and node.args[0].id in aliases
              and isinstance(node.args[1], ast.Constant)):
            name = node.args[1].value
        if name in dangerous:
            found.append((node.lineno, owner.get(id(node)), name))
    return found


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dangerous_os_calls_however_os_is_imported(path):
    for line, function, name in _dangerous_os_uses(_tree(path)):
        allowed = (path, function) in OS_ALLOWED and name in DANGEROUS_OS or (path, function, name) in OS_ALLOWED
        assert allowed, f"{_rel(path)}:{line} uses os.{name}"


def test_the_os_check_sees_aliases_from_imports_and_getattr():
    source = (
        "import os as o\n"
        "from os import system, path\n"
        "from os import kill as k\n"
        "o.posix_spawn('x', [], {})\n"
        "def f():\n"
        "    getattr(o, 'replace')('a', 'b')\n"
        "    o.path.join('a')\n"
        "    o.fstat(0)\n"
    )
    uses = sorted(_dangerous_os_uses(ast.parse(source)), key=lambda use: (use[0], use[2]))
    assert uses == [(2, None, "system"), (3, None, "kill"), (4, None, "posix_spawn"), (6, "f", "replace")]
    allowed = [use for use in _dangerous_os_uses(_tree(os.path.join(PACKAGE, "files.py"))) if use[2] == "replace"]
    assert [function for _, function, _ in allowed] == ["build_cache_file"]


def test_the_os_check_sees_submodule_imports_and_the_platform_modules():
    """``import os.path`` binds ``os``; ``nt`` and ``posix`` hold the same functions as ``os``."""
    source = (
        "import os.path\n"
        "import nt\n"
        "from posix import kill\n"
        "import os.path as p\n"
        "import nt as n\n"
        "os.kill(1, 2)\n"
        "nt.system('x')\n"
        "p.join('a')\n"
        "getattr(n, 'remove')('a')\n"
    )
    uses = sorted(_dangerous_os_uses(ast.parse(source)), key=lambda use: (use[0], use[2]))
    assert uses == [(3, None, "kill"), (6, None, "kill"), (7, None, "system"), (9, None, "remove")]


def _delete_on_close_uses(tree: ast.AST) -> set:
    """Line numbers of every use of a delete-on-close flag (attribute, name or string; ``hasattr`` only tests it)."""
    tests = {id(argument) for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "hasattr" for argument in node.args}
    found = set()
    for node in ast.walk(tree):
        if id(node) in tests:
            continue
        if isinstance(node, ast.Attribute) and node.attr in DELETE_ON_CLOSE_NAMES:
            found.add(node.lineno)
        elif isinstance(node, ast.Name) and node.id in DELETE_ON_CLOSE_NAMES:
            found.add(node.lineno)
        elif isinstance(node, ast.Constant) and node.value in DELETE_ON_CLOSE_NAMES:
            found.add(node.lineno)
    return found


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_delete_on_close_opens_only_in_the_allowed_function(path):
    """The system's delete-on-close is a file deletion too: only the allow-listed function may ask for it."""
    tree = _tree(path)
    allowed = set()
    for function in [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]:
        if (path, function.name) in DELETE_ON_CLOSE_ALLOWED:
            allowed |= _delete_on_close_uses(function)
    stray = _delete_on_close_uses(tree) - allowed
    assert not stray, f"{_rel(path)}:{sorted(stray)} opens a file to be deleted on close"
    if (path, "_open_deleted_on_close") in DELETE_ON_CLOSE_ALLOWED:
        assert allowed, "the allow-listed delete-on-close function no longer uses O_TEMPORARY: update the list"


FILE_SYSTEM_MODULES = {"os", "tempfile", "shutil", "pathlib", "glob", "fileinput", "mmap", "filecmp", "ntpath",
                       "posixpath"}
FILE_OPENERS = {("io", "open"), ("io", "FileIO"), ("gzip", "open"), ("bz2", "open"), ("lzma", "open"),
                ("codecs", "open"), ("zipfile", "ZipFile"), ("tarfile", "open")}


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    """The core reads and writes only the file objects it is handed; trace_replay/files.py opens files by name."""
    tree = _tree(path)
    for level, module, _ in _imports(tree):
        assert level or module.split(".")[0] not in FILE_SYSTEM_MODULES, f"{_rel(path)} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                assert (func.value.id, func.attr) not in FILE_OPENERS, f"{_rel(path)}:{node.lineno} opens a file"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_module_level_mutable_state(path):
    """Module-level names in the core are bound once to immutable values (or functions/classes)."""
    tree = _tree(path)
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
            f"{_rel(path)}:{node.lineno} binds a mutable container at module level"
        )
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray", "defaultdict", "array"}, (
                f"{_rel(path)}:{node.lineno}")
        for target in targets:
            assert isinstance(target, ast.Name), f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global, ast.Nonlocal)), f"{_rel(path)}:{node.lineno} uses global state"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_raises_only_its_own_errors_or_argument_errors(path):
    allowed = {"TraceReplayError", "ParseError", "CacheError", "Cancelled", "TypeError", "ValueError"}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            assert name in allowed, f"{_rel(path)}:{node.lineno} raises {name}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_the_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        ast.parse(handle.read(), filename=path, feature_version=(3, 10))


NEWER_NAMES = {
    ("typing", "Self"), ("typing", "override"), ("typing", "Never"), ("typing", "LiteralString"),
    ("typing", "assert_never"), ("typing", "reveal_type"), ("typing", "TypeVarTuple"), ("typing", "Unpack"),
    ("typing", "TypeAliasType"), ("datetime", "UTC"), ("itertools", "batched"), ("enum", "StrEnum"),
    ("contextlib", "chdir"), ("hashlib", "file_digest"), ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_postpone_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__" and any(a.name == "annotations" for a in node.names)
        for node in tree.body
    ), f"{_rel(path)} lacks 'from __future__ import annotations'"


def test_text_files_are_utf8_lf_without_bom_or_control_characters():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml", ".yml", ".trace")) or name in (
                    "LICENSE", ".gitignore", ".gitattributes"):
                with open(os.path.join(directory, name), "rb") as handle:
                    raw = handle.read()
                assert not raw.startswith(b"\xef\xbb\xbf"), name
                assert b"\r" not in raw, f"{name} has CR line endings"
                text = raw.decode("utf-8")
                assert not any(ord(char) < 32 and char not in "\n\t" for char in text), f"{name} has control characters"


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated " + "with cl" + "aude", "anthro" + "pic")
"""Spelled in pieces so that this file does not match itself."""


def test_no_ai_attribution_in_sources():
    others = [os.path.join(ROOT, name) for name in ("README.md", "plugin.json", "pyproject.toml", "LICENSE")]
    for path in PACKAGE_FILES + TEST_FILES + others:
        with open(path, encoding="utf-8") as handle:
            lowered = handle.read().lower()
        for phrase in ATTRIBUTION_PHRASES:
            assert phrase not in lowered, f"{_rel(path)} mentions {phrase!r}"


def test_the_fake_apis_are_the_ones_under_test():
    import binaryninja
    import PySide6

    assert getattr(binaryninja, "FAKE", False) and getattr(PySide6, "FAKE", False)
    fakes = os.path.join(ROOT, "tests", "fake_binaryninja")
    assert os.path.abspath(binaryninja.__file__).startswith(fakes)
    assert os.path.abspath(PySide6.__file__).startswith(fakes)
