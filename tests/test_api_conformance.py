"""Compare the fake Binary Ninja API, and what the plugin uses of it, with the real API.

The real ``binaryninja`` package is never imported (it needs the licensed native core):
its Python sources are parsed with ``ast``.  ``binaryninjaui`` is a native module, so the
names the plugin uses are looked up in its binary.  The module is skipped when no
installation is found; set ``BN_API_PATH`` to the directory that contains the
``binaryninja`` package to check a specific installation.
"""

from __future__ import annotations

import ast
import inspect
import os
from typing import Dict, List, Optional

import binaryninja as fake
import pytest


def _candidates():
    configured = os.environ.get("BN_API_PATH")
    if configured:
        yield configured
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja", "python")
    yield os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Vector35", "BinaryNinja", "python")
    yield "/Applications/Binary Ninja.app/Contents/Resources/python"
    yield os.path.expanduser("~/binaryninja/python")
    yield "/opt/binaryninja/python"


def _find_api() -> Optional[str]:
    for base in _candidates():
        package = os.path.join(base, "binaryninja")
        if os.path.isfile(os.path.join(package, "binaryview.py")) and os.path.isfile(os.path.join(package, "enums.py")):
            return package
    return None


API = _find_api()
pytestmark = pytest.mark.skipif(API is None, reason="the Binary Ninja Python API sources were not found")

_TREES: Dict[str, ast.Module] = {}


def _module(name: str) -> ast.Module:
    if name not in _TREES:
        assert API is not None
        with open(os.path.join(API, name + ".py"), encoding="utf-8") as handle:
            _TREES[name] = ast.parse(handle.read())
    return _TREES[name]


def _definition(module: str, qualname: str) -> ast.AST:
    scope: List[ast.stmt] = _module(module).body
    node: Optional[ast.AST] = None
    for part in qualname.split("."):
        matches = [n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part]
        assert matches, f"{module}.{qualname} does not exist in the real API"
        node = matches[0]
        scope = node.body  # type: ignore[attr-defined]
    assert node is not None
    return node


def _real_parameters(module: str, qualname: str) -> List[str]:
    func = _definition(module, qualname)
    assert isinstance(func, ast.FunctionDef)
    args = func.args
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [arg.arg for arg in args.kwonlyargs]


def _fake_parameters(func) -> List[str]:
    names = [name for name in inspect.signature(func).parameters]
    return names[1:] if names and names[0] in ("self", "cls") else names


# (real module, qualified name, fake object): every API function the plugin calls.
FUNCTIONS = [
    ("plugin", "PluginCommand.register", fake.PluginCommand.register),
    ("plugin", "PluginCommand.register_for_address", fake.PluginCommand.register_for_address),
    ("plugin", "BackgroundTask.__init__", fake.BackgroundTask.__init__),
    ("plugin", "BackgroundTask.finish", fake.BackgroundTask.finish),
    ("plugin", "BackgroundTask.cancel", fake.BackgroundTask.cancel),
    ("plugin", "BackgroundTaskThread.__init__", fake.BackgroundTaskThread.__init__),
    ("plugin", "BackgroundTaskThread.run", fake.BackgroundTaskThread.run),
    ("plugin", "BackgroundTaskThread.start", fake.BackgroundTaskThread.start),
    ("settings", "Settings.__init__", fake.Settings.__init__),
    ("settings", "Settings.register_group", fake.Settings.register_group),
    ("settings", "Settings.register_setting", fake.Settings.register_setting),
    ("settings", "Settings.get_bool", fake.Settings.get_bool),
    ("settings", "Settings.get_string", fake.Settings.get_string),
    ("settings", "Settings.set_bool", fake.Settings.set_bool),
    ("settings", "Settings.set_string", fake.Settings.set_string),
    ("interaction", "get_open_filename_input", fake.get_open_filename_input),
    ("interaction", "get_int_input", fake.get_int_input),
    ("interaction", "get_text_line_input", fake.get_text_line_input),
    ("interaction", "get_form_input", fake.get_form_input),
    ("interaction", "show_message_box", fake.show_message_box),
    ("interaction", "show_markdown_report", fake.show_markdown_report),
    ("interaction", "TextLineField.__init__", fake.TextLineField.__init__),
    ("interaction", "IntegerField.__init__", fake.IntegerField.__init__),
    ("interaction", "ChoiceField.__init__", fake.ChoiceField.__init__),
    ("mainthread", "execute_on_main_thread", fake.execute_on_main_thread),
    ("mainthread", "execute_on_main_thread_and_wait", fake.execute_on_main_thread_and_wait),
    ("mainthread", "is_main_thread", fake.is_main_thread),
    ("log", "log_info", fake.log_info),
    ("log", "log_warn", fake.log_warn),
    ("log", "log_error", fake.log_error),
    ("__init__", "core_ui_enabled", fake.core_ui_enabled),
    ("__init__", "user_directory", fake.user_directory),
    ("binaryview", "BinaryView.navigate", fake.FakeBinaryView.navigate),
    ("binaryview", "BinaryView.get_functions_containing", fake.FakeBinaryView.get_functions_containing),
    ("binaryview", "BinaryView.get_instruction_length", fake.FakeBinaryView.get_instruction_length),
    ("binaryview", "BinaryView.parse_expression", fake.FakeBinaryView.parse_expression),
    ("binaryview", "BinaryView.get_symbols_by_name", fake.FakeBinaryView.get_symbols_by_name),
    ("binaryview", "BinaryView.store_metadata", fake.FakeBinaryView.store_metadata),
    ("binaryview", "BinaryView.query_metadata", fake.FakeBinaryView.query_metadata),
    ("binaryview", "BinaryView.remove_metadata", fake.FakeBinaryView.remove_metadata),
    ("function", "Function.set_auto_instr_highlight", fake.FakeFunction.set_auto_instr_highlight),
    ("function", "Function.get_instr_highlight", fake.FakeFunction.get_instr_highlight),
    ("architecture", "Architecture.get_associated_arch_by_address",
     fake.FakeArchitecture.get_associated_arch_by_address),
]


@pytest.mark.parametrize("module, qualname, fake_object", FUNCTIONS, ids=[qualname for _, qualname, _ in FUNCTIONS])
def test_fake_functions_match_real_parameters(module, qualname, fake_object):
    real = _real_parameters(module, qualname)
    mine = _fake_parameters(fake_object)
    assert mine == real[:len(mine)], f"{qualname}: fake {mine} vs real {real}"


# (real module, qualified name of a property): attributes the plugin reads.
PROPERTIES = [
    ("binaryview", "BinaryView.view"),
    ("binaryview", "BinaryView.view_type"),
    ("binaryview", "BinaryView.segments"),
    ("binaryview", "BinaryView.start"),
    ("binaryview", "BinaryView.end"),
    ("binaryview", "BinaryView.arch"),
    ("binaryview", "BinaryView.file"),
    ("binaryview", "Segment.executable"),
    ("binaryview", "Segment.start"),
    ("binaryview", "Segment.end"),
    ("filemetadata", "FileMetadata.session_id"),
    ("types", "CoreSymbol.address"),
    ("function", "Function.arch"),
    ("plugin", "BackgroundTask.progress"),
    ("plugin", "BackgroundTask.cancelled"),
]


@pytest.mark.parametrize("module, qualname", PROPERTIES, ids=[qualname for _, qualname in PROPERTIES])
def test_properties_exist(module, qualname):
    _definition(module, qualname)


def _enum_members(name: str) -> Dict[str, int]:
    enum_class = _definition("enums", name)
    assert isinstance(enum_class, ast.ClassDef)
    members = {}
    for node in enum_class.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
            members[node.targets[0].id] = node.value.value  # type: ignore[attr-defined]
    return members


@pytest.mark.parametrize("enum_name", ["MessageBoxButtonSet", "MessageBoxIcon", "MessageBoxButtonResult",
                                       "HighlightStandardColor", "SegmentFlag", "SettingsScope"])
def test_enum_values_match(enum_name):
    real = _enum_members(enum_name)
    for member in getattr(fake, enum_name):
        assert real.get(member.name) == member.value, f"{enum_name}.{member.name}"


def test_plugin_command_types_match():
    real = _enum_members("PluginCommandType")
    for member in fake.PluginCommandType:
        assert real.get(member.name) == member.value, member.name


def test_ui_plugin_error_and_core_ui_check_exist():
    assert any(isinstance(node, ast.ClassDef) and node.name == "UIPluginInHeadlessError"
               for node in ast.walk(_module("__init__")))


UI_NAMES = (
    "SidebarWidget", "SidebarWidgetType", "addSidebarWidgetType", "SidebarWidgetLocation", "RightContent",
    "SidebarContextSensitivity", "SelfManagedSidebarContext", "notifyViewChanged", "notifyOffsetChanged",
    "getCurrentViewInterface", "getData", "createWidget", "defaultLocation", "contextSensitivity", "ViewFrame",
    "UIContext", "activeContext", "getCurrentViewFrame", "UIContextNotification", "registerNotification",
    "unregisterNotification", "OnAfterCloseFile", "FileContext", "getMetadata", "UIAction", "registerAction",
    "UIActionHandler", "globalActions", "bindAction", "executeAction", "UIActionContext", "Menu", "mainMenu",
    "addAction",
)


def test_binaryninjaui_has_the_names_the_sidebar_uses():
    native = os.path.join(os.path.dirname(API), "binaryninjaui")
    # sorted: directory order is arbitrary on Linux; only the native module itself (not a .py/.pyi stub)
    binaries = [os.path.join(native, name) for name in sorted(os.listdir(native)) if name.startswith("binaryninjaui.")
                and name.endswith((".pyd", ".so", ".dylib"))] if os.path.isdir(native) else []
    if not binaries:
        pytest.skip("the native binaryninjaui module was not found")
    with open(binaries[0], "rb") as handle:
        data = handle.read()
    for name in UI_NAMES:
        assert name.encode("ascii") in data, name
    with open(os.path.join(native, "__init__.py"), encoding="utf-8") as handle:
        assert "UIPluginInHeadlessError" in handle.read()  # it refuses headless imports, like the fake
