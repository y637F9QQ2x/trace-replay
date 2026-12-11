"""Every class, method, signal and enum member of the fake PySide6 must exist in the real PySide6.

The sidebar can only call what the fake provides (the sidebar tests would fail on
anything else), so this check means the sidebar only uses real PySide6 names.  The real
names come from PySide6's type stubs (``*.pyi``), parsed with ``ast``: from a pip
installation, from the PySide6 Binary Ninja ships, or from ``PYSIDE6_STUBS``.  Skipped
when none is found.
"""

from __future__ import annotations

import ast
import enum
import inspect
import os
import site
import sys
from typing import Dict, Optional

import pytest

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import SignalInstance


def _stub_dirs():
    configured = os.environ.get("PYSIDE6_STUBS")
    if configured:
        yield configured
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja", "python3", "PySide6")
    yield "/Applications/Binary Ninja.app/Contents/Resources/python3/PySide6"
    yield os.path.expanduser("~/binaryninja/python3/PySide6")
    try:
        packages = site.getsitepackages() + [site.getusersitepackages()]
    except Exception:  # pragma: no cover - unusual interpreters
        packages = []
    for directory in packages:
        yield os.path.join(directory, "PySide6")


def _find_stubs() -> Optional[str]:
    for directory in _stub_dirs():
        if all(os.path.isfile(os.path.join(directory, f"{name}.pyi")) for name in ("QtCore", "QtGui", "QtWidgets")):
            return directory
    return None


STUBS = _find_stubs()
pytestmark = pytest.mark.skipif(STUBS is None, reason="no PySide6 type stubs were found")

_CLASSES: Dict[str, dict] = {}


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    return ""


def _read_class(node: ast.ClassDef, module: str) -> dict:
    members, nested = set(), {}
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            members.add(item.name)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            members.add(item.target.id)
        elif isinstance(item, ast.Assign):
            members.update(target.id for target in item.targets if isinstance(target, ast.Name))
        elif isinstance(item, ast.ClassDef):
            nested[item.name] = _read_class(item, module)
            members.add(item.name)
    return {"module": module, "bases": [_dotted(base) for base in node.bases], "members": members, "nested": nested}


def _classes(module: str) -> dict:
    if module not in _CLASSES:
        assert STUBS is not None
        with open(os.path.join(STUBS, f"{module}.pyi"), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        _CLASSES[module] = {node.name: _read_class(node, module) for node in tree.body if isinstance(node, ast.ClassDef)}
    return _CLASSES[module]


def _has_member(module: str, class_name: str, member: str) -> bool:
    info = _classes(module).get(class_name)
    if info is None:
        return False
    if member in info["members"]:
        return True
    for base in info["bases"]:
        parts = base.split(".")
        if len(parts) == 3 and parts[0] == "PySide6" and parts[1] in ("QtCore", "QtGui", "QtWidgets"):
            if _has_member(parts[1], parts[2], member):
                return True
    return False


def _fake_classes(module) -> list:
    return [(name, value) for name, value in vars(module).items()
            if inspect.isclass(value) and value.__module__ == module.__name__]


def _instance_signals(cls) -> list:
    try:
        instance = cls()
    except TypeError:
        return []
    return [name for name, value in vars(instance).items() if isinstance(value, SignalInstance)]


@pytest.mark.parametrize("module", [QtCore, QtGui, QtWidgets], ids=lambda module: module.__name__)
def test_fake_qt_names_exist_in_pyside6(module):
    real_module = module.__name__.split(".")[-1]
    for name, cls in _fake_classes(module):
        assert name in _classes(real_module), f"{real_module}.{name} does not exist"
        info = _classes(real_module)[name]
        for member, value in vars(cls).items():
            if member.startswith("_"):
                continue
            if inspect.isclass(value) and issubclass(value, enum.Enum):
                assert member in info["nested"], f"{real_module}.{name}.{member} does not exist"
                real_members = info["nested"][member]["members"]
                for item in value:
                    assert item.name in real_members, f"{real_module}.{name}.{member}.{item.name} does not exist"
                continue
            if inspect.isclass(value):  # a namespace class such as Qt
                assert member in info["nested"], f"{real_module}.{name}.{member} does not exist"
                for nested_name, nested in vars(value).items():
                    if inspect.isclass(nested) and issubclass(nested, enum.Enum):
                        real_nested = info["nested"][member]["nested"].get(nested_name)
                        assert real_nested is not None, f"{name}.{member}.{nested_name}"
                        for item in nested:
                            assert item.name in real_nested["members"], f"{name}.{member}.{nested_name}.{item.name}"
                continue
            assert _has_member(real_module, name, member), f"{real_module}.{name}.{member} does not exist"
        for signal in _instance_signals(cls):
            assert _has_member(real_module, name, signal), f"{real_module}.{name}.{signal} is not a real signal"


def test_namespace_enums_exist():
    real = _classes("QtCore")["Qt"]["nested"]
    for enum_class in (QtCore.Qt.MouseButton, QtCore.Qt.Orientation):
        members = real[enum_class.__name__]["members"]
        for item in enum_class:
            assert item.name in members, f"Qt.{enum_class.__name__}.{item.name}"


def test_the_sidebar_imports_only_existing_names():
    import ast as python_ast

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "trace_replay", "sidebar.py")
    with open(path, encoding="utf-8") as handle:
        tree = python_ast.parse(handle.read())
    for node in python_ast.walk(tree):
        if isinstance(node, python_ast.ImportFrom) and (node.module or "").startswith("PySide6."):
            real_module = node.module.split(".")[1]
            for alias in node.names:
                assert alias.name in _classes(real_module), f"{node.module}.{alias.name}"


def test_python_version_note():
    assert sys.version_info >= (3, 10)
