"""Registration: settings, commands, the sidebar, and the Binary Ninja entry point."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import runpy
import sys
import uuid

import pytest

from trace_replay import plugin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _unregistered(monkeypatch):
    import trace_replay

    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "_SIDEBAR", False)
    # the sidebar binds to the fake binaryninjaui of the moment: import it afresh
    sys.modules.pop("trace_replay.sidebar", None)
    monkeypatch.delattr(trace_replay, "sidebar", raising=False)
    yield
    sys.modules.pop("trace_replay.sidebar", None)
    if hasattr(trace_replay, "sidebar"):
        delattr(trace_replay, "sidebar")


def test_register_once(bn):
    assert plugin.register() is True
    assert plugin.register() is False
    names = bn.PluginCommand.names()
    assert len(names) == len(plugin.COMMANDS) == 19 and len(set(names)) == 19
    assert all(name.startswith("Tenet Trace Explorer\\") for name in names)
    kinds = {entry["name"]: entry["kind"] for entry in bn.PluginCommand.registered}
    assert kinds["Tenet Trace Explorer\\Next Execution Here"] == "address"
    assert kinds["Tenet Trace Explorer\\Load Trace..."] == "view"


def test_settings_schema(bn):
    plugin.register()
    assert bn.Settings.groups == {"trace_replay": "Tenet Trace Explorer"}
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    for key, properties in plugin.SETTINGS:
        assert key.startswith("trace_replay.") and properties["title"] and properties["description"]
        assert properties["ignore"] == ["SettingsProjectScope", "SettingsResourceScope"]
        if "enum" in properties:
            assert properties["default"] in properties["enum"]
    assert bn.Settings().get_string(plugin.SETTING_CACHE) == "Next to the trace"
    assert bn.Settings().get_bool(plugin.SETTING_FOLLOW) is True


def test_a_rejected_setting_is_logged(bn, monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin.register()
    assert bn.logged("warn", "could not register the setting trace_replay.cacheLocation")


def test_controller_follows_the_settings(bn):
    from trace_replay import bn_adapter as adapter

    plugin.register()
    bn.Settings().set_bool(plugin.SETTING_FOLLOW, False)
    bn.Settings().set_bool(plugin.SETTING_HIGHLIGHT, False)
    assert adapter.CONTROLLER.follow() is False and adapter.CONTROLLER.highlight() is False


def test_sidebar_with_the_ui(bn):
    plugin.register()
    import binaryninjaui

    assert plugin._SIDEBAR is True
    assert [widget_type.name() for widget_type in binaryninjaui.Sidebar.types] == ["Tenet Trace"]
    assert plugin._install_sidebar() is False  # only once


def test_no_sidebar_headless(bn):
    bn.set_ui_enabled(False)
    plugin.register()
    assert plugin._SIDEBAR is False and "binaryninjaui" not in sys.modules
    assert "trace_replay.sidebar" not in sys.modules


def test_a_broken_sidebar_does_not_stop_registration(bn, monkeypatch):
    monkeypatch.setitem(sys.modules, "trace_replay.sidebar", None)  # import fails
    assert plugin.register() is True
    assert plugin._SIDEBAR is False and len(bn.PluginCommand.registered) == 19
    assert bn.logged("warn", "sidebar is not available")


def test_is_valid_callbacks_never_raise(bn):
    plugin.register()
    for entry in bn.PluginCommand.registered:
        assert entry["is_valid"](None) in (True, False)
        assert entry["is_valid"](object()) in (True, False)


def test_commands_match_the_manifest_description():
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    long = manifest["longdescription"]
    for _, name, *_ in plugin.COMMANDS:
        if name.endswith(("Load Trace...", "Step Over", "Next Execution Here", "Set Trace Base...")):
            assert name.split("\\", 1)[1] in long, name


def _random_package_name() -> str:
    return f"installed_{uuid.uuid4().hex}"


def _load_as(name: str):
    """Import the plugin folder as the package ``name``, the way Binary Ninja imports it under a name it chooses."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "__init__.py"),
                                                  submodule_search_locations=[ROOT])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _forget(name: str) -> None:
    for loaded in [loaded for loaded in sys.modules if loaded == name or loaded.startswith(name + ".")]:
        sys.modules.pop(loaded, None)


def test_entry_point_registers_through_relative_imports(bn):
    """Binary Ninja imports the folder as a package under a name of its own choosing."""
    name = _random_package_name()
    try:
        module = _load_as(name)
        assert module.__name__ == name and module.__package__ == name
        registered = sys.modules[f"{name}.trace_replay.plugin"]
        assert registered._REGISTERED is True
        assert len(bn.PluginCommand.registered) == 19
    finally:
        _forget(name)


def test_entry_point_is_quiet_outside_a_package():
    """Run as a plain file (a tool importing it on its own), the failed relative import is swallowed."""
    namespace = runpy.run_path(os.path.join(ROOT, "__init__.py"))
    assert "_r" not in namespace


def test_entry_point_reraises_real_import_errors(bn, monkeypatch):
    """Inside the package, an ImportError that is not about binaryninja reaches Binary Ninja's log."""
    name = _random_package_name()
    monkeypatch.setitem(sys.modules, f"{name}.trace_replay.plugin", None)
    try:
        with pytest.raises(ImportError):
            _load_as(name)
    finally:
        _forget(name)
