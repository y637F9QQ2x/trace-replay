"""Test configuration: the fake ``binaryninja``, ``binaryninjaui`` and ``PySide6`` must win over real ones."""

from __future__ import annotations

import importlib.util
import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
FAKE_DIR = os.path.join(TESTS_DIR, "fake_binaryninja")
FIXTURES = os.path.join(TESTS_DIR, "fixtures")

# This runs before any test module imports the plugin: the fakes go first on sys.path
# and every real module that may already be loaded is forgotten.
for _path in (TESTS_DIR, REPO_ROOT, FAKE_DIR):
    while _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
for _name in [name for name in sys.modules if name.split(".")[0] in ("binaryninja", "binaryninjaui", "PySide6")]:
    del sys.modules[_name]

import binaryninja  # noqa: E402  (the fake, by construction)
import pytest  # noqa: E402
from PySide6 import FAKE as _QT_FAKE  # noqa: E402

assert getattr(binaryninja, "FAKE", False), "the real binaryninja module was imported"
assert _QT_FAKE, "the real PySide6 was imported"
# The fake binaryninjaui refuses a headless import and binaryninja.reset() forgets it, so it is
# located, not imported (find_spec does not run the module).
_UI_SPEC = importlib.util.find_spec("binaryninjaui")
assert _UI_SPEC is not None and os.path.abspath(_UI_SPEC.origin).startswith(FAKE_DIR), (
    "the real binaryninjaui would be imported")


@pytest.fixture(autouse=True)
def _fresh_fake_api():
    """Every test starts with an empty fake API state."""
    binaryninja.reset()
    yield
    binaryninja.reset()


@pytest.fixture
def bn():
    return binaryninja


def fixture_path(name: str) -> str:
    return os.path.join(FIXTURES, name)


@pytest.fixture
def fixtures():
    return fixture_path
