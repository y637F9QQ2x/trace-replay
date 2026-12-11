"""A minimal stand-in for PySide6 (tests only): the widgets the Tenet Trace sidebar uses.

Every class and method here exists in the real PySide6 (``tests/test_qt_conformance.py``
checks the names against PySide6's type stubs when they are available).  Widgets keep
their state in plain attributes and signals are recorded, so tests can drive the
sidebar the way a user would.
"""

FAKE = True
__version__ = "6.0.0-fake"
