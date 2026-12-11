"""Fake ``PySide6.QtCore`` (tests only)."""

from __future__ import annotations

import enum
from typing import Any, Callable


class Qt:
    class MouseButton(enum.Flag):
        NoButton = 0x0
        LeftButton = 0x1
        RightButton = 0x2

    class Orientation(enum.Flag):
        Horizontal = 0x1
        Vertical = 0x2


class SignalInstance:
    """A connected signal: ``connect`` callbacks, ``emit`` calls them in order."""

    def __init__(self) -> None:
        self._slots: list = []

    def connect(self, slot: Callable[..., Any]) -> None:
        self._slots.append(slot)

    def disconnect(self, slot: Any = None) -> bool:
        if slot is None:
            self._slots.clear()
            return True
        if slot in self._slots:
            self._slots.remove(slot)
            return True
        return False

    def emit(self, *args: Any) -> None:
        for slot in list(self._slots):
            slot(*args)


class QPoint:
    def __init__(self, x: int = 0, y: int = 0) -> None:
        self._x, self._y = int(x), int(y)

    def x(self) -> int:
        return self._x

    def y(self) -> int:
        return self._y


class QPointF:
    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self._x, self._y = float(x), float(y)

    def x(self) -> float:
        return self._x

    def y(self) -> float:
        return self._y
