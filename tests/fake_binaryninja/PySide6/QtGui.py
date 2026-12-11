"""Fake ``PySide6.QtGui`` (tests only)."""

from __future__ import annotations

import enum
from typing import Any


class QColor:
    def __init__(self, r: int = 0, g: int = 0, b: int = 0, a: int = 255) -> None:
        self._rgba = (int(r), int(g), int(b), int(a))

    def red(self) -> int:
        return self._rgba[0]

    def green(self) -> int:
        return self._rgba[1]

    def blue(self) -> int:
        return self._rgba[2]

    def alpha(self) -> int:
        return self._rgba[3]

    def getRgb(self) -> tuple:  # noqa: N802 (Qt name)
        return self._rgba

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QColor) and other._rgba == self._rgba

    def __hash__(self) -> int:
        return hash(self._rgba)

    def __repr__(self) -> str:
        return f"QColor{self._rgba}"


class QBrush:
    def __init__(self, color: Any = None) -> None:
        self._color = color if isinstance(color, QColor) else QColor()

    def color(self) -> QColor:
        return self._color


class QPalette:
    def __init__(self) -> None:
        self._text = QBrush(QColor(220, 220, 220))

    def text(self) -> QBrush:
        return self._text


class QFont:
    def __init__(self, family: str = "") -> None:
        self._family = family

    def family(self) -> str:
        return self._family


class QFontDatabase:
    class SystemFont(enum.Enum):
        GeneralFont = 0x0
        FixedFont = 0x1

    @staticmethod
    def systemFont(type: "QFontDatabase.SystemFont") -> QFont:  # noqa: A002, N802 (Qt names)
        return QFont("Monospace" if type == QFontDatabase.SystemFont.FixedFont else "Sans")


class QImage:
    class Format(enum.Enum):
        Format_Invalid = 0x0
        Format_RGB32 = 0x4

    def __init__(self, width: int = 0, height: int = 0, format: Any = None) -> None:  # noqa: A002
        self._size = (int(width), int(height))
        self._fill: Any = None

    def width(self) -> int:
        return self._size[0]

    def height(self) -> int:
        return self._size[1]

    def isNull(self) -> bool:  # noqa: N802
        return self._size[0] <= 0 or self._size[1] <= 0

    def fill(self, color: Any) -> None:
        self._fill = color


class QPainter:
    """Records the drawing operations in ``ops``."""

    def __init__(self, device: Any = None) -> None:
        self.ops: list = []
        self._active = device is not None
        self.device = device

    def begin(self, device: Any) -> bool:
        self.device = device
        self._active = True
        return True

    def end(self) -> bool:
        self._active = False
        return True

    def isActive(self) -> bool:  # noqa: N802
        return self._active

    def fillRect(self, x: int, y: int, w: int, h: int, color: Any) -> None:  # noqa: N802
        self.ops.append(("fillRect", int(x), int(y), int(w), int(h), color))
