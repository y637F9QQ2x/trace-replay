"""Fake ``PySide6.QtWidgets`` (tests only)."""

from __future__ import annotations

import enum
from typing import Any, Optional

from PySide6.QtCore import SignalInstance
from PySide6.QtGui import QBrush, QFont, QPalette


class QWidget:
    def __init__(self, parent: Any = None) -> None:
        self._parent = parent
        self._layout: Any = None
        self._tooltip = ""
        self._enabled = True
        self._visible = True
        self._tracking = False
        self._minimum_height = 0
        self._size = (300, 40)
        self._font = QFont()
        self._palette = QPalette()
        self.updates = 0
        self.destroyed = SignalInstance()

    def parent(self) -> Any:
        return self._parent

    def setLayout(self, layout: Any) -> None:  # noqa: N802
        self._layout = layout

    def layout(self) -> Any:
        return self._layout

    def setToolTip(self, text: str) -> None:  # noqa: N802
        self._tooltip = str(text)

    def toolTip(self) -> str:  # noqa: N802
        return self._tooltip

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        self._enabled = bool(enabled)

    def isEnabled(self) -> bool:  # noqa: N802
        return self._enabled

    def setVisible(self, visible: bool) -> None:  # noqa: N802
        self._visible = bool(visible)

    def isVisible(self) -> bool:  # noqa: N802
        return self._visible

    def setMouseTracking(self, enable: bool) -> None:  # noqa: N802
        self._tracking = bool(enable)

    def hasMouseTracking(self) -> bool:  # noqa: N802
        return self._tracking

    def setMinimumHeight(self, height: int) -> None:  # noqa: N802
        self._minimum_height = int(height)

    def minimumHeight(self) -> int:  # noqa: N802
        return self._minimum_height

    def resize(self, width: int, height: int) -> None:
        self._size = (int(width), int(height))

    def width(self) -> int:
        return self._size[0]

    def height(self) -> int:
        return self._size[1]

    def update(self) -> None:
        self.updates += 1

    def setFont(self, font: Any) -> None:  # noqa: N802
        self._font = font

    def font(self) -> Any:
        return self._font

    def palette(self) -> QPalette:
        return self._palette


class QBoxLayout:
    def __init__(self, parent: Any = None) -> None:
        self.items: list = []

    def addWidget(self, widget: Any) -> None:  # noqa: N802
        self.items.append(widget)

    def addLayout(self, layout: Any) -> None:  # noqa: N802
        self.items.append(layout)

    def count(self) -> int:
        return len(self.items)


class QHBoxLayout(QBoxLayout):
    pass


class QVBoxLayout(QBoxLayout):
    pass


class QLabel(QWidget):
    def __init__(self, text: str = "", parent: Any = None) -> None:
        QWidget.__init__(self, parent)
        self._text = str(text)
        self._wrap = False

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = str(text)

    def text(self) -> str:
        return self._text

    def setWordWrap(self, on: bool) -> None:  # noqa: N802
        self._wrap = bool(on)

    def wordWrap(self) -> bool:  # noqa: N802
        return self._wrap


class QAbstractButton(QWidget):
    def __init__(self, parent: Any = None) -> None:
        QWidget.__init__(self, parent)
        self._text = ""
        self.clicked = SignalInstance()

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = str(text)

    def text(self) -> str:
        return self._text

    def click(self) -> None:
        if self._enabled:
            self.clicked.emit(False)


class QPushButton(QAbstractButton):
    def __init__(self, text: str = "", parent: Any = None) -> None:
        QAbstractButton.__init__(self, parent)
        self._text = str(text)


class QLineEdit(QWidget):
    def __init__(self, parent: Any = None) -> None:
        QWidget.__init__(self, parent)
        self._text = ""
        self._placeholder = ""
        self.returnPressed = SignalInstance()

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = str(text)

    def text(self) -> str:
        return self._text

    def setPlaceholderText(self, text: str) -> None:  # noqa: N802
        self._placeholder = str(text)

    def placeholderText(self) -> str:  # noqa: N802
        return self._placeholder


class QComboBox(QWidget):
    def __init__(self, parent: Any = None) -> None:
        QWidget.__init__(self, parent)
        self._items: list = []
        self._index = -1

    def addItems(self, texts: list) -> None:  # noqa: N802
        self._items.extend(str(text) for text in texts)
        if self._index < 0 and self._items:
            self._index = 0

    def count(self) -> int:
        return len(self._items)

    def itemText(self, index: int) -> str:  # noqa: N802
        return self._items[index]

    def currentIndex(self) -> int:  # noqa: N802
        return self._index

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802
        self._index = int(index)


class QAbstractSpinBox(QWidget):
    def __init__(self, parent: Any = None) -> None:
        QWidget.__init__(self, parent)
        self._tracking = True
        self.editingFinished = SignalInstance()

    def setKeyboardTracking(self, tracking: bool) -> None:  # noqa: N802
        self._tracking = bool(tracking)

    def keyboardTracking(self) -> bool:  # noqa: N802
        return self._tracking


class QSpinBox(QAbstractSpinBox):
    def __init__(self, parent: Any = None) -> None:
        QAbstractSpinBox.__init__(self, parent)
        self._minimum, self._maximum, self._value = 0, 99, 0

    def setRange(self, minimum: int, maximum: int) -> None:  # noqa: N802
        if not isinstance(minimum, int) or not isinstance(maximum, int) or maximum > 2**31 - 1:
            raise OverflowError("QSpinBox ranges are 32-bit integers")
        self._minimum, self._maximum = minimum, max(minimum, maximum)
        self._value = min(max(self._value, self._minimum), self._maximum)

    def minimum(self) -> int:
        return self._minimum

    def maximum(self) -> int:
        return self._maximum

    def setValue(self, value: int) -> None:  # noqa: N802
        if value > 2**31 - 1:
            raise OverflowError("QSpinBox values are 32-bit integers")
        self._value = min(max(int(value), self._minimum), self._maximum)

    def value(self) -> int:
        return self._value


class QAbstractItemView(QWidget):
    class EditTrigger(enum.Flag):
        NoEditTriggers = 0x0
        DoubleClicked = 0x2

    class SelectionMode(enum.Enum):
        NoSelection = 0x0
        SingleSelection = 0x1

    def __init__(self, parent: Any = None) -> None:
        QWidget.__init__(self, parent)
        self._edit = QAbstractItemView.EditTrigger.DoubleClicked
        self._selection = QAbstractItemView.SelectionMode.SingleSelection

    def setEditTriggers(self, triggers: Any) -> None:  # noqa: N802
        self._edit = triggers

    def editTriggers(self) -> Any:  # noqa: N802
        return self._edit

    def setSelectionMode(self, mode: Any) -> None:  # noqa: N802
        self._selection = mode

    def selectionMode(self) -> Any:  # noqa: N802
        return self._selection


class QHeaderView(QAbstractItemView):
    class ResizeMode(enum.Enum):
        Interactive = 0x0
        Stretch = 0x1
        ResizeToContents = 0x3

    def __init__(self, orientation: Any = None, parent: Any = None) -> None:
        QAbstractItemView.__init__(self, parent)
        self._mode = QHeaderView.ResizeMode.Interactive
        self.labels: list = []

    def setSectionResizeMode(self, mode: Any) -> None:  # noqa: N802
        self._mode = mode

    def sectionResizeMode(self, logical_index: int) -> Any:  # noqa: N802
        return self._mode


class QTableWidgetItem:
    def __init__(self, text: str = "") -> None:
        self._text = str(text)
        self._foreground = QBrush()
        self._background = QBrush()
        self._tooltip = ""

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = str(text)

    def text(self) -> str:
        return self._text

    def setForeground(self, brush: Any) -> None:  # noqa: N802
        self._foreground = brush if isinstance(brush, QBrush) else QBrush(brush)

    def foreground(self) -> QBrush:
        return self._foreground

    def setBackground(self, brush: Any) -> None:  # noqa: N802
        self._background = brush if isinstance(brush, QBrush) else QBrush(brush)

    def background(self) -> QBrush:
        return self._background

    def setToolTip(self, text: str) -> None:  # noqa: N802
        self._tooltip = str(text)

    def toolTip(self) -> str:  # noqa: N802
        return self._tooltip


class QTableView(QAbstractItemView):
    def __init__(self, parent: Any = None) -> None:
        QAbstractItemView.__init__(self, parent)
        self._horizontal = QHeaderView()
        self._vertical = QHeaderView()

    def horizontalHeader(self) -> QHeaderView:  # noqa: N802
        return self._horizontal

    def verticalHeader(self) -> QHeaderView:  # noqa: N802
        return self._vertical


class QTableWidget(QTableView):
    def __init__(self, rows: int = 0, columns: int = 0, parent: Any = None) -> None:
        QTableView.__init__(self, parent)
        self._rows, self._columns = int(rows), int(columns)
        self._items: dict = {}
        self.cellClicked = SignalInstance()
        self.cellDoubleClicked = SignalInstance()

    def setRowCount(self, rows: int) -> None:  # noqa: N802
        self._rows = int(rows)
        self._items = {key: item for key, item in self._items.items() if key[0] < self._rows}

    def rowCount(self) -> int:  # noqa: N802
        return self._rows

    def setColumnCount(self, columns: int) -> None:  # noqa: N802
        self._columns = int(columns)

    def columnCount(self) -> int:  # noqa: N802
        return self._columns

    def setItem(self, row: int, column: int, item: QTableWidgetItem) -> None:  # noqa: N802
        if not (0 <= row < self._rows and 0 <= column < self._columns):
            return
        self._items[(row, column)] = item

    def item(self, row: int, column: int) -> Optional[QTableWidgetItem]:
        return self._items.get((row, column))

    def setHorizontalHeaderLabels(self, labels: list) -> None:  # noqa: N802
        self._horizontal.labels = [str(label) for label in labels]

    def setVerticalHeaderLabels(self, labels: list) -> None:  # noqa: N802
        self._vertical.labels = [str(label) for label in labels]


__all__ = [
    "QAbstractButton", "QAbstractItemView", "QAbstractSpinBox", "QBoxLayout", "QComboBox", "QHBoxLayout",
    "QHeaderView", "QLabel", "QLineEdit", "QPushButton", "QSpinBox", "QTableView", "QTableWidget",
    "QTableWidgetItem", "QVBoxLayout", "QWidget",
]
