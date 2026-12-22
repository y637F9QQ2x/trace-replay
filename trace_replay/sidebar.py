"""The Tenet Trace sidebar: timeline, registers and memory of the loaded trace.

Imported only when Binary Ninja runs with its user interface (``binaryninjaui`` cannot be
imported headless).  The widgets draw what :class:`~.core.session.TraceSession` hands
them (register rows, hex rows, the timeline model) and forward clicks to it; there is
no trace logic here.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable, Optional

import binaryninjaui as ui
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import bn_adapter as adapter
from .core.model import INFERRED
from .core.parser import READ, READ_WRITE, WRITE
from .core.session import CHANGE_FOCUS
from .core.textfmt import format_address

__all__ = ("TITLE", "TraceSidebar", "TraceSidebarType", "TimelineWidget", "install")

TITLE = "Tenet Trace"
HEX_ROWS = 16
HEX_WIDTH = 16
KIND_CHOICES = (("Read or write", READ_WRITE), ("Write", WRITE), ("Read", READ))
EMPTY_TEXT = "No trace loaded. Use Load... (or Plugins > Tenet Trace Explorer > Load Trace...)."
INCOMPLETE_TEXT = "[memory: search limit reached, some ?? bytes may be known from further away]"
MEMORY_VIEW_SEGMENTS = 64
"""Segments the memory view searches back (and ahead) for each byte: it is redrawn on every
step on the main thread, so it looks less far than a script's query (512)."""
STEP_BOX_MAX = 2**31 - 1
"""The largest step the step box (a 32-bit Qt spin box) can show."""

BACKGROUND = (40, 40, 44)
UNMAPPED = (26, 26, 30)
MAPPED = (58, 70, 96)
EXECUTION = (80, 180, 230)
READ_COLOR = (90, 200, 120)
WRITE_COLOR = (230, 90, 90)
BOOKMARK = (240, 200, 60)
CURSOR = (255, 160, 40)
CHANGED = (230, 90, 90)
INFERRED_COLOR = (140, 140, 150)


def _color(rgb: tuple, alpha: int = 255) -> QColor:
    return QColor(rgb[0], rgb[1], rgb[2], alpha)


def _fixed_font() -> Any:
    try:
        return QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    except Exception:
        return QFont("Courier")


class TimelineWidget(QWidget):
    """The whole trace left to right: code outside the binary shaded, markers, and the cursor."""

    def __init__(self, owner: "TraceSidebar") -> None:
        QWidget.__init__(self, owner)
        self.owner = owner
        self._paint_failed = False
        """Set once drawing failed for the current trace, so a damaged trace logs one error, not one per repaint."""
        self.setMinimumHeight(36)
        self.setMouseTracking(True)
        self.setToolTip("Click or drag to move through the trace; the wheel steps. Darker: code outside the "
                        "binary. Blue: runs of the instruction at the cursor; red/green: writes/reads of the "
                        "selected memory; yellow: bookmarks; orange: the current step.")

    def paintEvent(self, event: Any) -> None:  # noqa: N802 (Qt callback)
        painter = QPainter(self)
        try:
            self.paint(painter)
        except Exception:
            # A damaged cache segment fails every repaint: the background stays drawn and
            # the error is logged once, instead of escaping into Qt on every frame.
            if not self._paint_failed:
                self._paint_failed = True
                adapter.log_error(f"the timeline cannot be drawn:\n{traceback.format_exc()}")
        finally:
            painter.end()

    def paint(self, painter: Any) -> None:
        width, height = max(1, self.width()), max(1, self.height())
        painter.fillRect(0, 0, width, height, _color(BACKGROUND))
        session = self.owner.session
        if session is None:
            return
        # At most EXACT_MARKER_SEGMENTS (8) segments are decoded for the markers, and they do
        # not push the segments being worked with out of the cache (the redraw is on the main thread).
        model = session.timeline(width)
        scale = width / model.buckets
        third = max(1, height // 3)
        for bucket in range(model.buckets):
            left = int(bucket * scale)
            span = max(1, int((bucket + 1) * scale) - left)
            painter.fillRect(left, 0, span, height, _color(MAPPED if model.mapped[bucket] else UNMAPPED))
            if model.executions[bucket]:
                painter.fillRect(left, 0, span, third, _color(EXECUTION))
            if model.writes[bucket]:
                painter.fillRect(left, third, span, third, _color(WRITE_COLOR))
            if model.reads[bucket]:
                painter.fillRect(left, 2 * third, span, height - 2 * third, _color(READ_COLOR))
        for bucket in model.bookmarks:
            painter.fillRect(int(bucket * scale), 0, max(2, int(scale)), 4, _color(BOOKMARK))
        painter.fillRect(int(model.cursor * scale), 0, max(2, int(scale)), height, _color(CURSOR))

    def _seek(self, x: float) -> None:
        session = self.owner.session
        if session is None:
            return
        model = session.timeline(max(1, self.width()))
        session.seek(model.step_at(x / max(1, self.width() - 1)))

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        x = event.position().x()
        self.owner._run(lambda: self._seek(x))

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if event.buttons() & Qt.MouseButton.LeftButton:
            x = event.position().x()
            self.owner._run(lambda: self._seek(x))

    def wheelEvent(self, event: Any) -> None:  # noqa: N802
        self.owner._run(lambda: self._wheel(event.angleDelta().y()))

    def _wheel(self, delta: int) -> None:
        session = self.owner.session
        if session is None:
            return
        if delta > 0:
            session.step_backward()
        elif delta < 0:
            session.step_forward()
        # 0: a horizontal wheel or swipe, or a trackpad scroll phase starting or ending


class TraceSidebar(ui.SidebarWidget):
    """The sidebar of one window; it follows the view that is shown.

    ``search(bv, title, find, miss, report)`` runs the Run, Access and Over buttons'
    searches in a background task (the plugin passes it); without it they run here.
    """

    def __init__(self, name: str, frame: Any, data: Any, controller: Any, load: Callable[[Any], Any],
                 search: Optional[Callable[..., Any]] = None) -> None:
        ui.SidebarWidget.__init__(self, name)
        self.controller = controller
        self.load = load
        self.search = search
        self.bv = data
        self.session: Any = None
        self.memory_address: Optional[int] = None
        self._names: tuple = ()
        self._queued: Optional[str] = None
        """The redraw queued for the main thread by a change made on another thread ("timeline" or "all")."""
        self._queue_lock = threading.Lock()
        """Guards ``_queued``: a worker thread queues while the main thread takes the queued redraw."""
        self._build()
        controller.add_listener(self._attached)
        # Not a bound method: PySide6 may not call a slot of the object being destroyed.
        self.destroyed.connect(lambda *_args: self._detach())
        self._run(self.bind)

    # -- construction -----------------------------------------------------------------

    def _button(self, text: str, tip: str, action: Callable[[], Any]) -> Any:
        button = QPushButton(text, self)
        button.setToolTip(tip)
        button.clicked.connect(lambda *_args: self._run(action))
        return button

    def _build(self) -> None:
        font = _fixed_font()
        self.status = QLabel(EMPTY_TEXT, self)
        self.status.setWordWrap(True)
        self.load_button = self._button("Load...", "Load a Tenet trace for this binary", self._load)
        self.navigation = [
            self._button("Over ◀", "Step backward over a return (to its call)", lambda: self._step_over(False)),
            self._button("◀", "Step backward one instruction", lambda: self.session.step_backward()),
            self._button("▶", "Step forward one instruction", lambda: self.session.step_forward()),
            self._button("▶ Over", "Step forward over a call", lambda: self._step_over(True)),
            self._button("◀ Run", "Previous run of the instruction at the cursor (or the current one)",
                         lambda: self._execution(False)),
            self._button("Run ▶", "Next run of the instruction at the cursor (or the current one)",
                         lambda: self._execution(True)),
            self._button("★", "Bookmark this step (or remove its bookmark)", lambda: self.session.toggle_bookmark()),
        ]
        top = QHBoxLayout()
        top.addWidget(self.load_button)
        for button in self.navigation:
            top.addWidget(button)
        self.timeline = TimelineWidget(self)
        self.step_box = QSpinBox(self)
        self.step_box.setKeyboardTracking(False)
        self.step_box.setToolTip("Step number: type one and press Enter")
        self.step_box.editingFinished.connect(lambda: self._run(self._step_entered))
        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Step:", self))
        step_row.addWidget(self.step_box)
        self.registers = QTableWidget(0, 2, self)
        self.registers.setHorizontalHeaderLabels(["Register", "Value"])
        self.registers.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.registers.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.registers.verticalHeader().setVisible(False)
        self.registers.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.registers.setFont(font)
        self.registers.setToolTip("Double-click a value to show that address in the memory view")
        self.registers.cellDoubleClicked.connect(lambda row, column: self._run(lambda: self._register_clicked(row)))
        self.address = QLineEdit(self)
        self.address.setPlaceholderText("Memory address (trace), e.g. 0x7ffe0010 or rsp")
        self.address.returnPressed.connect(lambda: self._run(self._address_entered))
        self.kind = QComboBox(self)
        self.kind.addItems([label for label, _ in KIND_CHOICES])
        self.previous_access = self._button("◀ Access", "Previous access of the selected memory", lambda: self._access(False))
        self.next_access = self._button("Access ▶", "Next access of the selected memory", lambda: self._access(True))
        memory_row = QHBoxLayout()
        memory_row.addWidget(self.address)
        memory_row.addWidget(self.kind)
        memory_row.addWidget(self.previous_access)
        memory_row.addWidget(self.next_access)
        self.memory = QTableWidget(HEX_ROWS, HEX_WIDTH + 1, self)
        self.memory.setHorizontalHeaderLabels([f"{column:x}" for column in range(HEX_WIDTH)] + ["ASCII"])
        self.memory.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.memory.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.memory.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.memory.setFont(font)
        self.memory.setToolTip("Green: read by this instruction; red: written (its new value in the tooltip); "
                               "grey: first seen by a later read; ??: not shown by the trace yet. Click a byte to "
                               "select it.")
        self.memory.cellClicked.connect(lambda row, column: self._run(lambda: self._byte_clicked(row, column)))
        layout = QVBoxLayout()
        layout.addLayout(top)
        layout.addWidget(self.timeline)
        layout.addLayout(step_row)
        layout.addWidget(self.registers)
        layout.addLayout(memory_row)
        layout.addWidget(self.memory)
        layout.addWidget(self.status)
        self.setLayout(layout)

    # -- binding to the view's trace --------------------------------------------------

    def bind(self) -> None:
        """Follow the trace of the current view (or show that none is loaded)."""
        session = self.controller.session(self.bv)
        if session is not self.session:
            if self.session is not None:
                self.session.unsubscribe(self._changed)
            self.session = session
            self._names = ()
            self.memory_address = None
            self.timeline._paint_failed = False
            if session is not None:
                session.subscribe(self._changed)
                self.memory_address = self._default_memory_address()
        self.refresh()

    def _detach(self) -> None:
        """Qt deleted the widget (its window closed): stop following the session and the
        controller, whose changes would otherwise reach the deleted widgets.  Touches no widget."""
        if self.session is not None:
            self.session.unsubscribe(self._changed)
            self.session = None
        self.controller.remove_listener(self._attached)
        self.bv = None

    def _attached(self, bv: Any) -> None:
        if self.bv is None or adapter.view_key(bv) != adapter.view_key(self.bv):
            return
        if adapter.is_main_thread():
            self.bind()
            return
        # A trace attached or closed on another thread (a script): Qt widgets are redrawn on the
        # main thread only, and not at all when the sidebar has moved to another view meanwhile.
        view = self.bv

        def later() -> None:
            if self.bv is view:
                self._run(self.bind)

        adapter.post_to_main_thread(later)

    def notifyViewChanged(self, view_frame: Any) -> None:  # noqa: N802 (Binary Ninja callback)
        data = None
        if view_frame is not None:
            try:
                data = view_frame.getCurrentViewInterface().getData()
            except Exception:
                data = None
        self.bv = data
        self._run(self.bind)  # a failed redraw shows in the status line instead of escaping into Qt

    def notifyOffsetChanged(self, offset: int) -> None:  # noqa: N802 (Binary Ninja callback)
        if self.session is not None:
            self.session.set_focus(offset)

    def _changed(self, change: str) -> None:
        # Through _run: the session drops a listener that raises, so a failed redraw shows
        # in the status line and the sidebar stays subscribed.  A move of the cursor in
        # the view only changes the run markers of the timeline.
        redraw = "timeline" if change == CHANGE_FOCUS else "all"
        if adapter.is_main_thread():
            self._redraw(redraw)
            return
        # Changed on another thread (a script in the Python console moving the trace): the
        # widgets are redrawn on the main thread, once for any number of changes queued
        # meanwhile, and not at all when the sidebar follows another trace by then.
        with self._queue_lock:
            queued = self._queued
            self._queued = "all" if queued == "all" or (queued is not None and queued != redraw) else redraw
            if queued is not None:
                return  # a redraw is already on its way and will show this change too
        session = self.session

        def later() -> None:
            with self._queue_lock:
                pending, self._queued = self._queued, None
            if pending is not None and self.session is session:
                self._redraw(pending)

        adapter.post_to_main_thread(later)

    def _redraw(self, what: str) -> None:
        self._run(self.timeline.update if what == "timeline" else self.refresh)

    # -- actions --------------------------------------------------------------------

    def _run(self, action: Callable[[], Any]) -> None:
        """Run a button's action; a failure shows in the status line instead of escaping into Qt."""
        try:
            action()
        except Exception as exc:
            adapter.log_error(f"the sidebar action failed:\n{traceback.format_exc()}")
            try:
                self.status.setText(f"Failed: {exc}")
            except Exception:  # the status line itself is gone (Qt deleted it); the error is logged
                pass

    def _load(self) -> None:
        if self.bv is None:
            self.status.setText("Open a binary first.")
            return
        self.load(self.bv)

    def _note(self, text: str) -> None:
        self.status.setText(text)

    def _search(self, title: str, find: Callable[[Optional[Callable[[], bool]]], Optional[int]], miss: str = "") -> None:
        """Run a navigation search: through the plugin's background task when there is one, here otherwise.

        ``find(cancelled)`` returns the step to go to (None: not found, ``miss`` is shown).
        """
        if self.search is not None:
            self.search(self.bv, title, find, miss, self._note)
            return
        found = find(None)
        if found is None:
            if miss:
                self._note(miss)
            return
        self.session.seek(found)

    def _step_over(self, forward: bool) -> None:
        session = self.session
        if session is None:
            return
        self._search("Step Over" if forward else "Step Over Backward",
                     lambda cancelled: session.find_step_over(forward, cancelled))

    def _execution(self, forward: bool) -> None:
        session = self.session
        target = session.focus if session.focus is not None else session.view_pc()
        if target is None:
            self._note("The current instruction is outside the binary; click an instruction first.")
            return
        self._search("Next Execution" if forward else "Previous Execution",
                     lambda cancelled: session.find_execution(target, forward, cancelled),
                     f"{format_address(target)} does not run {'after' if forward else 'before'} this step.")

    def _access(self, forward: bool) -> None:
        session = self.session
        if session is None:
            return
        if session.watch is None:
            self._note("Click a byte in the memory view (or enter an address) first.")
            return
        address, length = session.watch
        label, kind = KIND_CHOICES[max(0, self.kind.currentIndex())]
        self._search("Next Access" if forward else "Previous Access",
                     lambda cancelled: session.find_access(address, forward, kind, length, cancelled),
                     f"No {label.lower()} of {format_address(address)} {'after' if forward else 'before'} this step.")

    def _step_entered(self) -> None:
        session = self.session
        if session is None:
            return
        value = self.step_box.value()
        if value == STEP_BOX_MAX and session.step > STEP_BOX_MAX:
            return  # the box only shows the current step clamped to its range: leaving it is no seek
        session.seek(value)

    def _register_clicked(self, row: int) -> None:
        session = self.session
        if session is None or not 0 <= row < len(self._names):
            return
        value = session.registers().values[row]
        if value is not None:
            self.memory_address = value
            session.set_watch(value, 1)

    def _address_entered(self) -> None:
        session = self.session
        if session is None:
            return
        text = self.address.text().strip()
        state = session.registers()
        lowered = text.lower()
        if lowered in state.names and state.value(lowered) is not None:
            address = state.value(lowered)
        else:
            try:
                address = adapter.parse_address(self.bv, text, 0, session)
            except ValueError as exc:
                self._note(str(exc))
                return
        self.memory_address = address
        session.set_watch(address, 1)

    def _byte_clicked(self, row: int, column: int) -> None:
        if self.session is None or self.memory_address is None or column >= HEX_WIDTH:
            return
        start = self.memory_address - self.memory_address % HEX_WIDTH
        self.session.set_watch(start + row * HEX_WIDTH + column, 1)

    def _default_memory_address(self) -> Optional[int]:
        session = self.session
        if session is None or session.db.sp_index < 0:
            return None
        return session.registers().values[session.db.sp_index]

    # -- drawing ----------------------------------------------------------------------

    def refresh(self) -> None:
        session = self.session
        for button in self.navigation + [self.previous_access, self.next_access]:
            button.setEnabled(session is not None)
        if session is None:
            self.status.setText(EMPTY_TEXT if self.bv is not None else "Open a binary to explore a trace.")
            self.registers.setRowCount(0)
            self._names = ()
            for row in range(HEX_ROWS):
                for column in range(HEX_WIDTH + 1):
                    self.memory.setItem(row, column, QTableWidgetItem(""))
            self.timeline.update()
            return
        self.step_box.setRange(0, min(session.step_count - 1, STEP_BOX_MAX))
        self.step_box.setValue(min(session.step, STEP_BOX_MAX))
        self.status.setText(session.status())
        self._draw_registers()
        self._draw_memory()
        self.timeline.update()

    def _draw_registers(self) -> None:
        rows = self.session.register_rows()
        names = tuple(row.name for row in rows)
        if names != self._names:
            self.registers.setRowCount(len(rows))
            for index, row in enumerate(rows):
                self.registers.setItem(index, 0, QTableWidgetItem(row.name))
                self.registers.setItem(index, 1, QTableWidgetItem(""))
            self._names = names
        for index, row in enumerate(rows):
            item = self.registers.item(index, 1)
            item.setText(row.text)
            item.setForeground(_color(CHANGED) if row.changed else self.palette().text().color())

    def _draw_memory(self) -> None:
        session = self.session
        if self.memory_address is None:
            for row in range(HEX_ROWS):
                for column in range(HEX_WIDTH + 1):
                    self.memory.setItem(row, column, QTableWidgetItem(""))
            return
        rows = session.memory_rows(self.memory_address, HEX_ROWS, HEX_WIDTH, budget=MEMORY_VIEW_SEGMENTS)
        if rows and not rows[0].complete:
            self.status.setText(self.status.text() + "  " + INCOMPLETE_TEXT)
        self.memory.setVerticalHeaderLabels([row.address_text for row in rows])
        text_color = self.palette().text().color()
        for index, row in enumerate(rows):
            for column, cell in enumerate(row.cells):
                item = QTableWidgetItem(cell.text)
                if cell.access & WRITE:
                    item.setBackground(_color(WRITE_COLOR, 110))
                    if cell.after is not None:
                        item.setToolTip(f"written by this instruction: {cell.after:02x}")
                elif cell.access & READ:
                    item.setBackground(_color(READ_COLOR, 110))
                elif cell.watched:
                    item.setBackground(_color(EXECUTION, 70))
                item.setForeground(_color(INFERRED_COLOR) if cell.state == INFERRED else text_color)
                self.memory.setItem(index, column, item)
            self.memory.setItem(index, HEX_WIDTH, QTableWidgetItem(row.ascii))


def _icon() -> Any:
    """A 56x56 grayscale timeline icon (Binary Ninja tints it for the theme)."""
    image = QImage(56, 56, QImage.Format.Format_RGB32)
    image.fill(0)
    painter = QPainter()
    painter.begin(image)
    white = QColor(255, 255, 255, 255)
    painter.fillRect(4, 26, 48, 4, white)
    for x, height in ((8, 14), (18, 22), (30, 10), (42, 18)):
        painter.fillRect(x, 28 - height // 2, 4, height, white)
    painter.end()
    return image


class TraceSidebarType(ui.SidebarWidgetType):
    def __init__(self, controller: Any, load: Callable[[Any], Any], search: Optional[Callable[..., Any]] = None) -> None:
        ui.SidebarWidgetType.__init__(self, _icon(), TITLE)
        self.controller = controller
        self.load = load
        self.search = search

    def createWidget(self, frame: Any, data: Any) -> Any:  # noqa: N802 (Binary Ninja callback)
        return TraceSidebar(TITLE, frame, data, self.controller, self.load, self.search)

    def defaultLocation(self) -> Any:  # noqa: N802
        return ui.SidebarWidgetLocation.RightContent

    def contextSensitivity(self) -> Any:  # noqa: N802
        return ui.SidebarContextSensitivity.SelfManagedSidebarContext


class FileCloseWatcher(ui.UIContextNotification):
    """Closes the trace of a file (and its cache file handle) when Binary Ninja closes the file."""

    def __init__(self, controller: Any) -> None:
        ui.UIContextNotification.__init__(self)
        self.controller = controller

    def OnAfterCloseFile(self, context: Any, file: Any, frame: Any) -> None:  # noqa: N802 (Binary Ninja callback)
        try:
            key = file.getMetadata().session_id
        except Exception:
            return
        self.controller.mark_closed(key)  # a trace still loading for this file is dropped when it is done
        self.controller.detach_key(key)


_WATCHERS: list = []
"""Keeps the notification objects alive for as long as Binary Ninja runs."""


def install(controller: Any, load: Callable[[Any], Any], search: Optional[Callable[..., Any]] = None) -> bool:
    """Register the sidebar type with Binary Ninja; ``load(bv)`` asks for a trace and loads it.

    ``search(bv, title, find, miss, report)`` runs the navigation buttons' searches in a
    cancellable background task (see :class:`TraceSidebar`).
    """
    try:
        ui.Sidebar.addSidebarWidgetType(TraceSidebarType(controller, load, search))
    except Exception:
        adapter.log_warn(f"could not add the Tenet Trace sidebar:\n{traceback.format_exc()}")
        return False
    try:
        watcher = FileCloseWatcher(controller)
        ui.UIContext.registerNotification(watcher)
        _WATCHERS.append(watcher)
    except Exception:
        adapter.log_warn(f"traces will stay open until closed by hand:\n{traceback.format_exc()}")
    return True
