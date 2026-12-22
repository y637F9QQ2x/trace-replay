"""The sidebar, driven through the fake binaryninjaui and PySide6 the way a user would."""

from __future__ import annotations

import importlib
import sys

import pytest

from helpers import open_fixture
from trace_replay import bn_adapter as adapter
from trace_replay.core.parser import READ, WRITE
from trace_replay.core.rebase import AddressMap
from trace_replay.core.session import TraceSession


@pytest.fixture
def sidebar(bn):
    """The sidebar module, imported against the current fake binaryninjaui."""
    sys.modules.pop("trace_replay.sidebar", None)
    module = importlib.import_module("trace_replay.sidebar")
    yield module
    sys.modules.pop("trace_replay.sidebar", None)


@pytest.fixture
def controller():
    return adapter.TraceController(follow=lambda: True, highlight=lambda: True)


@pytest.fixture
def view(bn):
    bv = bn.BinaryView(start=0x400000, length=0x10000, arch="x86", symbols={"main": 0x401000})
    bv.add_function(0x401000, 0x30)
    return bv


@pytest.fixture
def loads():
    return []


@pytest.fixture
def widget(sidebar, controller, view, loads):
    assert sidebar.install(controller, loads.append)
    import binaryninjaui

    widget_type = binaryninjaui.Sidebar.types[-1]
    assert widget_type.name() == "Tenet Trace" and not widget_type.icon().isNull()
    assert widget_type.defaultLocation() == binaryninjaui.SidebarWidgetLocation.RightContent
    assert widget_type.contextSensitivity() == binaryninjaui.SidebarContextSensitivity.SelfManagedSidebarContext
    return widget_type.createWidget(None, view)


def attach(controller, view) -> TraceSession:
    session = TraceSession(open_fixture("x86_frame.trace", segment_steps=4), AddressMap(0, [(0x400000, 0x410000)]))
    controller.attach(view, session)
    return session


def cell_text(table, row, column):
    item = table.item(row, column)
    return None if item is None else item.text()


def test_empty_sidebar(widget):
    assert widget.status.text().startswith("No trace loaded")
    assert not any(button.isEnabled() for button in widget.navigation)
    assert widget.registers.rowCount() == 0
    assert cell_text(widget.memory, 0, 0) == ""
    assert widget.title() == "Tenet Trace"


def test_load_button_asks_the_plugin(widget, loads, view):
    widget.load_button.click()
    assert loads == [view]
    widget.bv = None
    widget.load_button.click()
    assert widget.status.text() == "Open a binary first." and loads == [view]


def test_attaching_a_trace_fills_the_views(widget, controller, view):
    session = attach(controller, view)
    assert widget.session is session
    assert all(button.isEnabled() for button in widget.navigation)
    assert widget.status.text().startswith("Step 0 of 20")
    assert widget.registers.rowCount() == 9
    assert cell_text(widget.registers, 0, 0) == "eax" and cell_text(widget.registers, 8, 1) == "0x00401000"
    assert widget.step_box.maximum() == 20 and widget.step_box.value() == 0
    assert widget.memory_address == 0x19FF74  # the stack pointer
    assert widget.memory.verticalHeader().labels[0] == "0019ff70"


def test_navigation_buttons(widget, controller, view):
    session = attach(controller, view)
    over_back, back, forward, over, previous_run, next_run, bookmark = widget.navigation
    forward.click()
    assert session.step == 1 and widget.status.text().startswith("Step 1 of 20")
    back.click()
    assert session.step == 0
    session.seek(6)
    over.click()
    assert session.step == 13
    over_back.click()
    assert session.step == 6
    bookmark.click()
    assert 6 in session.bookmarks
    session.seek(0)
    session.set_focus(None)
    next_run.click()  # the current instruction runs only once
    assert "does not run after this step" in widget.status.text()
    widget.notifyOffsetChanged(0x401018)
    next_run.click()
    assert session.step == 13
    previous_run.click()
    assert "does not run before this step" in widget.status.text()


def test_execution_button_outside_the_binary(widget, controller, view):
    session = attach(controller, view)
    session.seek(19)
    session.set_focus(None)
    widget.navigation[5].click()
    assert "outside the binary" in widget.status.text()


def test_registers_refresh_and_changed_colour(widget, controller, view, sidebar):
    session = attach(controller, view)
    session.seek(11)
    eax = widget.registers.item(0, 1)
    assert eax.text() == "0x000007d0"
    assert eax.foreground().color() == sidebar._color(sidebar.CHANGED)
    ebx = widget.registers.item(1, 1)
    assert ebx.foreground().color() != sidebar._color(sidebar.CHANGED)


def test_register_double_click_shows_memory(widget, controller, view):
    session = attach(controller, view)
    session.seek(14)
    widget.registers.cellDoubleClicked.emit(5, 1)  # esp
    assert widget.memory_address == 0x19FF68 and session.watch == (0x19FF68, 1)
    first = widget.memory.item(0, 8)  # 0x19ff68: written by this step
    assert first.text() == "??" and "written by this instruction: d0" in first.toolTip()
    widget.registers.cellDoubleClicked.emit(99, 1)  # outside the table: ignored


def test_memory_colours(widget, controller, view, sidebar):
    session = attach(controller, view)
    session.seek(15)
    widget.memory_address = 0x19FF60
    widget.refresh()
    read = widget.memory.item(0, 0xC)  # 0x19ff6c is read by step 15
    assert read.text() == "2a" and read.background().color() == sidebar._color(sidebar.READ_COLOR, 110)
    assert cell_text(widget.memory, 0, 16).endswith("*...")
    session.seek(0)
    widget.memory_address = 0x404000
    widget.refresh()
    inferred = widget.memory.item(0, 0)
    assert inferred.text() == "e8" and inferred.foreground().color() == sidebar._color(sidebar.INFERRED_COLOR)


def test_byte_click_selects_and_access_buttons_move(widget, controller, view, sidebar):
    session = attach(controller, view)
    widget.next_access.click()
    assert "Click a byte" in widget.status.text()
    widget.memory_address = 0x19FF60
    widget.memory.cellClicked.emit(0, 0xC)
    assert session.watch == (0x19FF6C, 1)
    watched = widget.memory.item(0, 0xC)
    assert watched.background().color() == sidebar._color(sidebar.EXECUTION, 70)
    widget.next_access.click()
    assert session.step == 3
    widget.kind.setCurrentIndex(2)  # reads
    widget.next_access.click()
    assert session.step == 15
    widget.next_access.click()
    assert "No read of 0x19ff6c after this step." == widget.status.text()
    widget.previous_access.click()
    assert session.step == 15 and widget.status.text() == "No read of 0x19ff6c before this step."
    widget.kind.setCurrentIndex(0)
    widget.previous_access.click()
    assert session.step == 3
    widget.memory.cellClicked.emit(0, 16)  # the ASCII column selects nothing
    assert session.watch == (0x19FF6C, 1)


def test_address_box(widget, controller, view):
    session = attach(controller, view)
    widget.address.setText("esp")
    widget.address.returnPressed.emit()
    assert widget.memory_address == 0x19FF74
    widget.address.setText("0x404000")
    widget.address.returnPressed.emit()
    assert widget.memory_address == 0x404000 and session.watch == (0x404000, 1)
    widget.address.setText("main")
    widget.address.returnPressed.emit()
    assert widget.memory_address == 0x401000
    widget.address.setText("no such thing")
    widget.address.returnPressed.emit()
    assert "not an address" in widget.status.text()


def test_step_box(widget, controller, view):
    session = attach(controller, view)
    widget.step_box.setValue(9)
    widget.step_box.editingFinished.emit()
    assert session.step == 9


def test_timeline_paints_and_seeks(widget, controller, view, sidebar):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QPainter

    painter = QPainter()
    widget.timeline.paint(painter)
    assert painter.ops == [("fillRect", 0, 0, 300, 40, sidebar._color(sidebar.BACKGROUND))]
    session = attach(controller, view)
    session.set_focus(0x401018)
    session.set_watch(0x19FF6C, 4)
    session.toggle_bookmark()
    widget.timeline.resize(21, 30)
    painter = QPainter()
    widget.timeline.paint(painter)
    colours = [op[5] for op in painter.ops]
    for name in ("BACKGROUND", "MAPPED", "UNMAPPED", "EXECUTION", "WRITE_COLOR", "READ_COLOR", "BOOKMARK", "CURSOR"):
        assert sidebar._color(getattr(sidebar, name)) in colours, name

    class Mouse:
        def __init__(self, x, pressed=True):
            self._x, self._pressed = x, pressed

        def position(self):
            return QPointF(self._x, 5)

        def buttons(self):
            return Qt.MouseButton.LeftButton if self._pressed else Qt.MouseButton.NoButton

    widget.timeline.mousePressEvent(Mouse(10))
    assert session.step == 10
    widget.timeline.mouseMoveEvent(Mouse(20))
    assert session.step == 20
    widget.timeline.mouseMoveEvent(Mouse(5, pressed=False))
    assert session.step == 20

    class Wheel:
        def __init__(self, delta):
            self._delta = delta

        def angleDelta(self):  # noqa: N802
            return QPoint(0, self._delta)

    widget.timeline.wheelEvent(Wheel(120))
    assert session.step == 19
    widget.timeline.wheelEvent(Wheel(-120))
    assert session.step == 20
    widget.timeline.paintEvent(None)  # paints with its own painter


def test_timeline_without_a_trace_ignores_input(widget):
    from PySide6.QtCore import QPoint, QPointF

    class Event:
        def position(self):
            return QPointF(3, 3)

        def angleDelta(self):  # noqa: N802
            return QPoint(0, 1)

    widget.timeline.mousePressEvent(Event())
    widget.timeline.wheelEvent(Event())


def test_view_changes(bn, widget, controller, view):
    import binaryninjaui

    session = attach(controller, view)
    other = bn.BinaryView(start=0x140000000)
    widget.notifyViewChanged(binaryninjaui.ViewFrame(other))
    assert widget.bv is other and widget.session is None
    widget.notifyViewChanged(binaryninjaui.ViewFrame(view))
    assert widget.session is session
    widget.notifyViewChanged(None)
    assert widget.bv is None and widget.status.text() == "Open a binary to explore a trace."

    class BrokenFrame:
        def getCurrentViewInterface(self):  # noqa: N802
            raise RuntimeError("closing")

    widget.notifyViewChanged(BrokenFrame())
    assert widget.bv is None
    widget.notifyOffsetChanged(0x401000)  # no trace: ignored


def test_detaching_clears_the_views(widget, controller, view):
    attach(controller, view)
    controller.detach(view)
    assert widget.session is None and widget.registers.rowCount() == 0
    assert widget.status.text().startswith("No trace loaded")


def test_other_views_do_not_disturb(bn, widget, controller, view):
    other = bn.BinaryView(start=0x140000000)
    controller.attach(other, TraceSession(open_fixture("x64_wtf.trace")))
    assert widget.session is None


def test_action_failures_show_in_the_status_line(bn, widget, controller, view, monkeypatch):
    session = attach(controller, view)

    def broken():
        raise RuntimeError("kaboom")

    monkeypatch.setattr(session, "step_forward", broken)
    widget.navigation[2].click()
    assert widget.status.text() == "Failed: kaboom"
    assert bn.logged("error", "the sidebar action failed")


def test_a_huge_address_or_a_failed_redraw_keeps_the_sidebar_subscribed(bn, widget, controller, view, monkeypatch):
    """The session drops listeners that raise: the sidebar used to go deaf after either of these."""
    session = attach(controller, view)
    widget.address.setText("0x10000000000000000")  # 2**64
    widget.address.returnPressed.emit()
    assert "outside the 64-bit address space" in widget.status.text()
    original = session.memory_rows

    def broken(*args, **kwargs):
        raise RuntimeError("segment 3 is corrupt")

    monkeypatch.setattr(session, "memory_rows", broken)
    session.seek(5)
    assert widget.status.text() == "Failed: segment 3 is corrupt"
    assert bn.logged("error", "the sidebar action failed")
    monkeypatch.setattr(session, "memory_rows", original)
    session.seek(10)
    assert session.listener_errors == [] and widget.step_box.value() == 10
    assert widget.status.text().startswith("Step 10 of 20")


def test_the_status_line_says_when_the_memory_search_stopped(widget, controller, view, sidebar, monkeypatch):
    """The memory view is redrawn on every step on the main thread: it searches 64 segments each way, not 512."""
    from helpers import open_text

    assert sidebar.MEMORY_VIEW_SEGMENTS == 64
    text = "eax=0x0,eip=0x10\n" + "".join(f"eip={0x10 + i:#x},mw=0x1000:{i & 0xFF:02x}\n" for i in range(1, 104))
    session = TraceSession(open_text(text, segment_steps=1))
    budgets = []
    original = session.db.memory

    def spy(step, address, length, infer=True, budget=512):
        budgets.append(budget)
        return original(step, address, length, infer, budget)

    monkeypatch.setattr(session.db, "memory", spy)
    controller.attach(view, session)
    widget.address.setText("0x1000")
    widget.address.returnPressed.emit()
    session.seek(40)  # 41 one-step segments back and 63 ahead: within the limit
    assert sidebar.INCOMPLETE_TEXT not in widget.status.text() and cell_text(widget.memory, 0, 0) == "28"
    session.seek(103)  # 103 one-step segments back: past the search limit of 64
    assert widget.status.text().endswith(sidebar.INCOMPLETE_TEXT) and cell_text(widget.memory, 0, 1) == "??"
    assert budgets and set(budgets) == {64}
    (row,) = session.memory_rows(0x1000, rows=1, width=16)  # a script's query keeps the default of 512
    assert row.complete and budgets[-1] == 512


def test_a_timeline_that_cannot_be_drawn_logs_once_and_shows_click_failures(bn, widget, controller, view):
    from PySide6.QtCore import QPointF

    from trace_replay.core.errors import CacheError

    session = attach(controller, view)

    def damaged(buckets):
        raise CacheError("segment 3 is corrupt")

    session.timeline = damaged
    widget.timeline.paintEvent(None)
    widget.timeline.paintEvent(None)
    assert len(bn.logged("error", "the timeline cannot be drawn")) == 1

    class Mouse:
        def position(self):
            return QPointF(5, 5)

    widget.timeline.mousePressEvent(Mouse())
    assert widget.status.text() == "Failed: segment 3 is corrupt" and session.step == 0
    controller.detach(view)
    attach(controller, view)  # another trace: a new failure would be logged again
    assert widget.timeline._paint_failed is False


def test_navigation_buttons_go_through_the_plugin_search(bn, sidebar, controller, view):
    """With the plugin's search callback the buttons hand their searches to a background task."""
    import binaryninjaui

    calls = []

    def search(bv, title, find, miss, report):
        calls.append((bv, title, miss))
        report("searching")

    assert sidebar.install(controller, lambda bv: None, search)
    widget = binaryninjaui.Sidebar.types[-1].createWidget(None, view)
    session = attach(controller, view)
    session.seek(6)
    over_back, _, _, over, previous_run, next_run, _ = widget.navigation
    over.click()
    over_back.click()
    widget.notifyOffsetChanged(0x401018)
    next_run.click()
    previous_run.click()
    session.set_watch(0x19FF6C, 1)
    widget.next_access.click()
    widget.previous_access.click()
    assert session.step == 6  # the trace moves only when the search callback says so
    assert [title for _, title, _ in calls] == ["Step Over", "Step Over Backward", "Next Execution",
                                                 "Previous Execution", "Next Access", "Previous Access"]
    assert all(bv is view for bv, _, _ in calls) and widget.status.text() == "searching"
    assert calls[2][2] == "0x401018 does not run after this step."


def test_session_without_stack_pointer(widget, controller, view):
    from helpers import open_text

    session = TraceSession(open_text("pc=0x10,a0=0x1\npc=0x14\n", detect_lines=1))
    controller.attach(view, session)
    assert widget.memory_address is None and cell_text(widget.memory, 0, 0) == ""
    widget._access(True)
    assert "Click a byte" in widget.status.text()
    widget.memory.cellClicked.emit(0, 0)
    assert session.watch is None


def test_actions_without_a_session_do_nothing(widget):
    widget._access(True)
    widget._step_entered()
    widget._register_clicked(0)
    widget._address_entered()
    widget._byte_clicked(0, 0)
    assert widget._default_memory_address() is None


def test_install_failure_is_logged(bn, sidebar, controller, monkeypatch):
    import binaryninjaui

    def refuse(widget_type):
        raise RuntimeError("sidebar unavailable")

    monkeypatch.setattr(binaryninjaui.Sidebar, "addSidebarWidgetType", staticmethod(refuse))
    assert sidebar.install(controller, lambda bv: None) is False
    assert bn.logged("warn", "could not add the Tenet Trace sidebar")


def test_fixed_font_fallback(sidebar, monkeypatch):
    def broken(kind):
        raise RuntimeError("no font database")

    monkeypatch.setattr(sidebar.QFontDatabase, "systemFont", staticmethod(broken))
    assert sidebar._fixed_font().family() == "Courier"


def test_sidebar_cannot_load_headless(bn):
    bn.set_ui_enabled(False)
    sys.modules.pop("trace_replay.sidebar", None)
    with pytest.raises(bn.UIPluginInHeadlessError):
        importlib.import_module("trace_replay.sidebar")
    sys.modules.pop("trace_replay.sidebar", None)


def test_kinds_offered_match_the_access_kinds(sidebar):
    assert [kind for _, kind in sidebar.KIND_CHOICES] == [READ | WRITE, WRITE, READ]


def test_closing_a_file_closes_its_trace(bn, widget, controller, view):
    import binaryninjaui

    attach(controller, view)
    (watcher,) = [item for item in binaryninjaui.UIContext.notifications
                  if isinstance(item, binaryninjaui.UIContextNotification)]
    other = bn.BinaryView(start=0x140000000)
    watcher.OnAfterCloseFile(None, binaryninjaui.FileContext(other.file), None)
    assert controller.session(view) is not None  # another file: nothing happens

    class Gone:
        def getMetadata(self):  # noqa: N802
            raise RuntimeError("deleted")

    watcher.OnAfterCloseFile(None, Gone(), None)
    assert not controller.is_closed(view)
    watcher.OnAfterCloseFile(None, binaryninjaui.FileContext(view.file), None)
    assert controller.session(view) is None and widget.session is None
    assert controller.is_closed(view) and controller.is_closed(other)  # a trace still loading for them is dropped


def test_close_watcher_failure_is_not_fatal(bn, sidebar, controller, monkeypatch):
    import binaryninjaui

    def refuse(notification):
        raise RuntimeError("no notifications")

    monkeypatch.setattr(binaryninjaui.UIContext, "registerNotification", staticmethod(refuse))
    assert sidebar.install(controller, lambda bv: None) is True
    assert bn.logged("warn", "traces will stay open until closed by hand")


def test_cursor_moves_only_redraw_the_timeline(widget, controller, view):
    session = attach(controller, view)
    before = widget.timeline.updates
    widget.status.setText("marker")
    widget.notifyOffsetChanged(0x401018)
    assert session.focus == 0x401018
    assert widget.timeline.updates == before + 1 and widget.status.text() == "marker"


def test_a_horizontal_wheel_does_not_step(widget, controller, view):
    from PySide6.QtCore import QPoint

    session = attach(controller, view)
    session.seek(5)

    class Wheel:
        def angleDelta(self):  # noqa: N802
            return QPoint(120, 0)  # sideways: no vertical delta

    widget.timeline.wheelEvent(Wheel())
    assert session.step == 5


def test_leaving_a_clamped_step_box_does_not_seek(sidebar, widget):
    """A trace past 2**31 steps: the box shows the clamped step, and leaving it must not jump there."""

    class HugeTrace:
        step = 3_000_000_000

        def __init__(self):
            self.seeks = []

        def seek(self, step):
            self.seeks.append(step)

    huge = HugeTrace()
    widget.session = huge
    widget.step_box.setRange(0, sidebar.STEP_BOX_MAX)
    widget.step_box.setValue(sidebar.STEP_BOX_MAX)
    widget.step_box.editingFinished.emit()  # also emitted when the box only loses the focus
    assert huge.seeks == []
    widget.step_box.setValue(5)
    widget.step_box.editingFinished.emit()
    assert huge.seeks == [5]
    widget.session = None


def test_a_failing_redraw_on_a_view_change_or_creation_stays_in_the_sidebar(bn, sidebar, widget, controller, view,
                                                                             monkeypatch):
    """A damaged cache makes the redraw raise: it must show in the status line, not escape into Qt."""
    import binaryninjaui

    session = attach(controller, view)

    def damaged():
        raise RuntimeError("the cache cannot be read")

    monkeypatch.setattr(session, "status", damaged)
    widget.notifyViewChanged(binaryninjaui.ViewFrame(view))
    assert widget.status.text() == "Failed: the cache cannot be read"
    created = binaryninjaui.Sidebar.types[-1].createWidget(None, view)
    assert created.session is session and created.status.text() == "Failed: the cache cannot be read"
    assert bn.logged("error", "the sidebar action failed")


# -- the main thread ---------------------------------------------------------------------------


def _spy_on_drawing(bn, widget, monkeypatch) -> list:
    """Record each full redraw and timeline repaint with whether it ran on the main thread."""
    drawn = []
    for name, target in (("refresh", widget), ("update", widget.timeline), ("bind", widget)):
        original = getattr(target, name)

        def spy(original=original, name=name):
            drawn.append((name, bn.is_main_thread()))
            return original()

        monkeypatch.setattr(target, name, spy)
    return drawn


def test_changes_made_on_another_thread_are_drawn_on_the_main_thread(bn, widget, controller, view, monkeypatch):
    """A command or script moving the trace off the main thread must not touch a Qt widget there."""
    session = attach(controller, view)
    drawn = _spy_on_drawing(bn, widget, monkeypatch)
    deferred = []
    monkeypatch.setattr(bn, "execute_on_main_thread", deferred.append)
    bn.set_main_thread(False)
    session.seek(3)
    session.set_focus(0x401018)
    session.seek(4)
    assert drawn == [] and len(deferred) == 1  # nothing drawn here; one redraw queued for the three changes
    assert widget.step_box.value() == 0
    bn.set_main_thread(True)
    deferred.pop()()
    assert drawn and drawn[0] == ("refresh", True) and all(main for _, main in drawn)
    assert widget.step_box.value() == 4 and widget.status.text().startswith("Step 4 of 20")
    drawn.clear()
    bn.set_main_thread(False)
    session.set_focus(0x401000)  # a cursor move alone repaints only the timeline
    bn.set_main_thread(True)
    deferred.pop()()
    assert drawn == [("update", True)]


def test_a_redraw_queued_for_a_closed_trace_is_dropped(bn, widget, controller, view, monkeypatch):
    session = attach(controller, view)
    drawn = _spy_on_drawing(bn, widget, monkeypatch)
    deferred = []
    monkeypatch.setattr(bn, "execute_on_main_thread", deferred.append)
    bn.set_main_thread(False)
    session.seek(7)
    bn.set_main_thread(True)
    controller.detach(view)  # on the main thread: drawn at once
    replacement = attach(controller, view)
    assert widget.session is replacement
    drawn.clear()
    (stale,) = deferred
    stale()
    assert drawn == []  # the queued redraw belonged to the closed trace
    replacement.seek(2)  # and a later change from another thread queues again
    bn.set_main_thread(False)
    replacement.seek(3)
    bn.set_main_thread(True)
    assert len(deferred) == 2
    deferred[-1]()
    assert widget.step_box.value() == 3


def test_a_trace_closed_on_another_thread_unbinds_on_the_main_thread(bn, widget, controller, view, monkeypatch):
    session = attach(controller, view)
    drawn = _spy_on_drawing(bn, widget, monkeypatch)
    deferred = []
    monkeypatch.setattr(bn, "execute_on_main_thread", deferred.append)
    bn.set_main_thread(False)
    controller.detach(view)  # a script closes the trace
    assert widget.session is session and drawn == [] and len(deferred) == 1
    bn.set_main_thread(True)
    deferred.pop()()
    assert widget.session is None and widget.status.text().startswith("No trace loaded")
    assert drawn and all(main for _, main in drawn)
    bn.set_main_thread(False)
    attach(controller, view)
    bn.set_main_thread(True)
    other = bn.BinaryView(start=0x140000000)
    import binaryninjaui

    widget.notifyViewChanged(binaryninjaui.ViewFrame(other))  # the sidebar moved on before the main thread ran it
    drawn.clear()
    deferred.pop()()
    assert drawn == [] and widget.session is None and widget.bv is other


def test_concurrent_changes_queue_one_redraw(bn, widget, controller, view, monkeypatch):
    """Changes arriving from a worker thread while the main thread takes the queued redraw never get stuck."""
    import threading

    session = attach(controller, view)
    deferred = []
    lock = threading.Lock()

    def post(func):
        with lock:
            deferred.append(func)

    monkeypatch.setattr(bn, "execute_on_main_thread", post)
    bn.set_main_thread(False)

    def worker():
        for step in range(1, 21):
            session.seek(step)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    bn.set_main_thread(True)
    with lock:
        pending = list(deferred)
        deferred.clear()
    for func in pending:
        func()
    assert len(pending) == 1 and widget.step_box.value() == 20
    bn.set_main_thread(False)
    session.seek(5)
    bn.set_main_thread(True)
    assert len(deferred) == 1  # the queue was released: the next change posts again
    deferred.pop()()
    assert widget.step_box.value() == 5


# -- the work of a redraw --------------------------------------------------------------------


def _loop_session(segments: int) -> TraceSession:
    """``0x401000`` and ``0x401004`` alternating for ``segments`` four-step segments."""
    from helpers import open_text

    lines = ["eax=0x0,esp=0x1000,eip=0x401000"]
    for step in range(1, 4 * segments):
        lines.append(f"eax={step:#x},eip={0x401000 + 4 * (step & 1):#x}")
    return TraceSession(open_text("\n".join(lines) + "\n", segment_steps=4), AddressMap(0, [(0x400000, 0x410000)]))


def _count_decodes(monkeypatch, db) -> list:
    decoded = []
    original = db._segment
    monkeypatch.setattr(db, "_segment", lambda number: decoded.append(number) or original(number))
    return decoded


def test_a_timeline_redraw_decodes_a_bounded_number_of_segments(bn, widget, controller, view, sidebar, monkeypatch):
    """With Follow on, the run markers are recomputed on every step: at most a few segments may be decoded."""
    from PySide6.QtGui import QPainter

    from trace_replay.core import session as session_module

    session = _loop_session(60)  # the focused instruction runs in all 60 segments
    controller.attach(view, session)
    widget.timeline.resize(240, 30)
    widget.timeline.paint(QPainter())  # the shading of library code is computed once per mapping
    decoded = _count_decodes(monkeypatch, session.db)
    for focus in (0x401000, 0x401004, 0x401000):
        session.set_focus(focus)
        decoded.clear()
        widget.timeline.paint(QPainter())
        assert len(decoded) <= session_module.EXACT_MARKER_SEGMENTS, len(decoded)
    assert session_module.EXACT_MARKER_SEGMENTS <= 8
    model = session.timeline(240)
    assert not model.exact and sum(model.executions) > 0  # drawn per segment instead
    small = _loop_session(5)  # few segments: still exact
    controller.attach(view, small)
    widget.timeline.paint(QPainter())
    small.set_focus(0x401000)
    decoded = _count_decodes(monkeypatch, small.db)
    widget.timeline.paint(QPainter())
    assert small.timeline(240).exact and len(decoded) <= 5


def test_a_destroyed_sidebar_stops_following_its_session(bn, widget, controller, view):
    """A sidebar whose window closed stayed subscribed: the next step redrew deleted widgets, logged a
    traceback and recorded a false listener error on the trace."""
    session = attach(controller, view)
    assert widget.session is session and widget._changed in session._listeners
    widget.destroyed.emit(widget)
    assert widget.session is None and widget.bv is None
    assert widget._changed not in session._listeners
    assert not any(reference() == widget._attached for reference in controller._listeners)

    def deleted(*_args):
        raise RuntimeError("Internal C++ object (QLabel) already deleted.")

    widget.status.setText = deleted  # the widgets are gone: any call into them raises
    session.step_forward()
    controller.detach(view)
    assert session.listener_errors == [] and not bn.logged("error")


def test_a_failure_with_the_status_line_gone_does_not_escape(bn, widget):
    def deleted(*_args):
        raise RuntimeError("Internal C++ object (QLabel) already deleted.")

    def failing():
        raise ValueError("boom")

    widget.status.setText = deleted
    widget._run(failing)  # logged, not raised
    assert bn.logged("error", "the sidebar action failed")
