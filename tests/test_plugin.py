"""The commands: loading traces in the background, navigation, mapping and bookmarks."""

from __future__ import annotations

import json
import os

import pytest

from helpers import fixture_text
from trace_replay import bn_adapter as adapter
from trace_replay import plugin
from trace_replay.core import indexer
from trace_replay.core.errors import ParseError
from trace_replay.core.rebase import AddressMap
from trace_replay.core.session import TraceSession

LENGTHS = {0x000: 1, 0x001: 2, 0x003: 3, 0x006: 7, 0x00D: 5, 0x012: 1, 0x013: 5, 0x018: 3, 0x01B: 3,
           0x01E: 3, 0x021: 1, 0x022: 1, 0x030: 1, 0x031: 2, 0x033: 3, 0x036: 2, 0x038: 1, 0x039: 1}


@pytest.fixture(autouse=True)
def _clean_controller(bn):
    plugin._register_settings()
    yield
    adapter.CONTROLLER.close_all()
    adapter.CONTROLLER._listeners.clear()


@pytest.fixture
def trace(tmp_path):
    path = tmp_path / "frame.trace"
    path.write_text(fixture_text("x86_frame.trace"))
    return str(path)


@pytest.fixture
def view(bn):
    bv = bn.BinaryView(start=0x400000, length=0x10000, arch="x86", symbols={"main": 0x401000},
                       instruction_lengths={0x401000 + offset: length for offset, length in LENGTHS.items()})
    bv.add_function(0x401000, 0x30)
    bv.add_function(0x401030, 0x10)
    return bv


@pytest.fixture
def slid_view(bn):
    """The same program analysed at another base: the trace must be rebased."""
    return bn.BinaryView(start=0x10000000, length=0x10000, arch="x86",
                         instruction_lengths={0x10001000 + offset: length for offset, length in LENGTHS.items()})


def loaded(bn, view, trace) -> TraceSession:
    bn.queue_answers("get_open_filename_input", trace)
    plugin.load_trace_command(view)
    session = adapter.CONTROLLER.session(view)
    assert session is not None
    return session


def test_load_trace_command(bn, view, trace):
    session = loaded(bn, view, trace)
    assert session.step_count == 21 and session.trace_path == trace
    assert session.cache_path == trace + ".trcache" and os.path.isfile(trace + ".trcache")
    assert bn.logged("info", "loaded frame.trace: 21 steps, x86")
    assert view.navigations[-1][1] == 0x401000
    task = bn.BackgroundTaskThread.started[-1]
    assert task.finished and task.can_cancel
    assert adapter.last_trace_path(view) == trace
    assert bn.interaction_calls[0] == ("get_open_filename_input", ("Tenet trace to load", plugin.TRACE_FILTER))


def test_second_load_uses_the_cache(bn, view, trace):
    loaded(bn, view, trace)
    loaded(bn, view, trace)
    assert bn.logged("info", "from the cache")


def test_dismissed_prompt_does_nothing(bn, view):
    bn.queue_answers("get_open_filename_input", None)
    plugin.load_trace_command(view)
    bn.queue_answers("get_open_filename_input", b"")
    plugin.load_trace_command(view)
    assert adapter.CONTROLLER.session(view) is None and not bn.message_boxes


def test_bytes_path_is_accepted(bn, view, trace):
    bn.queue_answers("get_open_filename_input", trace.encode())
    plugin.load_trace_command(view)
    assert adapter.CONTROLLER.session(view) is not None


def test_load_infers_the_slide(bn, slid_view, trace):
    session = loaded(bn, slid_view, trace)
    assert session.address_map.slide == 0x10000000 - 0x400000
    assert session.view_pc() == 0x10001000
    assert bn.logged("info", "binary address = trace address + 0xfc00000")
    assert slid_view.navigations[-1][1] == 0x10001000


def test_load_without_a_confident_slide(bn, trace):
    lost = bn.BinaryView(start=0x10000000, length=0x10000, arch="x86")
    session = loaded(bn, lost, trace)
    assert session.address_map.slide == 0 and bn.logged("info", "load address not inferred")


def test_load_with_rebasing_turned_off(bn, slid_view, trace):
    bn.Settings().set_bool(plugin.SETTING_REBASE, False)
    session = loaded(bn, slid_view, trace)
    assert session.address_map.slide == 0


def test_saved_slide_and_bookmarks_are_restored(bn, view, trace):
    session = loaded(bn, view, trace)
    session.set_address_map(session.address_map.with_slide(0x2000))
    session.seek(4)
    session.toggle_bookmark("here")
    adapter.CONTROLLER.detach(view)
    session = loaded(bn, view, trace)
    assert session.address_map.slide == 0x2000 and session.bookmarks.note(4) == "here"
    assert bn.logged("info", "(saved)")


def test_cache_location_settings(bn, view, trace, tmp_path):
    bn.Settings().set_string(plugin.SETTING_CACHE, adapter.CACHE_OFF)
    session = loaded(bn, view, trace)
    assert session.cache_path is None and not os.path.exists(trace + ".trcache")
    bn.Settings().set_string(plugin.SETTING_CACHE, adapter.CACHE_IN_USER_FOLDER)
    bn.set_user_directory(str(tmp_path / "user"))
    session = loaded(bn, view, trace)
    assert session.cache_path.startswith(str(tmp_path / "user")) and os.path.isfile(session.cache_path)


def test_architecture_setting(bn, view, trace):
    bn.Settings().set_string(plugin.SETTING_ARCH, "x86")
    assert loaded(bn, view, trace).db.forced_architecture == "x86"
    bn.Settings().set_string(plugin.SETTING_ARCH, "aarch64")  # wrong for this trace: it has no pc register
    bn.queue_answers("get_open_filename_input", trace)
    plugin.load_trace_command(view)
    assert "never gives the program counter (pc)" in bn.message_boxes[-1]["text"]


def test_load_failures_are_reported(bn, view, tmp_path):
    bad = tmp_path / "bad.trace"
    bad.write_text("nothing to see\n")
    bn.queue_answers("get_open_filename_input", str(bad))
    plugin.load_trace_command(view)
    assert adapter.CONTROLLER.session(view) is None
    assert bn.message_boxes[-1]["title"] == "Tenet Trace Explorer: Load Trace"
    assert "no instruction" in bn.message_boxes[-1]["text"]
    bn.queue_answers("get_open_filename_input", str(tmp_path / "missing.trace"))
    plugin.load_trace_command(view)
    assert len(bn.message_boxes) == 2


def test_progress_and_cancel(bn, view, trace, monkeypatch):
    monkeypatch.setattr(indexer, "PROGRESS_LINES", 5)
    task = plugin.LoadTask(view, trace, None, plugin._index_options(), False)
    task.start()
    assert any("indexing frame.trace (" in text and "steps)" in text for text in task.progress_history)
    task = plugin.LoadTask(view, trace, None, plugin._index_options(), False)
    task.cancel()
    adapter.CONTROLLER.detach(view)
    task.start()
    assert task.finished and adapter.CONTROLLER.session(view) is None and not bn.message_boxes
    task._on_progress(10, 0, 3)
    assert task.progress.endswith("(3 steps)")


def test_unexpected_failures_are_logged(bn, view, trace, monkeypatch):
    def explode(*args, **kwargs):
        raise KeyError("surprise")

    monkeypatch.setattr(plugin, "TraceSession", explode)
    task = plugin.LoadTask(view, trace, None, plugin._index_options(), False)
    task.start()
    assert bn.logged("error", "Load Trace failed unexpectedly")
    assert "surprise" in bn.message_boxes[-1]["text"]


def test_headless_failures_skip_the_message_box(bn, view, tmp_path):
    bn.set_ui_enabled(False)
    bad = tmp_path / "bad.trace"
    bad.write_text("x\n")
    bn.queue_answers("get_open_filename_input", str(bad))
    plugin.load_trace_command(view)
    assert not bn.message_boxes and bn.logged("warn", "Load Trace")


def test_message_box_failure_is_logged(bn, view, monkeypatch):
    def broken(*args):
        raise RuntimeError("no window")

    monkeypatch.setattr(plugin.bn, "show_message_box", broken)
    plugin.close_trace_command(view)
    assert bn.logged("error", "could not show a message box")


def test_reload_last_trace(bn, view, trace):
    plugin.reload_trace_command(view)
    assert "no trace to reload" in bn.message_boxes[-1]["text"]
    loaded(bn, view, trace)
    adapter.CONTROLLER.detach(view)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    plugin.reload_trace_command(view)
    assert adapter.CONTROLLER.session(view) is not None


def _saved_path(view, path: str) -> None:
    view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {"key": {"path": path, "slide": 0, "used": 1}}, "last": "key"})


def test_reload_asks_before_opening_the_saved_path(bn, view, trace):
    """The path comes from the database, which may come from someone else: it is shown and confirmed first."""
    _saved_path(view, trace)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.NoButton)
    plugin.reload_trace_command(view)
    box = bn.message_boxes[-1]
    assert box["title"] == "Tenet Trace Explorer: Reload Last Trace" and trace in box["text"]
    assert box["buttons"] == bn.MessageBoxButtonSet.YesNoButtonSet and box["icon"] == bn.MessageBoxIcon.QuestionIcon
    assert not bn.BackgroundTaskThread.started and adapter.CONTROLLER.session(view) is None
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    plugin.reload_trace_command(view)
    assert [type(task) for task in bn.BackgroundTaskThread.started] == [plugin.LoadTask]
    assert adapter.CONTROLLER.session(view) is not None
    bn.set_ui_enabled(False)  # headless (a script): nothing to ask
    adapter.CONTROLLER.detach(view)
    plugin.reload_trace_command(view)
    assert adapter.CONTROLLER.session(view) is not None and len(bn.BackgroundTaskThread.started) == 2


@pytest.mark.parametrize("path", ["\\\\host\\share\\t.log", "//host/share/t.log", "\\\\?\\C:\\t.log",
                                  "\\\\.\\pipe\\t", "/\\host\\share\\t.log"])
def test_reload_refuses_network_and_device_paths(bn, view, path):
    """Opening \\\\host\\share sends the user's credentials to that host on Windows: never from database metadata."""
    _saved_path(view, path)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    plugin.reload_trace_command(view)
    assert "network or device path" in bn.message_boxes[-1]["text"]
    assert len(bn.message_boxes) == 1 and not bn.BackgroundTaskThread.started


def test_commands_need_a_trace(bn, view):
    plugin.step_forward_command(view)
    assert "no trace is loaded" in bn.message_boxes[-1]["text"]


def test_close_and_summary(bn, view, trace):
    loaded(bn, view, trace)
    plugin.summary_command(view)
    report = bn.reports[-1]
    assert report["title"] == "Tenet Trace Explorer: Summary" and "| Steps | 21 |" in report["contents"]
    bn.set_ui_enabled(False)
    plugin.summary_command(view)
    assert bn.logged("info", "# Trace frame.trace")
    bn.set_ui_enabled(True)
    plugin.close_trace_command(view)
    assert adapter.CONTROLLER.session(view) is None and bn.logged("info", "closed frame.trace")


def test_go_to_step_and_steppers(bn, view, trace):
    session = loaded(bn, view, trace)
    bn.queue_answers("get_int_input", 6)
    plugin.go_to_step_command(view)
    assert session.step == 6
    bn.queue_answers("get_int_input", None)
    plugin.go_to_step_command(view)
    assert session.step == 6
    plugin.step_over_forward_command(view)
    assert session.step == 13
    plugin.step_over_backward_command(view)
    assert session.step == 6
    plugin.step_forward_command(view)
    plugin.step_backward_command(view)
    assert session.step == 6
    assert plugin.step_forward_command.__name__ == "step_forward"


def test_skip_to_binary_code(bn, view, trace):
    session = loaded(bn, view, trace)
    session.seek(17)
    plugin.skip_to_binary_command(view)
    assert "does not return" in bn.message_boxes[-1]["text"]
    session.seek(0)
    plugin.skip_to_binary_command(view)
    assert session.step == 1


def test_skip_to_binary_code_says_when_the_search_gave_up(bn, view, trace, monkeypatch):
    """A search that stopped at MAX_SKIP_SEGMENTS was reported as "does not return to code of this binary"."""
    from trace_replay.core.session import MAX_SKIP_SEGMENTS

    session = loaded(bn, view, trace)
    monkeypatch.setattr(session, "search_mapped", lambda forward=True, cancelled=None: (None, True))
    plugin.skip_to_binary_command(view)
    text = bn.message_boxes[-1]["text"]
    assert f"no code of this binary in the next {MAX_SKIP_SEGMENTS:,} segments" in text
    assert "does not return" not in text
    plugin.skip_back_to_binary_command(view)
    text = bn.message_boxes[-1]["text"]
    assert f"no code of this binary in the previous {MAX_SKIP_SEGMENTS:,} segments" in text
    assert "does not return" not in text and not session.search_running


def test_skip_back_to_binary_code(bn, view, trace):
    session = loaded(bn, view, trace)
    session.seek(0)
    plugin.skip_back_to_binary_command(view)
    assert "does not return to code of this binary before this step" in bn.message_boxes[-1]["text"]
    assert bn.message_boxes[-1]["title"] == "Tenet Trace Explorer: Skip Back to Binary Code"
    assert session.step == 0
    session.seek(20)
    expected = session.find_mapped(False)
    assert expected is not None and expected < 20
    plugin.skip_back_to_binary_command(view)
    assert session.step == expected and session.address_map.maps(session.db.pc(expected))
    assert plugin.skip_back_to_binary_command.__name__ == "skip_back_to_binary_code"
    assert plugin.skip_to_binary_command.__name__ == "skip_to_binary_code"


def test_skip_to_binary_code_runs_as_a_cancellable_background_search(bn, view, trace, monkeypatch):
    """Skip to Binary Code searched on the command thread: no progress, no cancel, and it raced other searches."""
    session = loaded(bn, view, trace)
    started = len(bn.BackgroundTaskThread.started)
    plugin.skip_to_binary_command(view)
    plugin.skip_back_to_binary_command(view)
    tasks = bn.BackgroundTaskThread.started[started:]
    assert len(tasks) == 2 and all(isinstance(task, plugin.SearchTask) and task.can_cancel for task in tasks)
    assert [task.title for task in tasks] == ["Skip to Binary Code", "Skip Back to Binary Code"]
    assert session.step == 0 and not session.search_running  # forward to 1, then back to 0
    session.search_running = True  # another search of this trace is still running
    plugin.skip_to_binary_command(view)
    assert "still running" in bn.message_boxes[-1]["text"] and session.step == 0
    session.search_running = False
    bn.message_boxes.clear()

    def cancel_at_once(self):
        self.cancel()
        return True

    monkeypatch.setattr(plugin.SearchTask, "_is_cancelled", cancel_at_once)
    plugin.skip_to_binary_command(view)
    assert session.step == 0 and not session.search_running and not bn.message_boxes


def test_a_skip_result_that_arrives_after_the_trace_moved_is_dropped(bn, view, trace, monkeypatch):
    session = loaded(bn, view, trace)
    deferred = []
    monkeypatch.setattr(plugin.bn, "execute_on_main_thread", deferred.append)
    plugin.skip_to_binary_command(view)
    assert session.search_running and session.step == 0
    session.seek(5)
    for call in deferred:
        call()
    assert session.step == 5 and not session.search_running
    assert bn.logged("info", "the trace moved while the search ran")


def test_a_skip_result_that_arrives_after_the_trace_base_changed_is_dropped(bn, view, trace, monkeypatch):
    """The result was found under the old mapping: the trace has not moved, but it is stale all the same."""
    session = loaded(bn, view, trace)
    deferred = []
    monkeypatch.setattr(plugin.bn, "execute_on_main_thread", deferred.append)
    plugin.skip_to_binary_command(view)
    assert session.search_running and session.step == 0
    session.set_address_map(session.address_map.with_slide(0x1000))
    for call in deferred:
        call()
    assert session.step == 0 and not session.search_running
    assert bn.logged("info", "the trace base changed while the search ran")


def test_execution_commands(bn, view, trace):
    session = loaded(bn, view, trace)
    plugin.next_execution_command(view, 0x401018)
    assert session.step == 13 and session.focus == 0x401018
    plugin.next_execution_command(view, 0x401018)
    assert "does not run after this step" in bn.message_boxes[-1]["text"]
    plugin.prev_execution_command(view, 0x401000)
    assert session.step == 0
    plugin.prev_execution_command(view, 0x401000)
    assert "does not run before this step" in bn.message_boxes[-1]["text"]


def test_access_commands(bn, view, trace):
    session = loaded(bn, view, trace)
    bn.queue_answers("get_form_input", ["0x19ff6c", 4, 1])  # writes of 4 bytes
    plugin.next_access_command(view, 0x401000)
    assert session.step == 3 and session.watch == (0x19FF6C, 4)
    bn.queue_answers("get_form_input", True)  # defaults: the watched range, any access
    plugin.next_access_command(view, 0x401000)
    assert session.step == 15
    bn.queue_answers("get_form_input", ["0x19ff6c", 4, 2])  # reads
    plugin.next_access_command(view, 0x401000)
    assert "no read of 0x19ff6c after this step" in bn.message_boxes[-1]["text"]
    bn.queue_answers("get_form_input", ["0x19ff6c", 0, 0])
    plugin.prev_access_command(view, 0x401000)
    assert session.step == 3
    bn.queue_answers("get_form_input", False)
    plugin.prev_access_command(view, 0x401000)
    bn.queue_answers("get_form_input", ["not an address!", 1, 0])
    plugin.prev_access_command(view, 0x401000)
    assert "not an address" in bn.message_boxes[-1]["text"]


def test_searches_run_in_cancellable_background_tasks(bn, view, trace):
    session = loaded(bn, view, trace)
    started = len(bn.BackgroundTaskThread.started)
    plugin.next_execution_command(view, 0x401018)
    task = bn.BackgroundTaskThread.started[-1]
    assert isinstance(task, plugin.SearchTask) and task.can_cancel and task.finished
    assert session.step == 13 and not session.search_running
    bn.queue_answers("get_form_input", ["0x19ff6c", 4, 1])
    session.seek(0)
    plugin.next_access_command(view, 0x401000)
    task = bn.BackgroundTaskThread.started[-1]
    assert isinstance(task, plugin.SearchTask) and task.can_cancel and session.step == 3
    plugin.step_over_forward_command(view)
    plugin.step_over_backward_command(view)
    assert len(bn.BackgroundTaskThread.started) == started + 4
    assert all(isinstance(task, plugin.SearchTask) and task.can_cancel
               for task in bn.BackgroundTaskThread.started[started:])


def test_a_cancelled_search_ends_silently(bn, view, trace, monkeypatch):
    session = loaded(bn, view, trace)

    def cancel_at_once(self):
        self.cancel()
        return True

    monkeypatch.setattr(plugin.SearchTask, "_is_cancelled", cancel_at_once)
    plugin.next_execution_command(view, 0x401018)
    assert session.step == 0 and not session.search_running and not bn.message_boxes


def test_a_search_result_that_arrives_after_the_trace_moved_is_dropped(bn, view, trace, monkeypatch):
    session = loaded(bn, view, trace)
    deferred = []
    monkeypatch.setattr(plugin.bn, "execute_on_main_thread", deferred.append)
    plugin.next_execution_command(view, 0x401018)
    assert session.search_running and session.step == 0  # the result waits for the main thread
    plugin.next_execution_command(view, 0x401018)  # one search per trace at a time
    assert "still running" in bn.message_boxes[-1]["text"]
    session.seek(2)
    for call in deferred:
        call()
    assert session.step == 2 and not session.search_running
    assert bn.logged("info", "the trace moved while the search ran")
    deferred.clear()
    plugin.next_execution_command(view, 0x401018)
    for call in deferred:
        call()
    assert session.step == 13  # unmoved: the result is applied


def test_a_miss_reported_by_a_background_search(bn, view, trace):
    session = loaded(bn, view, trace)
    session.seek(14)
    plugin.next_execution_command(view, 0x401018)
    assert "does not run after this step" in bn.message_boxes[-1]["text"]
    assert bn.message_boxes[-1]["title"] == "Tenet Trace Explorer: Next Execution"
    assert session.step == 14 and not session.search_running


def test_the_sidebar_search_reports_misses_in_its_status_line(bn, view, trace):
    session = loaded(bn, view, trace)
    notes = []
    task = plugin.search_for_sidebar(view, "Next Execution", lambda cancelled: None, "nothing here", notes.append)
    assert task.can_cancel and notes == ["nothing here"] and not bn.message_boxes
    plugin.search_for_sidebar(view, "Step Over", lambda cancelled: 7, "", notes.append)
    assert session.step == 7
    session.search_running = True
    assert plugin.search_for_sidebar(view, "Step Over", lambda cancelled: 9, "", notes.append) is None
    assert "still running" in notes[-1] and session.step == 7


def test_access_command_watches_at_most_the_memory_window(bn, view, trace, monkeypatch):
    session = loaded(bn, view, trace)
    lengths = []
    original = session.db.next_access

    def spy(address, step, kinds=3, length=1, cancelled=None):
        lengths.append(length)
        return original(address, step, kinds, length, cancelled)

    monkeypatch.setattr(session.db, "next_access", spy)
    bn.queue_answers("get_form_input", ["0x19ff6c", 1 << 20, 0])
    plugin.next_access_command(view, 0x401000)
    assert session.watch == (0x19FF6C, 65536) and lengths == [65536]
    assert bn.forms[-1]["fields"][1].prompt == "Bytes (1 to 65536):"


def test_infer_base_runs_in_a_cancellable_task(bn, slid_view, trace):
    bn.Settings().set_bool(plugin.SETTING_REBASE, False)
    session = loaded(bn, slid_view, trace)
    assert session.address_map.slide == 0
    plugin.infer_base_command(slid_view)
    task = bn.BackgroundTaskThread.started[-1]
    assert isinstance(task, plugin.InferBaseTask) and task.can_cancel and task.finished
    assert session.address_map.slide == 0x10000000 - 0x400000


def test_infer_base_can_be_cancelled(bn, slid_view, trace, monkeypatch):
    bn.Settings().set_bool(plugin.SETTING_REBASE, False)
    session = loaded(bn, slid_view, trace)
    monkeypatch.setattr(plugin.InferBaseTask, "_is_cancelled", lambda self: True)
    plugin.infer_base_command(slid_view)
    assert session.address_map.slide == 0 and not bn.message_boxes


def test_a_trace_that_finishes_loading_after_its_file_was_closed_is_dropped(bn, view, trace, monkeypatch):
    deferred = []
    monkeypatch.setattr(plugin.bn, "execute_on_main_thread", deferred.append)
    task = plugin.LoadTask(view, trace, None, plugin._index_options(), False)
    task.start()
    assert task.session is not None and len(deferred) == 1
    adapter.CONTROLLER.mark_closed(adapter.view_key(view))  # what the sidebar's close watcher does
    deferred[0]()
    assert adapter.CONTROLLER.session(view) is None and task.session.db._owned is None  # the cache file is closed
    assert not bn.logged("info", "loaded frame.trace")


def test_a_failure_while_attaching_is_logged(bn, view, trace, monkeypatch):
    def broken(bv, session):
        raise RuntimeError("metadata locked")

    monkeypatch.setattr(adapter, "remember_trace", broken)
    task = plugin.LoadTask(view, trace, None, plugin._index_options(), False)
    task.start()
    assert bn.logged("error", "attaching the trace failed") and bn.logged("error", "metadata locked")
    assert adapter.CONTROLLER.session(view) is task.session  # attached; only the saving failed

    def refuse(bv, session):
        raise RuntimeError("view gone")

    monkeypatch.setattr(adapter.CONTROLLER, "attach", refuse)
    second = plugin.LoadTask(view, trace, None, plugin._index_options(), False)
    second.start()
    assert second.session.db._owned is None  # never attached: closed
    assert bn.logged("error", "view gone")


def test_access_command_default_is_the_cursor_in_trace_terms(bn, view, trace):
    session = loaded(bn, view, trace)
    session.set_address_map(AddressMap(0x1000, session.address_map.ranges))
    bn.queue_answers("get_form_input", True)
    plugin.next_access_command(view, 0x405000)
    field = bn.forms[-1]["fields"][0]
    assert field.default == "0x404000"


def test_set_and_infer_base(bn, slid_view, trace):
    bn.Settings().set_bool(plugin.SETTING_REBASE, False)
    session = loaded(bn, slid_view, trace)
    bn.queue_answers("get_form_input", ["0x400000"])
    plugin.set_base_command(slid_view)
    assert session.address_map.slide == 0x10000000 - 0x400000
    assert bn.logged("info", "binary address = trace address + 0xfc00000")
    bn.queue_answers("get_form_input", False)
    plugin.set_base_command(slid_view)
    session.set_address_map(session.address_map.with_slide(0))
    plugin.infer_base_command(slid_view)
    assert session.address_map.slide == 0x10000000 - 0x400000


def test_infer_base_without_evidence(bn, trace):
    lost = bn.BinaryView(start=0x10000000, length=0x10000, arch="x86")
    loaded(bn, lost, trace)
    plugin.infer_base_command(lost)
    assert "no load address fits" in bn.message_boxes[-1]["text"]


def test_bookmark_commands(bn, view, trace):
    session = loaded(bn, view, trace)
    session.seek(5)
    plugin.toggle_bookmark_command(view)
    assert 5 in session.bookmarks and bn.logged("info", "step 5 bookmarked")
    session.seek(0)
    plugin.next_bookmark_command(view)
    assert session.step == 5
    plugin.next_bookmark_command(view)
    assert "no bookmark after" in bn.message_boxes[-1]["text"]
    plugin.prev_bookmark_command(view)
    assert "no bookmark before" in bn.message_boxes[-1]["text"]
    plugin.toggle_bookmark_command(view)
    assert bn.logged("info", "bookmark removed")


def test_validity_callbacks(bn, view, trace):
    assert plugin._has_view(view) and not plugin._has_view(None)
    assert not plugin._has_trace(view) and not plugin._has_saved_trace(view)
    loaded(bn, view, trace)
    assert plugin._has_trace(view, 0x401000) and plugin._has_saved_trace(view)

    class Broken:
        @property
        def file(self):
            raise RuntimeError("closed")

        def query_metadata(self, key):
            raise RuntimeError("closed")

    assert plugin._has_trace(Broken()) is False
    assert plugin._has_saved_trace(Broken()) is False


def test_settings_helpers_fall_back(monkeypatch):
    class Broken:
        def get_bool(self, key):
            raise RuntimeError("no settings")

        def get_string(self, key):
            raise RuntimeError("no settings")

    monkeypatch.setattr(plugin.bn, "Settings", Broken)
    assert plugin._setting_bool("x", True) is True
    assert plugin._setting_string("x", "d") == "d"
    assert plugin._index_options().architecture is None


def test_ui_enabled_survives_errors(monkeypatch):
    def broken():
        raise RuntimeError("no core")

    monkeypatch.setattr(plugin.bn, "core_ui_enabled", broken)
    assert plugin._ui_enabled() is False


def test_text_helper():
    assert plugin._text(b"abc") == "abc" and plugin._text(None) == "" and plugin._text(5) == "5"


def test_parse_errors_from_commands_are_reported(bn, view, trace, monkeypatch):
    session = loaded(bn, view, trace)

    def broken():
        raise ParseError("bad input", line=3)

    monkeypatch.setattr(session, "step_forward", broken)
    plugin.step_forward_command(view)
    assert "line 3: bad input" in bn.message_boxes[-1]["text"]


def test_unwritable_cache_falls_back_to_a_temporary_file(bn, view, trace, tmp_path):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where the cache folder should be")
    task = plugin.LoadTask(view, trace, str(blocker / "sub" / "x.trcache"), plugin._index_options(), False)
    task.start()
    session = adapter.CONTROLLER.session(view)
    assert session is not None and session.cache_path is None and task.cache_path is None
    assert bn.logged("warn", "the trace cache cannot be written")


def test_missing_trace_is_not_retried(bn, view, tmp_path):
    task = plugin.LoadTask(view, str(tmp_path / "gone.trace"), str(tmp_path / "gone.trcache"),
                           plugin._index_options(), False)
    task.start()
    assert adapter.CONTROLLER.session(view) is None and not bn.logged("warn", "cannot be written")
    assert bn.message_boxes and bn.message_boxes[-1]["title"].endswith("Load Trace")


def test_cancel_during_the_load_address_inference_stops_the_load(bn, slid_view, trace, monkeypatch):
    """Cancel pressed while Load Trace infers the base: the trace is not attached after all."""
    task = plugin.LoadTask(slid_view, trace, None, plugin._index_options(), True)
    real_verifier = adapter.instruction_verifier

    def cancelling_verifier(bv):
        verify = real_verifier(bv)

        def check(address, length):
            task.cancel()  # the user presses Cancel once inference has started
            return verify(address, length)

        return check

    monkeypatch.setattr(adapter, "instruction_verifier", cancelling_verifier)
    adapter.CONTROLLER.detach(slid_view)
    task.start()
    assert task.finished and task.session is None
    assert adapter.CONTROLLER.session(slid_view) is None and not bn.message_boxes


# -- the main thread ---------------------------------------------------------------------------


def test_commands_change_the_trace_on_the_main_thread(bn, view, trace):
    """Plugin commands run on a worker thread; the sidebar redraws on every change, so changes go to the main thread."""
    session = loaded(bn, view, trace)
    changes = []
    attached = []
    session.subscribe(lambda change: changes.append((change, bn.is_main_thread())))
    adapter.CONTROLLER.add_listener(lambda bv: attached.append(bn.is_main_thread()))
    bn.set_main_thread(False)  # what Binary Ninja does: commands are not run on the main thread
    plugin.step_forward_command(view)
    plugin.step_backward_command(view)
    bn.queue_answers("get_int_input", 6)
    plugin.go_to_step_command(view)
    plugin.toggle_bookmark_command(view)
    bn.queue_answers("get_int_input", 0)
    plugin.go_to_step_command(view)
    plugin.next_bookmark_command(view)
    plugin.skip_to_binary_command(view)
    plugin.next_execution_command(view, 0x401018)
    bn.queue_answers("get_form_input", ["0x19ff6c", 4, 1])
    plugin.prev_access_command(view, 0x401000)
    bn.queue_answers("get_form_input", ["0x400000"])
    plugin.set_base_command(view)
    plugin.close_trace_command(view)
    assert not bn.message_boxes
    kinds = {change for change, _ in changes}
    assert {"step", "bookmarks", "focus", "watch", "mapping"} <= kinds, kinds
    assert all(on_main for _, on_main in changes), changes  # no listener ran on the worker thread
    assert attached == [True] and adapter.CONTROLLER.session(view) is None  # Close Trace detached on the main thread
    assert len(bn.main_thread_calls) >= 10 and not bn.is_main_thread()


def test_headless_commands_run_where_they_are_called(bn, view, trace):
    session = loaded(bn, view, trace)
    bn.set_ui_enabled(False)
    bn.set_main_thread(False)  # a script without a user interface: there is no main thread to wait for
    before = len(bn.main_thread_calls)
    plugin.step_forward_command(view)
    plugin.toggle_bookmark_command(view)
    assert session.step == 1 and 1 in session.bookmarks and len(bn.main_thread_calls) == before


def test_a_failure_on_the_main_thread_is_reported_by_the_command(bn, view, trace, monkeypatch):
    session = loaded(bn, view, trace)
    bn.set_main_thread(False)

    def broken(step):
        raise ValueError("step 99 is outside the trace")

    monkeypatch.setattr(session, "seek", broken)
    bn.queue_answers("get_int_input", 99)
    plugin.go_to_step_command(view)
    assert "outside the trace" in bn.message_boxes[-1]["text"]


# -- the saved trace path ------------------------------------------------------------------------


NOT_LOCAL = [
    "\\??\\UNC\\host\\share\\t.log", "\\??\\PIPE\\x", "/??/UNC/h/s/t", "\\??\\GLOBALROOT\\Device\\Mup\\h\\s\\t",
    "\\??\\unc\\HOST\\share\\t.log", "\\??/Unc/host/share/t.log", "/??\\uNc\\h\\s\\t", "\\??\\C:\\traces\\t.log",
    "\\\\host\\share\\t.log", "//host/share/t.log", "\\\\?\\C:\\t.log", "\\\\.\\pipe\\t", "/\\host\\share\\t.log",
    "\\\\?\\UNC\\host\\share\\t.log", "\\Device\\Mup\\host\\share\\t.log", "", "t.log", "traces\\t.log",
    "C:t.log", "C:", "\\traces\\t.log", "C:\\t\x00.log", "///host/share/t.log",
]


@pytest.mark.parametrize("path", NOT_LOCAL)
def test_network_device_and_relative_paths_are_not_local(path):
    assert not plugin.is_local_path(path, windows=True)
    assert not plugin.is_local_path(path, windows=False)


def test_local_absolute_paths():
    for path in ("C:\\traces\\run.log", "c:/traces/run.log", "Z:\\a b\\c.trace"):
        assert plugin.is_local_path(path, windows=True) and not plugin.is_local_path(path, windows=False)
    for path in ("/home/user/run.log", "/tmp/t.trace"):
        assert plugin.is_local_path(path, windows=False) and not plugin.is_local_path(path, windows=True)
    for path in (None, 5, b"/tmp/t"):
        assert not plugin.is_local_path(path, windows=False) and not plugin.is_local_path(path, windows=True)


@pytest.mark.parametrize("path", ["\\??\\UNC\\host\\share\\t.log", "\\??\\PIPE\\x", "/??/UNC/h/s/t",
                                  "\\??\\GLOBALROOT\\Device\\Mup\\h\\s\\t", "\\??\\uNc\\h\\s\\t", "relative\\t.log"])
def test_reload_refuses_nt_object_paths_before_touching_them(bn, view, path, monkeypatch):
    """``\\??\\UNC\\host\\share`` passed the old two-backslash check and opened the share with the user's credentials."""
    touched = []
    monkeypatch.setattr(plugin.os.path, "isfile", lambda name: touched.append(name) or False)
    monkeypatch.setattr(plugin, "start_loading", lambda bv, name: touched.append(name))
    _saved_path(view, path)
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    plugin.reload_trace_command(view)
    assert "not a local absolute path" in bn.message_boxes[-1]["text"]
    assert len(bn.message_boxes) == 1 and touched == [] and not bn.BackgroundTaskThread.started


# -- a damaged saved slide -----------------------------------------------------------------------


def test_a_damaged_saved_slide_is_inferred_again(bn, slid_view, trace):
    """A saved slide that is not a number used to be reported as restored, skip inference and be saved as 0."""
    from trace_replay.core.source import fingerprint

    with open(trace, "rb") as handle:
        key = fingerprint(handle)
    slid_view.metadata[adapter.METADATA_KEY] = json.dumps(
        {"format": 1, "traces": {key: {"path": trace, "slide": "0x0ff0000", "used": 1,
                                       "bookmarks": {"format": 1, "bookmarks": [[4, "kept"]]}}}, "last": key})
    session = loaded(bn, slid_view, trace)
    assert session.address_map.slide == 0x10000000 - 0x400000  # inferred, as with no saved state
    assert not bn.logged("info", "(saved)") and bn.logged("info", "binary address = trace address + 0xfc00000")
    assert session.bookmarks.note(4) == "kept"  # the saved bookmarks still apply
    assert adapter.remembered(slid_view, key)["slide"] == 0x10000000 - 0x400000  # and the good slide is saved
    adapter.CONTROLLER.detach(slid_view)
    session = loaded(bn, slid_view, trace)
    assert session.address_map.slide == 0x10000000 - 0x400000 and bn.logged("info", "(saved)")
