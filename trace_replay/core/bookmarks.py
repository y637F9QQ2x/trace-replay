"""Bookmarks: named steps of a trace, kept with the analysis database."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Any, Iterator, Optional

__all__ = ("MAX_BOOKMARKS", "MAX_NOTE", "Bookmark", "Bookmarks")

MAX_BOOKMARKS = 10000
MAX_NOTE = 500
FORMAT = 1


@dataclass(frozen=True)
class Bookmark:
    step: int
    note: str = ""


def _clean_note(note: Any) -> str:
    text = " ".join(str(note).split())
    return text[:MAX_NOTE]


class Bookmarks:
    """A sorted set of bookmarked steps, each with a note.

    After :meth:`from_json`, ``skipped`` is the number of saved entries that were not read,
    ``unread`` those of them that are well formed (a step past the trace or past
    :data:`MAX_BOOKMARKS`, kept so saving can write them back), and ``newer_format`` whether
    the saved bookmarks are in a newer format than this release reads (none are read then).
    """

    def __init__(self, items: Any = ()) -> None:
        self._notes: dict = {}
        self._steps: list = []
        self.skipped = 0
        self.unread: list = []
        self.newer_format = False
        for item in items:
            if isinstance(item, Bookmark):
                self.add(item.step, item.note)
            else:
                self.add(*item)

    def __len__(self) -> int:
        return len(self._steps)

    def __iter__(self) -> Iterator[Bookmark]:
        return iter([Bookmark(step, self._notes[step]) for step in self._steps])

    def __contains__(self, step: object) -> bool:
        return step in self._notes

    def add(self, step: int, note: str = "") -> bool:
        """Bookmark ``step`` (replacing its note); False when the bookmark limit is reached."""
        if type(step) is not int or step < 0:
            raise ValueError("a bookmark needs a step number >= 0")
        if step not in self._notes:
            if len(self._steps) >= MAX_BOOKMARKS:
                return False
            bisect.insort(self._steps, step)
        self._notes[step] = _clean_note(note)
        return True

    def remove(self, step: int) -> bool:
        if step not in self._notes:
            return False
        del self._notes[step]
        self._steps.remove(step)
        return True

    def clear(self) -> None:
        self._notes.clear()
        self._steps.clear()

    def note(self, step: int) -> Optional[str]:
        return self._notes.get(step)

    def next_after(self, step: int) -> Optional[Bookmark]:
        index = bisect.bisect_right(self._steps, step)
        if index == len(self._steps):
            return None
        found = self._steps[index]
        return Bookmark(found, self._notes[found])

    def prev_before(self, step: int) -> Optional[Bookmark]:
        index = bisect.bisect_left(self._steps, step) - 1
        if index < 0:
            return None
        found = self._steps[index]
        return Bookmark(found, self._notes[found])

    def to_json(self) -> dict:
        return {"format": FORMAT, "bookmarks": [[step, self._notes[step]] for step in self._steps]}

    @classmethod
    def from_json(cls, value: Any, step_count: Optional[int] = None) -> "Bookmarks":
        """Bookmarks from :meth:`to_json` output; malformed entries (or steps past ``step_count``) are
        skipped and counted in ``skipped`` (see the class docstring)."""
        result = cls()
        if not isinstance(value, dict):
            return result
        version = value.get("format")
        if version != FORMAT:
            result.newer_format = type(version) is int and version > FORMAT
            return result
        entries = value.get("bookmarks")
        if not isinstance(entries, list):
            return result
        for index, entry in enumerate(entries):
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                result.skipped += 1
                continue
            step, note = entry
            if type(step) is not int or step < 0 or not isinstance(note, str):
                result.skipped += 1
                continue
            if index >= MAX_BOOKMARKS or (step_count is not None and step >= step_count):
                result.skipped += 1
                if step < 1 << 64:
                    result.unread.append([step, _clean_note(note)])
                continue
            result.add(step, note)
        return result
