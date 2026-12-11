"""A small stand-in for the parts of ``binaryninjaui`` Tenet Trace Explorer uses (tests only).

Derived from the suite's plugin-devkit ``fake_binaryninjaui`` template (``UIAction``,
``UIActionHandler``, ``UIActionContext``, ``Menu`` and ``UIContext`` come from it), with
the sidebar classes added: ``SidebarWidget`` (a ``QWidget``), ``SidebarWidgetType``,
``Sidebar`` (the registry ``addSidebarWidgetType`` fills), ``SidebarWidgetLocation`` and
``SidebarContextSensitivity``, plus ``ViewFrame``, ``FileContext`` and
``UIContextNotification``.  Like the real
module it refuses to import while ``binaryninja.core_ui_enabled()`` is false;
``binaryninja.reset()`` forgets the imported module, so every test starts with an empty
registry.
"""

from __future__ import annotations

import enum
from typing import Any, Callable, Optional

import binaryninja
from PySide6.QtWidgets import QWidget

FAKE = True

if not binaryninja.core_ui_enabled():
    raise binaryninja.UIPluginInHeadlessError("Cannot load binaryninjaui module from headless context.")


# -- from the plugin-devkit template: actions and menus ------------------------------


class UIActionContext:
    """What an action callback receives; every attribute may be None."""

    def __init__(
        self,
        binaryView: Any = None,
        view: Any = None,
        address: int = 0,
        length: int = 0,
        function: Any = None,
        context: Any = None,
    ) -> None:
        self.binaryView = binaryView
        self.view = view
        self.address = address
        self.length = length
        self.function = function
        self.context = context


class UIAction:
    """An action callback pair; ``registerAction`` adds a name to the global registry."""

    registered: dict[str, Any] = {}

    def __init__(
        self,
        activate: Callable[[UIActionContext], Any] | None = None,
        isValid: Callable[[UIActionContext], bool] | None = None,
    ) -> None:
        if activate is not None and not callable(activate):
            raise TypeError("activate must be callable")
        if isValid is not None and not callable(isValid):
            raise TypeError("isValid must be callable")
        self.activate = activate
        self.isValid = isValid

    @staticmethod
    def registerAction(name: str, keybinding: Any = None) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("an action name must be a non-empty str")
        UIAction.registered[name] = keybinding

    @staticmethod
    def unregisterAction(name: str) -> None:
        UIAction.registered.pop(name, None)

    @staticmethod
    def isActionRegistered(name: str) -> bool:
        return name in UIAction.registered

    @staticmethod
    def getAllRegisteredActions() -> list[str]:
        return sorted(UIAction.registered)


class UIActionHandler:
    """Binds registered action names to :class:`UIAction` callbacks."""

    _global: UIActionHandler | None = None

    def __init__(self) -> None:
        self.bindings: dict[str, UIAction] = {}

    @staticmethod
    def globalActions() -> UIActionHandler:
        if UIActionHandler._global is None:
            UIActionHandler._global = UIActionHandler()
        return UIActionHandler._global

    def bindAction(self, name: str, action: UIAction) -> None:
        if name not in UIAction.registered:
            raise KeyError(f"{name!r} is not a registered action; call UIAction.registerAction first")
        if not isinstance(action, UIAction):
            raise TypeError("bindAction needs a UIAction")
        self.bindings[name] = action

    def unbindAction(self, name: str) -> None:
        self.bindings.pop(name, None)

    def isBoundAction(self, name: str) -> bool:
        return name in self.bindings

    def isValidAction(self, name: str, context: UIActionContext | None = None) -> bool:
        action = self.bindings.get(name)
        if action is None:
            return False
        if action.isValid is None:
            return True
        return bool(action.isValid(context if context is not None else UIActionContext()))

    def executeAction(self, name: str, context: UIActionContext | None = None) -> bool:
        """Run a bound action the way the UI does (only when ``isValid`` accepts the context)."""
        context = context if context is not None else UIActionContext()
        if not self.isValidAction(name, context):
            return False
        action = self.bindings[name]
        if action.activate is not None:
            action.activate(context)
        return True


class Menu:
    """A menu: ``mainMenu(title)`` returns the shared main menu of that title."""

    _main: dict[str, Menu] = {}

    def __init__(self) -> None:
        self.actions: list[tuple[str, str, int]] = []

    @staticmethod
    def mainMenu(title: str) -> Menu:
        return Menu._main.setdefault(title, Menu())

    def addAction(self, name: str, group: str = "", priority: int = 0) -> None:
        if name not in UIAction.registered:
            raise KeyError(f"{name!r} is not a registered action")
        self.actions = [entry for entry in self.actions if entry[0] != name] + [(name, group, priority)]

    def removeAction(self, name: str) -> None:
        self.actions = [entry for entry in self.actions if entry[0] != name]

    def action_names(self) -> list[str]:
        """Test helper: the names of the actions in this menu, in the order they were added."""
        return [entry[0] for entry in self.actions]


# -- sidebars, views and notifications -----------------------------------------------


class SidebarWidgetLocation(enum.Enum):
    LeftContent = 0
    RightContent = 3


class SidebarContextSensitivity(enum.Enum):
    SelfManagedSidebarContext = 0
    PerViewTypeSidebarContext = 1


class SidebarWidget(QWidget):
    """Sidebar widgets derive from this; it carries a title."""

    def __init__(self, name: str) -> None:
        QWidget.__init__(self)
        self._title = name

    def title(self) -> str:
        return self._title


class SidebarWidgetType:
    def __init__(self, icon: Any, name: str) -> None:
        self._icon = icon
        self._name = name

    def name(self) -> str:
        return self._name

    def icon(self) -> Any:
        return self._icon


class Sidebar:
    types: list = []

    @staticmethod
    def addSidebarWidgetType(widget_type: SidebarWidgetType) -> None:  # noqa: N802 (real name)
        if not isinstance(widget_type, SidebarWidgetType):
            raise TypeError("addSidebarWidgetType needs a SidebarWidgetType")
        Sidebar.types.append(widget_type)


class _ViewInterface:
    def __init__(self, data: Any) -> None:
        self._data = data

    def getData(self) -> Any:  # noqa: N802
        return self._data


class ViewFrame:
    """What ``notifyViewChanged`` receives: the frame of the view on screen."""

    def __init__(self, data: Any) -> None:
        self._data = data

    def getCurrentViewInterface(self) -> _ViewInterface:  # noqa: N802
        return _ViewInterface(self._data)


class UIContextNotification:
    """Base class of UI event listeners (registered with ``UIContext.registerNotification``)."""

    def __init__(self) -> None:
        pass

    def OnAfterCloseFile(self, context: Any, file: Any, frame: Any) -> None:  # noqa: N802
        pass


class FileContext:
    """An open file in the UI; ``getMetadata()`` gives its ``FileMetadata``."""

    def __init__(self, metadata: Any) -> None:
        self._metadata = metadata

    def getMetadata(self) -> Any:  # noqa: N802
        return self._metadata


class UIContext:
    """The UI window context; tests set ``UIContext.active`` to simulate an open window."""

    active: Optional["UIContext"] = None
    notifications: list = []

    def __init__(self, frame: Optional[ViewFrame] = None) -> None:
        self._frame = frame

    @staticmethod
    def activeContext() -> Optional["UIContext"]:  # noqa: N802
        return UIContext.active

    @staticmethod
    def registerNotification(notification: UIContextNotification) -> None:  # noqa: N802
        if not isinstance(notification, UIContextNotification):
            raise TypeError("registerNotification needs a UIContextNotification")
        UIContext.notifications.append(notification)

    @staticmethod
    def unregisterNotification(notification: UIContextNotification) -> None:  # noqa: N802
        if notification in UIContext.notifications:
            UIContext.notifications.remove(notification)

    def getCurrentViewFrame(self) -> Optional[ViewFrame]:  # noqa: N802
        return self._frame
