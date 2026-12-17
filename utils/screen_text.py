"""Reads the text the user can see in the front window, through the macOS Accessibility API.

Every request goes to another process, so speed comes from sending few requests: several attributes per request,
only the visible part of text areas, and one search call for web pages. A deadline bounds slow apps.
"""
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import ApplicationServices as AX
from AppKit import NSRunningApplication, NSWorkspace

logger = logging.getLogger("ctrlspeak.screen")

DEADLINE_SECONDS = 0.15  # whole snapshot
REQUEST_TIMEOUT_SECONDS = 0.05  # one request to a hung app
MAX_WEB_NODES = 400
CURSOR_WINDOW_CHARS = 2000  # read this much text around the cursor
MAX_TEXT_CHARS = 4000  # per element
MAX_WINDOW_CHARS = 16000  # whole snapshot

PRIVATE_APPS = {
    "com.1password.1password", "com.agilebits.onepassword7", "com.bitwarden.desktop", "com.apple.Passwords",
    "com.apple.keychainaccess", "com.dashlane.dashlanephonefinal", "org.keepassxc.keepassxc",
}
# Controls and decoration: no names inside, and menus are large.
SKIP_ROLES = {"AXMenuBar", "AXMenu", "AXScrollBar", "AXImage", "AXSlider", "AXProgressIndicator", "AXValueIndicator"}
VALUE_ROLES = {"AXStaticText", "AXHeading", "AXLink", "AXCell"}
TEXT_AREA_ROLES = {"AXTextArea", "AXTextField", "AXComboBox"}


@dataclass
class ScreenText:
    """Text by how likely the user is to talk about it."""
    app: str = ""
    selected: str = ""
    near_cursor: str = ""
    title: str = ""
    window: List[str] = field(default_factory=list)
    complete: bool = True


def _read(element, *names) -> list:
    AX.AXUIElementSetMessagingTimeout(element, REQUEST_TIMEOUT_SECONDS)
    error, values = AX.AXUIElementCopyMultipleAttributeValues(element, list(names), 0, None)
    if error or values is None:
        return [None] * len(names)
    # A missing attribute comes back as an AXValue that wraps an error code.
    return [None if _is_error(v) else v for v in values]


def _is_error(value) -> bool:
    return AX.CFGetTypeID(value) == AX.AXValueGetTypeID() and AX.AXValueGetType(value) == AX.kAXValueAXErrorType


def _ask(element, name, parameter):
    error, value = AX.AXUIElementCopyParameterizedAttributeValue(element, name, parameter, None)
    return None if error else value


def _text(value) -> str:
    return str(value)[:MAX_TEXT_CHARS].strip() if isinstance(value, str) else ""


def _range(value) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    ok, result = AX.AXValueGetValue(value, AX.kAXValueCFRangeType, None)
    return tuple(result) if ok else None


def _text_near_cursor(element, visible, selection) -> str:
    """The visible text around the cursor. Never asks for a whole document: terminals can hold 700,000 characters."""
    start, length = visible or (0, 0)
    end = start + length
    if selection:
        cursor = selection[0]
        low, high = cursor - CURSOR_WINDOW_CHARS * 3 // 4, cursor + CURSOR_WINDOW_CHARS // 4
        if not length:
            start, end = max(0, low), high
        elif start <= cursor <= end:
            start, end = max(start, low), min(end, high)
    if end - start > CURSOR_WINDOW_CHARS:
        start = end - CURSOR_WINDOW_CHARS  # terminals: the newest text is at the bottom
    if end <= start:
        return ""
    return _text(_ask(element, "AXStringForRange", AX.AXValueCreate(AX.kAXValueCFRangeType, (start, end - start))))


def _web_text(area, deadline, room) -> Tuple[List[str], bool]:
    """Visible text of a web page. The browser does the search, so there is no tree to walk."""
    query = {
        "AXDirection": "AXDirectionNext", "AXResultsLimit": MAX_WEB_NODES, "AXVisibleOnly": True,
        "AXImmediateDescendantsOnly": False, "AXSearchKey": "AXStaticTextSearchKey",
    }
    texts = []
    for node in _ask(area, "AXUIElementsForSearchPredicate", query) or []:
        if time.perf_counter() > deadline or room <= 0:
            return texts, False
        AX.AXUIElementSetMessagingTimeout(node, REQUEST_TIMEOUT_SECONDS)
        error, value = AX.AXUIElementCopyAttributeValue(node, "AXValue", None)
        if not error and _text(value):
            texts.append(_text(value))
            room -= len(texts[-1])
    return texts, True


def _window_text(window, focused, deadline) -> Tuple[List[str], bool]:
    """Breadth-first walk: the text near the top of the tree arrives first if the deadline cuts it short."""
    texts, queue, size = [], deque([window]), 0
    while queue:
        if time.perf_counter() > deadline or size > MAX_WINDOW_CHARS:
            return texts, False
        node = queue.popleft()
        role, subrole, title, description, children = _read(
            node, "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXChildren")
        if role in SKIP_ROLES or subrole == "AXSecureTextField":
            continue
        if role == "AXWebArea":
            found, complete = _web_text(node, deadline, MAX_WINDOW_CHARS - size)
            texts.extend(found)
            size += sum(map(len, found))
            if not complete:
                return texts, False
            continue
        # The value comes in a second request: a text area's value is the whole document, so ask for its visible part.
        value = ""
        if role in VALUE_ROLES:
            value = _text(_read(node, "AXValue")[0])
        elif role in TEXT_AREA_ROLES and node != focused:  # the focused field is read separately
            visible, selection = _read(node, "AXVisibleCharacterRange", "AXSelectedTextRange")
            value = _text_near_cursor(node, _range(visible), _range(selection))
        found = [t for t in (_text(title), value, _text(description)) if t]
        texts.extend(found)
        size += sum(map(len, found))
        if children is not None:
            queue.extend(children)
    return texts, True


def _front_app():
    """The app that has keyboard focus. NSWorkspace can be stale without a Cocoa run loop, so it is only the fallback.

    No timeout here: setting one on the system-wide element would change it for the whole process.
    """
    for _ in range(2):  # the first request of a process can fail
        error, app = AX.AXUIElementCopyAttributeValue(AX.AXUIElementCreateSystemWide(), "AXFocusedApplication", None)
        if not error and app is not None:
            return app
    front = NSWorkspace.sharedWorkspace().frontmostApplication()
    return AX.AXUIElementCreateApplication(front.processIdentifier()) if front else None


def _wake_electron(app, running_app):
    """Electron apps build their accessibility tree only when asked."""
    bundle = running_app.bundleURL()
    if bundle and os.path.isdir(os.path.join(bundle.path(), "Contents/Frameworks/Electron Framework.framework")):
        AX.AXUIElementSetAttributeValue(app, "AXManualAccessibility", True)


def read_screen_text(deadline_seconds: float = DEADLINE_SECONDS) -> Optional[ScreenText]:
    """One snapshot of the front window, or None when there is nothing to read or the app is private."""
    deadline = time.perf_counter() + deadline_seconds
    app = _front_app()
    if app is None:
        return None
    error, pid = AX.AXUIElementGetPid(app, None)
    running_app = None if error else NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
    if running_app is None or running_app.bundleIdentifier() in PRIVATE_APPS:
        return None
    _wake_electron(app, running_app)

    window, main_window, focused = _read(app, "AXFocusedWindow", "AXMainWindow", "AXFocusedUIElement")
    window = window or main_window
    result = ScreenText(app=str(running_app.bundleIdentifier()))
    if focused is not None:
        role, subrole = _read(focused, "AXRole", "AXSubrole")
        if subrole == "AXSecureTextField":
            return None
        selected, selection, visible = _read(
            focused, "AXSelectedText", "AXSelectedTextRange", "AXVisibleCharacterRange")
        result.selected = _text(selected)
        if role in TEXT_AREA_ROLES:
            result.near_cursor = _text_near_cursor(focused, _range(visible), _range(selection))
    if window is not None:
        result.title = _text(_read(window, "AXTitle")[0])
        result.window, result.complete = _window_text(window, focused, deadline)
    return result
