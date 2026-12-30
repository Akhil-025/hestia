"""
modules/tethys/hands/view.py

What a window looks like to Hestia, and how that travels from one device to another. Standard library only: this file also runs on your
other computers.
"""
from __future__ import annotations

from dataclasses import astuple, dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Item:
    """Something in a window: a button, a field, a text."""

    kind: str
    name: str
    x: int = 0                  # the middle, in pixels of the screen
    y: int = 0
    w: int = 0
    h: int = 0
    secret: bool = False        # a password field
    value: str = ""
    focused: bool = False
    state: str = ""             # "on", "off" or "selected"


@dataclass
class View:
    """A window as Hestia sees it."""

    title: str
    app: str = ""
    items: list[Item] = field(default_factory=list)
    id: object = None

    @property
    def focus(self) -> Optional[Item]:
        """Where typing would go.

        Returns:
            Optional[Item]: The item with the keyboard, if it is known.
        """
        return next((i for i in self.items if i.focused), None)

    @property
    def words(self) -> list[str]:
        """The texts that aren't controls, such as the question of a dialog.

        Returns:
            list[str]: The texts.
        """
        return [i.name for i in self.items if i.kind == "text"]


def pack(view: View, most: int = 260) -> dict:
    """A window as plain data.

    Args:
        view (View): The window.
        most (int): How many things at most. Defaults to ``260``.

    Returns:
        dict: ``title``, ``app``, ``id`` and ``items``, each a list of its values. A password field never carries a value.
    """
    return {"title": view.title, "app": view.app, "id": view.id, "items": [[*astuple(i)[:7], "" if i.secret else i.value[:400], i.focused, i.state] for i in view.items[:most]]}


def unpack(d: dict) -> View:
    """The window that ``pack`` made, checked, because it comes from another device.

    Args:
        d (dict): The data.

    Returns:
        View: The window.
    """
    def item(x: Any) -> Optional[Item]:
        """One thing.

        Args:
            x (Any): Its values.

        Returns:
            Optional[Item]: It, or None when the values make no sense.
        """
        try:
            return Item(str(x[0])[:20], str(x[1])[:200], int(x[2]), int(x[3]), int(x[4]), int(x[5]), bool(x[6]), str(x[7])[:400], bool(x[8]), str(x[9])[:10])
        except (IndexError, TypeError, ValueError):
            return None
    rows = d.get("items") if isinstance(d.get("items"), list) else []
    return View(str(d.get("title") or "")[:300], str(d.get("app") or "")[:100], [i for i in map(item, rows[:600]) if i is not None], d.get("id"))
