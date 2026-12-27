"""
core/crdt.py

A list that several devices can change at the same time, also offline, and that ends up the same everywhere without asking
a server who was first (a last-writer-wins map with version vectors).

Every change carries a stamp: the time, a counter and the device. The later stamp wins, for each field on its own. A change
also says which stamp it was made on; when two people changed the same text without seeing each other's change, the text
that loses is kept beside the winner under ``other`` instead of disappearing. ``static/board.js`` follows the same rules.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Iterable

Stamp = tuple[int, int, str]


def read(stamp: str) -> Stamp:
    """A stamp in parts.

    Args:
        stamp (str): ``time-counter-device``.

    Returns:
        Stamp: Comparable parts.
    """
    t, c, d = str(stamp).split("-", 2)
    return int(t), int(c), d


class Board:
    """One device's copy."""

    def __init__(self, device: str, rows: Iterable[dict] = (), clock: Callable[[], float] = time.time) -> None:
        """Load a copy.

        Args:
            device (str): Its name, unique among the devices.
            rows (Iterable[dict]): Changes known already. Optional.
            clock (Callable[[], float]): The time. Defaults to the system's.
        """
        self.device, self._clock, self._t, self._c = device, clock, 0, 0
        self.fields: dict[tuple[str, str], dict] = {}
        self.merge(rows)

    def _stamp(self) -> str:
        """A stamp later than every stamp seen, even if this device's clock is slow.

        Returns:
            str: A stamp later than every stamp seen, even if this device's clock is slow.
        """
        now = int(self._clock() * 1000)
        self._t, self._c = (now, 0) if now > self._t else (self._t, self._c + 1)
        return f"{self._t}-{self._c}-{self.device}"

    def set(self, item: str, field: str, value: Any) -> dict:
        """Change a field.

        Args:
            item (str): The mark of the entry.
            field (str): The field; ``gone`` set to true deletes the item.
            value (Any): Its value.

        Returns:
            dict: The change, to send to the others.
        """
        old = self.fields.get((item, field))
        row = {"item": item, "field": field, "value": value, "stamp": self._stamp(), "on": old["stamp"] if old else ""}
        self.fields[(item, field)] = row
        return row

    def merge(self, rows: Iterable[dict]) -> int:
        """Take in changes; the order and repeats don't matter.

        Args:
            rows (Iterable[dict]): The changes.

        Returns:
            int: How many fields changed here.
        """
        n = 0
        for r in rows:
            k, new = (str(r["item"]), str(r["field"])), read(r["stamp"])
            if new[:2] > (self._t, self._c):
                self._t, self._c = new[:2]
            old = self.fields.get(k)
            if old is None:
                self.fields[k] = dict(r)
                n += 1
                continue
            have = read(old["stamp"])
            if new == have:
                if r.get("other") and not old.get("other"):
                    old["other"] = r["other"]
                    n += 1
                continue
            win, lose = (dict(r), old) if new > have else (old, r)
            if k[1] == "text" and win.get("on") != lose["stamp"] and win["value"] != lose["value"] and read(lose["stamp"])[2] != read(win["stamp"])[2] and self._apart(win, lose):
                win["other"] = max([x for x in (win.get("other"), lose["value"]) if x], key=str)      # the same choice on every device
            if win is not old or win.get("other") != old.get("other"):
                self.fields[k] = win
                n += 1
        return n

    @staticmethod
    def _apart(win: dict, lose: dict) -> bool:
        """Whether two changes were made without knowing each other.

        Args:
            win (dict): The later change.
            lose (dict): The earlier one.

        Returns:
            bool: True when the later one was made on something older than the earlier one.
        """
        return not win.get("on") or read(win["on"]) < read(lose["stamp"])

    def seen(self) -> dict[str, str]:
        """The newest stamp known from each device (the version vector).

        Returns:
            dict[str, str]: Device to stamp.
        """
        out: dict[str, str] = {}
        for r in self.fields.values():
            d = read(r["stamp"])[2]
            if d not in out or read(out[d]) < read(r["stamp"]):
                out[d] = r["stamp"]
        return out

    def since(self, seen: dict[str, str]) -> list[dict]:
        """What another copy doesn't have yet.

        Args:
            seen (dict[str, str]): Its version vector.

        Returns:
            list[dict]: The changes.
        """
        def new(r: dict) -> bool:
            """Whether the other copy lacks a change.

            Args:
                r (dict): The change.

            Returns:
                bool: True if so.
            """
            d = read(r["stamp"])[2]
            return d not in seen or read(seen[d]) < read(r["stamp"]) or bool(r.get("other"))
        return [r for r in self.fields.values() if new(r)]

    def items(self) -> list[dict]:
        """The list as you see it.

        Returns:
            list[dict]: Items that weren't deleted, oldest first.
        """
        out: dict[str, dict] = {}
        for (item, field), r in self.fields.items():
            d = out.setdefault(item, {"id": item})
            d[field] = r["value"]
            if r.get("other"):
                d["other"] = r["other"]
        return sorted((d for d in out.values() if not d.get("gone") and d.get("text")), key=lambda d: (d.get("made") or 0, d["id"]))
