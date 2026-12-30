"""
core/device_words.py

Which words mean one of your devices.

"Lock my desktop" is an errand for a desktop only if one is connected; otherwise it belongs to Tethys, and "turn off the
TV" belongs to the house. The device hub keeps this list up to date, and the phrases in ``modules/hestia/devices.py`` ask it.
"""
from __future__ import annotations

import re

#: Every word for a kind of device.
KINDS = {
    "phone": "phone", "mobile": "phone", "cell": "phone", "cellphone": "phone", "smartphone": "phone", "iphone": "phone", "android": "phone",
    "ipad": "tablet", "tablet": "tablet", "tab": "tablet",
    "tv": "tv", "television": "tv", "telly": "tv",
    "laptop": "laptop", "macbook": "laptop", "notebook": "laptop",
    "desktop": "desktop", "pc": "desktop", "imac": "desktop", "computer": "computer",
}

_names: list[tuple[str, str, bool]] = []
_hub_kind = "laptop"


def names(rows: list[tuple[str, str, bool]]) -> None:
    """Keep the connected devices.

    Args:
        rows (list[tuple[str, str, bool]]): Name, kind, and whether the companion runs on it.
    """
    _names[:] = [(n.lower(), k, c) for n, k, c in rows]


def hub(kind: str) -> None:
    """Say what the hub itself runs on, so that "my laptop" can keep meaning this computer.

    Args:
        kind (str): ``laptop`` or ``desktop``.
    """
    global _hub_kind
    _hub_kind = kind


def hub_kind() -> str:
    """What the hub itself runs on.

    Returns:
        str: ``laptop`` or ``desktop``.
    """
    return _hub_kind


def plain(words: str) -> str:
    """A device's name without "my" and "the".

    Args:
        words (str): Such as "my work laptop".

    Returns:
        str: Such as "work laptop".
    """
    return " ".join(re.sub(r"\b(?:my|the|our)\b|['’]s\b", " ", str(words or "").lower()).split())


def named_in(text: str) -> str:
    """The device a whole request is about, when nothing says which of its words are the name.

    Args:
        text (str): Such as "how much battery does my phone have".

    Returns:
        str: Such as "phone"; the longest connected name first, then a kind of device, else "".
    """
    t = f" {plain(text)} "
    for n in sorted((n for n, _, _ in _names), key=len, reverse=True):
        if f" {n} " in t:
            return n
    return next((w for w in re.findall(r"[a-z]+", t) if w in KINDS), "")


def is_device(words: str) -> bool:
    """Whether some words mean a device, connected or not.

    Args:
        words (str): The words.

    Returns:
        bool: True for a kind of device or a connected device's name.
    """
    w = plain(words)
    return bool(w) and (w in KINDS or any(w == n for n, _, _ in _names))


def means(words: str, errand: bool = False) -> bool:
    """Whether some words mean a connected device.

    Args:
        words (str): The words.
        errand (bool): Only devices that can carry out errands, and not this computer. Defaults to ``False``.

    Returns:
        bool: True if so.
    """
    w = plain(words)
    rows = [(n, k) for n, k, c in _names if c or not errand]
    if any(w == n for n, _ in rows):
        return True
    kind = KINDS.get(w)
    if kind is None or (errand and kind in ("computer", _hub_kind)):
        return False
    return any(k == kind for _, k in rows)


def connected() -> list[tuple[str, str, bool]]:
    """The connected devices.

    Returns:
        list[tuple[str, str, bool]]: Name in small letters, kind, and whether the companion runs on it.
    """
    return list(_names)
