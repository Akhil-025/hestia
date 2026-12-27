"""
core/stream_stt.py

Shows what you say while you are still speaking. Whisper only reads whole recordings, so the growing recording is read again
and again; words that two readings in a row agree on are taken as certain, and the rest may still change.
"""
from __future__ import annotations

import re
from typing import Any, Callable


def agreed(a: list[str], b: list[str]) -> int:
    """How many words two readings share from the start.

    Args:
        a (list[str]): One reading.
        b (list[str]): The next.

    Returns:
        int: The number; capitals and punctuation don't count.
    """
    n = 0
    for x, y in zip(a, b):
        if re.sub(r"\W", "", x).lower() != re.sub(r"\W", "", y).lower():
            break
        n += 1
    return n


class Stream:
    """One sentence as it is spoken."""

    def __init__(self, read: Callable[[Any], str]) -> None:
        """Start listening.

        Args:
            read (Callable[[Any], str]): Turns the recording so far into words.
        """
        self._read, self._last, self.sure = read, [], []

    def feed(self, audio: Any) -> tuple[str, str]:
        """Read the recording again.

        Args:
            audio (Any): Everything said so far.

        Returns:
            tuple[str, str]: The certain words and those that may still change.
        """
        now = (self._read(audio) or "").split()
        n = agreed(self._last, now)
        if n > len(self.sure):
            self.sure = now[:n]                              # certain words are never taken back
        self._last = now
        return " ".join(self.sure), " ".join(now[len(self.sure):])
