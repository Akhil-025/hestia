"""
core/ack.py

"On it." A person says something at once when an answer takes a while, and so does Hestia: only when nothing came within about a
second, once per request, and never when the answer is already there.
"""
from __future__ import annotations

import itertools
import threading
from typing import Callable, Optional

WORDS = ("On it.", "One moment.", "Let me see.", "Working on it.")
_next = itertools.cycle(WORDS)


def words() -> str:
    """The next thing to say.

    Returns:
        str: Such as "On it."
    """
    return next(_next)


class Ack:
    """Speaks after a while unless it is called off."""

    def __init__(self, say: Callable[[str], None], after: float) -> None:
        """Start waiting.

        Args:
            say (Callable[[str], None]): Speaks without stopping anything else.
            after (float): Seconds to wait; 0 for never.
        """
        self.said: Optional[str] = None
        self._say, self._lock, self._off = say, threading.Lock(), False
        self._timer = threading.Timer(after, self._go) if after and after > 0 else None
        if self._timer is not None:
            self._timer.daemon = True
            self._timer.start()

    def _go(self) -> None:
        """Speak, unless the answer came in this very moment."""
        with self._lock:
            if self._off:
                return
            self.said = words()
            self._say(self.said)

    def off(self) -> bool:
        """The answer is there.

        Returns:
            bool: Whether something was said before.
        """
        if self._timer is not None:
            self._timer.cancel()
        with self._lock:
            self._off = True
        return self.said is not None
