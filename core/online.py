"""
core/online.py

Whether this computer reaches the internet at all, so that "I couldn't ask" is never said as "there is nothing".
"""
from __future__ import annotations

import socket
import threading
import time
import urllib.request

_lock = threading.Lock()
_last: tuple[float, bool] = (0.0, False)


def offline(remember: float = 20.0) -> bool:
    """Whether no well-known server answers.

    Args:
        remember (float): How many seconds an answer stays valid. Defaults to ``20``.

    Returns:
        bool: True when there seems to be no internet.
    """
    global _last
    with _lock:
        at, was = _last
        if at and time.monotonic() - at < remember:
            return was
        gone = not any(urllib.request.getproxies().get(k) for k in ("https", "http"))              # behind a proxy only the proxy is reached directly
        for host in ("www.google.com", "one.one.one.one") if gone else ():
            try:
                with socket.create_connection((host, 443), timeout=1.5):
                    gone = False
                    break
            except OSError:
                continue
        _last = (time.monotonic(), gone)
        return gone
