"""
core/awake.py

Keeps the computer Hestia runs on from falling asleep by itself, so your other devices can always reach it. The screen may
still switch off. Closing a laptop's lid, or an empty battery, still puts it to sleep.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)


def keep_awake() -> Optional[Any]:
    """Ask the system not to sleep while this process runs.

    Returns:
        Optional[Any]: Something to hold on to, or None when the system offers no way.
    """
    try:
        if os.name == "nt":
            stop = threading.Event()

            def hold() -> None:
                """Hold the request; Windows ties it to the thread that made it."""
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)           # type: ignore[attr-defined]
                stop.wait()
            threading.Thread(target=hold, name="hestia-awake", daemon=True).start()
            logger.info("This computer won't go to sleep by itself while Hestia runs.")
            return stop
        cmd = ["caffeinate", "-i", "-w", str(os.getpid())] if sys.platform == "darwin" else ["systemd-inhibit", "--what=idle:sleep", "--who=Hestia", "--why=Your devices use it", "tail", f"--pid={os.getpid()}", "-f", "/dev/null"]
        if shutil.which(cmd[0]) is None:
            return None
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        logger.info("This computer won't go to sleep by itself while Hestia runs.")
        return p
    except OSError:
        logger.warning("Sleep couldn't be held off.", exc_info=True)
        return None
