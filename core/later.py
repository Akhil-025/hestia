"""
core/later.py

Work that takes long doesn't keep you waiting: what isn't ready after a few seconds goes on in the background, and the result
comes to your Hestia inbox.
"""
from __future__ import annotations

import contextvars
import logging
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

#: Abilities that can take longer than a conversation should wait.
SLOW = frozenset({"orpheus_soundscape", "hephaestus_topology", "hephaestus_optimize_design", "hephaestus_uncertainty", "hephaestus_pareto", "hephaestus_run_simulation", "hephaestus_mesh_part",
                  "hephaestus_analyse_object", "iris_transcribe", "iris_watch_video", "soteria_scan"})
WAIT = 8.0
_gate = threading.Lock()                      # one long calculation at a time


def run(fn: Callable[[], Any], label: str, deliver: Optional[Callable[[str, str], None]], wait: Optional[float] = None) -> Any:
    """Do something now, or go on with it in the background.

    Args:
        fn (Callable[[], Any]): The work; its result is a response dict.
        label (str): Your request, for the message.
        deliver (Optional[Callable[[str, str], None]]): Gets the request and the finished text. Without it, the work is waited for.
        wait (Optional[float]): Seconds to wait first. Defaults to ``WAIT``.

    Returns:
        Any: The result, or a response that says it goes on.

    Raises:
        Exception: Whatever the work raises while it is waited for.
    """
    if deliver is None:
        return fn()
    box: dict[str, Any] = {}
    done, handed = threading.Event(), threading.Event()

    def work() -> None:
        """Do it and hand the result over when nobody waits any more."""
        try:
            with _gate:
                box["out"] = fn()
        except Exception as exc:
            box["error"] = exc
        done.set()
        if not handed.wait(0.5):
            return
        try:
            out = box.get("out")
            text = str(out.get("response") or "") if isinstance(out, dict) else str(out or "")
            if "error" in box:
                logger.error("Background work failed: %s", label, exc_info=box["error"])
                text = "That didn't work. The log has the details."
            deliver(label, text or "It is finished.")
        except Exception:
            logger.exception("The result of %r could not be delivered.", label)

    ctx = contextvars.copy_context()
    threading.Thread(target=lambda: ctx.run(work), name="later", daemon=True).start()
    started = time.monotonic()
    if done.wait(WAIT if wait is None else wait):
        if "error" in box:
            raise box["error"]
        return box["out"]
    handed.set()
    logger.info("%r goes on in the background after %.0f s.", label, time.monotonic() - started)
    return {"response": "This takes a little longer, so I go on in the background. The result comes to your Hestia inbox: ask \"what needs my attention\".", "data": {"status": "working"}, "confidence": 0.9}
