"""
core/resources.py

Keeps Hestia's background work from slowing the computer down: how busy it is, and how many heavy things may run at once.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

DEFAULTS = {"max_cpu": 85.0, "min_free_ram_gb": 1.0, "min_free_disk_gb": 2.0, "min_battery": 25.0, "min_free_vram_gb": 0.5, "heavy": 1, "network": 6}


def gpu() -> Optional[dict]:
    """The graphics card.

    Returns:
        Optional[dict]: ``name``, ``used`` percent, ``free_gb``, ``total_gb`` and ``celsius``; None without an NVIDIA card.
    """
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.free,memory.total,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, encoding="utf-8", errors="replace").stdout
        name, used, free, total, temp = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"name": name, "used": float(used), "free_gb": round(float(free) / 1024, 1), "total_gb": round(float(total) / 1024, 1), "celsius": float(temp)}
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def idle() -> Optional[float]:
    """How long nobody has touched keyboard and mouse.

    Returns:
        Optional[float]: Seconds; None where it can't be known.
    """
    import ctypes
    import sys
    if sys.platform != "win32":
        return None

    class Last(ctypes.Structure):
        """What Windows fills in."""

        _fields_ = [("size", ctypes.c_uint), ("time", ctypes.c_uint)]
    x = Last(ctypes.sizeof(Last), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(x)):
        return None
    return ((ctypes.windll.kernel32.GetTickCount() - x.time) & 0xFFFFFFFF) / 1000


class Resources:
    """How busy the computer is, and the limits for heavy work."""

    def __init__(self, config: Optional[dict] = None) -> None:
        """Set the limits.

        Args:
            config (Optional[dict]): The ``resources:`` section. Optional.
        """
        self.limits = {**DEFAULTS, **{k: v for k, v in (config or {}).items() if k in DEFAULTS}}
        self._slots = {k: threading.BoundedSemaphore(max(1, int(self.limits[k]))) for k in ("heavy", "network")}
        self._seen: tuple[float, dict] = (0.0, {})
        self._lock = threading.Lock()

    def now(self) -> dict:
        """The computer's state, at most ten seconds old.

        Returns:
            dict: ``cpu``, ``free_ram_gb``, ``free_disk_gb``, ``battery``, ``plugged``, ``celsius`` and ``gpu``, as far as known.
        """
        import psutil
        with self._lock:
            if time.monotonic() - self._seen[0] < 10 and self._seen[1]:
                return self._seen[1]
            out: dict[str, Any] = {"cpu": psutil.cpu_percent(0.2), "free_ram_gb": round(psutil.virtual_memory().available / 1e9, 1), "free_disk_gb": round(shutil.disk_usage(".").free / 1e9, 1)}
            try:
                b = psutil.sensors_battery()
                if b is not None:
                    out.update(battery=round(b.percent), plugged=bool(b.power_plugged))
                hot = [t.current for v in getattr(psutil, "sensors_temperatures", dict)().values() for t in v if t.current]
                if hot:
                    out["celsius"] = round(max(hot))
            except (OSError, RuntimeError, AttributeError):
                pass
            card = gpu()
            if card:
                out["gpu"] = card
            self._seen = (time.monotonic(), out)
            return out

    def busy(self) -> str:
        """Why background work should wait.

        Returns:
            str: The reason, or empty to go on.
        """
        n, lim = self.now(), self.limits
        if n["cpu"] > lim["max_cpu"]:
            return f"the processor is at {n['cpu']:.0f}%"
        if n["free_ram_gb"] < lim["min_free_ram_gb"]:
            return f"only {n['free_ram_gb']} GB of memory is free"
        if n["free_disk_gb"] < lim["min_free_disk_gb"]:
            return f"only {n['free_disk_gb']} GB of disk is free"
        if n.get("battery") is not None and not n.get("plugged") and n["battery"] < lim["min_battery"]:
            return f"the battery is at {n['battery']}%"
        # A full card alone says little: Hestia's own language model fills a small one while it does nothing.
        if n.get("gpu") and n["gpu"]["free_gb"] < lim["min_free_vram_gb"] and n["gpu"].get("used", 100.0) >= 50:
            return f"the graphics card has {n['gpu']['free_gb']} GB free"
        return ""

    @contextmanager
    def slot(self, what: str = "heavy", wait: float = 600.0) -> Iterator[None]:
        """Hold one of the places for heavy or network work.

        Args:
            what (str): ``heavy`` or ``network``. Defaults to ``'heavy'``.
            wait (float): Seconds to wait for a place. Defaults to ``600.0``.

        Yields:
            None: Nothing.

        Raises:
            TimeoutError: When no place became free.
        """
        if not self._slots[what].acquire(timeout=wait):
            raise TimeoutError(f"Too much {what} work is running")
        try:
            yield
        finally:
            self._slots[what].release()
