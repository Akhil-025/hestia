"""
core/light_browser.py

A small browser for reading pages: Obscura (github.com/h4ckf0r0day/obscura, Apache-2.0), a program of its own that you install with
``python scripts/light_browser.py --install``. It runs a page's JavaScript with a fraction of Chromium's memory and ends after each page.

It is young and not complete, so it is never trusted alone: it only reads, and whatever looks unfinished, blocked or odd is read again in
Chromium. Its disguise mode is never used: a site that refuses programs may refuse this one.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
VERSION = "0.2.9"
#: The build with layout. The smaller one without it can't tell hidden text from visible text, and hidden text is where a page puts orders for an AI.
BUILDS: dict[tuple[str, str], tuple[str, str]] = {
    ("windows", "x86_64"): ("obscura-x86_64-windows.zip", "3f0b770e5eee4aa2f3de8c0fff871cab47f5ec3c315312f7659b420acc9554e9"),
    ("linux", "x86_64"): ("obscura-x86_64-linux.tar.gz", "c96b3997f6a9993b113d3f680d4c0799583dace51bc6329803b34d9ec9c71b25"),
    ("linux", "aarch64"): ("obscura-aarch64-linux.tar.gz", "ef709abd0ebe8f1c777c8bf6b143420a9469a4982e3426f3eb626adcf029a527"),
    ("darwin", "aarch64"): ("obscura-aarch64-macos.tar.gz", "4b3dbc9326c935954c6e7f7f119d5e0919b7e9c8647e713f415b87bd036813ca"),
    ("darwin", "x86_64"): ("obscura-x86_64-macos.tar.gz", "0d5a69b6a6cdecb3632df354962fe539f51640b8e0b8f79476a9134ceab817ef"),
}
ADDRESS = "https://github.com/h4ckf0r0day/obscura/releases/download/v{version}/{name}"
FOLDER = Path(__file__).resolve().parents[1] / "data" / "light_browser"
SLOW = 9                                                                         # seconds; when most of five pages took longer, Chromium reads until the next start
SETTLE = 2                                                                       # seconds after loading; pages that fetch their text need them
_MOST = 8_000_000                                                                # bytes that are read from it
_AT_ONCE = 3
#: What a page says instead of its content.
_NOT_YET = re.compile(r"^\W*(?:loading|please wait|just a moment|one moment)\b.{0,80}$|enable javascript|javascript (?:is|must be) (?:disabled|enabled|required)|turn on javascript|"
                      r"security verification|verify(?:ing)? (?:that )?you are (?:a )?human|checking your browser|are you a robot|unusual traffic|access denied|captcha|not able to load the page|something went wrong", re.I | re.S)
#: Only these leave Hestia: her own keys and tokens stay out of a program that runs code of strangers.
_KEEP = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LANG", "LC_ALL", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy")


def build() -> Optional[tuple[str, str]]:
    """The download for this computer.

    Returns:
        Optional[tuple[str, str]]: The file and its SHA-256; None when there is none for it.
    """
    machine = {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    return BUILDS.get((platform.system().lower(), machine))


def program() -> Optional[Path]:
    """Where it is installed.

    Returns:
        Optional[Path]: The program, or None.
    """
    p = FOLDER / VERSION / ("obscura.exe" if sys.platform == "win32" else "obscura")
    return p if p.is_file() else None


class LightBrowser:
    """Reads pages, each in a process of its own."""

    def __init__(self, path: Optional[Path] = None, private: bool = False) -> None:
        """Say which program to use.

        Args:
            path (Optional[Path]): The program; the installed one when left out.
            private (bool): Whether addresses in your own network may be read; only tests do. Defaults to ``False``.
        """
        self._path, self._private = path, private
        self._gate = threading.Semaphore(_AT_ONCE)
        self._lock = threading.Lock()
        self._misses: dict[str, tuple[int, float]] = {}
        self.read = self.passed_on = 0
        self.seconds = 0.0
        self._recent: list[float] = []

    def ready(self) -> bool:
        """Whether it is installed.

        Returns:
            bool: True if so.
        """
        return (self._path or program()) is not None

    def text(self, url: str, max_chars: int = 20_000) -> Optional[str]:
        """The visible text of a page.

        Args:
            url (str): Its address.
            max_chars (int): How many characters at most. Defaults to ``20000``.

        Returns:
            Optional[str]: The text on one line, as Chromium's is given; None when Chromium should read it.
        """
        got = self._ask(url, "JSON.stringify({text:document.body?document.body.innerText:'',url:location.href})")
        text = " ".join(str(got.get("text") or "").split()) if isinstance(got, dict) else ""
        good = len(text) >= 80 and not _NOT_YET.search(text[:1500]) and _web(str((got or {}).get("url") or ""))
        self._count(url, good)
        return text[:max_chars] if good else None

    def elements(self, url: str, selector: str, most: int = 50) -> Optional[list[str]]:
        """The visible text of the elements that fit a CSS selector.

        Args:
            url (str): The page.
            selector (str): Which elements.
            most (int): How many at most. Defaults to ``50``.

        Returns:
            Optional[list[str]]: The texts; None when Chromium should look, also when nothing fits, because that may be this browser's fault.
        """
        got = self._ask(url, f"JSON.stringify([...document.querySelectorAll({json.dumps(selector)})].slice(0,{int(most)}).map(e=>e.innerText||''))")
        rows = [" ".join(str(x).split()) for x in got] if isinstance(got, list) else []
        rows = [r for r in rows if r]
        self._count(url, bool(rows))
        return rows or None

    def state(self) -> dict[str, Any]:
        """How it does.

        Returns:
            dict[str, Any]: ``installed``, ``read``, ``passed_on`` to Chromium and ``seconds`` for a page on average.
        """
        n = self.read + self.passed_on
        return {"installed": self.ready(), "version": VERSION, "read": self.read, "passed_on": self.passed_on, "seconds": round(self.seconds / n, 1) if n else 0.0}

    # -- inside -------------------------------------------------------------------

    def _count(self, url: str, good: bool) -> None:
        """Keep in mind which sites it can't read, so that they go straight to Chromium for a day.

        Args:
            url (str): The page.
            good (bool): Whether it was read.
        """
        host = urlsplit(url).hostname or ""
        with self._lock:
            self.read, self.passed_on = self.read + good, self.passed_on + (not good)
            if good:
                self._misses.pop(host, None)
            else:
                self._misses[host] = (self._misses.get(host, (0, 0.0))[0] + 1, time.monotonic())
                while len(self._misses) > 500:
                    self._misses.pop(next(iter(self._misses)))

    def _ask(self, url: str, js: str) -> Any:
        """Open a page and ask it something.

        Args:
            url (str): The page.
            js (str): An expression that gives JSON.

        Returns:
            Any: The answer, or None.
        """
        path = self._path or program()
        if path is None or not _web(url):                                         # it would also open file:// addresses
            return None
        n, at = self._misses.get(urlsplit(url).hostname or "", (0, 0.0))
        if n >= 2 and time.monotonic() - at < 86_400:
            return None
        if len(self._recent) == 5 and sorted(self._recent)[2] > SLOW:             # a virus scanner can make each start slow; Chromium stays open
            return None
        env = {k: os.environ[k] for k in _KEEP if k in os.environ}
        cmd = [str(path), "fetch", url, "--quiet", "--timeout", "15", "--wait", str(SETTLE), "--eval", js]
        if proxy := env.get("HTTPS_PROXY") or env.get("https_proxy"):
            cmd += ["--proxy", proxy] if not self._private else []
        if self._private:
            cmd.append("--allow-private-network")
        began = time.monotonic()
        with self._gate, tempfile.TemporaryDirectory(prefix="hestia-page-", ignore_cleanup_errors=True) as home, tempfile.TemporaryFile() as out:
            try:
                subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.DEVNULL, cwd=home, env=env, timeout=30, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                out.seek(0)
                return json.loads(out.read(_MOST).decode("utf-8", "replace"))
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                logger.info("The light browser passes a page on to Chromium (%s).", type(exc).__name__)
                return None
            finally:
                took = time.monotonic() - began
                self.seconds += took
                self._recent = [*self._recent, took][-5:]


def _web(url: str) -> bool:
    """Whether an address is one of the web.

    Args:
        url (str): The address.

    Returns:
        bool: True for http and https with a host.
    """
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    return u.scheme.lower() in ("http", "https") and bool(u.hostname) and not re.search(r"[\s\x00-\x1f]", url)
