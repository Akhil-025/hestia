"""
Your own browser's tabs, through the Chrome DevTools Protocol (Chrome, Edge, Brave, Vivaldi, Opera, Arc on Windows).

Start the browser once with a debugging port and a profile of its own (Chrome 136+ refuses remote debugging on the
default profile); ``setup_instructions()`` gives the exact command for each OS. Then Hestia can list, read, find,
compare, open, switch to and close tabs, answer about "this page" (the tab you are looking at) or "@github", and use
the text you selected. The port only listens on 127.0.0.1.
"""
from __future__ import annotations

import json
import logging
import platform
import re
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import quote, urlparse

from .extract import Page, parse_html
from .rank import terms

logger = logging.getLogger(__name__)

_READ_JS = ("JSON.stringify({html: document.documentElement.outerHTML.slice(0, 3000000), "
            "text: (document.body ? document.body.innerText : '').slice(0, 400000), "
            "sel: (window.getSelection ? String(window.getSelection()) : ''), "
            "visible: document.visibilityState, focus: document.hasFocus()})")


@dataclass
class Tab:
    """Tab record."""
    id: str
    title: str
    url: str
    ws: str = ""
    index: int = 0

    @property
    def domain(self) -> str:
        """The site of the tab.

        Returns:
            str: The site of the tab.
        """
        return (urlparse(self.url).hostname or "").removeprefix("www.")


class BrowserLink:
    """Browser link."""
    def __init__(self, cdp_url: str = "http://127.0.0.1:9222", http=None, ws_connect: Optional[Callable] = None,
                 timeout: float = 4.0):
        """Initialise the ``BrowserLink``.

        Args:
            cdp_url (str): The address at which your browser can be controlled. Defaults to
                ``'http://127.0.0.1:9222'``.
            http: Fetches addresses; for tests. Optional.
            ws_connect (Optional[Callable]): Opens the connection to a tab; for tests. Optional.
            timeout (float): Timeout in seconds. Defaults to ``4.0``.
        """
        self.base = cdp_url.rstrip("/")
        if http is None:
            import requests
            http = requests
        self.http = http
        if ws_connect is None:
            def ws_connect(url, timeout=timeout):
                """Open the connection to a tab.

                Args:
                    url: URL to fetch or open.
                    timeout: Timeout in seconds. Defaults to ``timeout``.

                Returns:
                    The connection to a tab.
                """
                import websocket
                return websocket.create_connection(url, timeout=timeout, suppress_origin=True)
        self.ws_connect = ws_connect
        self.timeout = timeout

    def available(self) -> bool:
        """Whether the browser answers.

        Returns:
            bool: True if the browser answers, otherwise False.
        """
        try:
            r = self.http.get(self.base + "/json/version", timeout=self.timeout)
            return r.status_code == 200
        except Exception:
            return False

    def browser_name(self) -> str:
        """The browser's name and version.

        Returns:
            str: The browser's name and version.
        """
        try:
            return self.http.get(self.base + "/json/version", timeout=self.timeout).json().get("Browser", "")
        except Exception:
            return ""

    def tabs(self) -> list[Tab]:
        """The tabs that are open in your browser.

        Say, for example: "close my duplicate tabs".

        Returns:
            list[Tab]: The tabs that are open in your browser.
        """
        r = self.http.get(self.base + "/json/list", timeout=self.timeout)
        out = []
        for t in r.json():
            if t.get("type") != "page":
                continue
            url = t.get("url", "")
            if url.startswith(("devtools://", "chrome-extension://")):
                continue
            out.append(Tab(t.get("id", ""), t.get("title", "") or url, url, t.get("webSocketDebuggerUrl", ""), len(out) + 1))
        return out

    def _eval(self, tab: Tab, expr: str):
        """Run a line of script in a tab and give its value.

        Args:
            tab (Tab): The tab.
            expr (str): The line of script.

        Returns:
            The value of ``res.get('value')``. None when there is nothing to give.

        Raises:
            RuntimeError: If ``not tab.ws``.
        """
        if not tab.ws:
            raise RuntimeError("tab has no debugger socket (another DevTools client may be attached)")
        ws = self.ws_connect(tab.ws)
        try:
            ws.send(json.dumps({"id": 1, "method": "Runtime.evaluate",
                                "params": {"expression": expr, "returnByValue": True, "awaitPromise": True}}))
            for _ in range(50):
                msg = json.loads(ws.recv())
                if msg.get("id") == 1:
                    res = (msg.get("result") or {}).get("result") or {}
                    return res.get("value")
        finally:
            try:
                ws.close()
            except Exception:
                logger.debug("ws close failed", exc_info=True)
        return None

    def read(self, tab: Tab) -> tuple[Page, str]:
        """(page with readable text, selected text). Falls back to the tab title if the page can't be read.

        Args:
            tab (Tab): The tab.

        Returns:
            tuple[Page, str]: (page with readable text, selected text).
        """
        try:
            raw = self._eval(tab, _READ_JS)
            d = json.loads(raw) if isinstance(raw, str) else (raw or {})
        except Exception:
            logger.debug("reading tab %s failed", tab.url, exc_info=True)
            return Page(url=tab.url, title=tab.title), ""
        page = parse_html(d.get("html") or "", tab.url)
        inner = d.get("text") or ""
        if len(page.text) < 0.3 * len(inner) and len(inner) > 500:
            page.text = inner        # app-like pages (Gmail, Docs): the visible text beats the extractor
        page.title = page.title or tab.title
        return page, (d.get("sel") or "").strip()

    def active(self, tabs: Optional[list[Tab]] = None) -> Optional[Tab]:
        """The tab you are looking at.

        Args:
            tabs (Optional[list[Tab]]): The open tabs. Optional.

        Returns:
            Optional[Tab]: The tab you are looking at.
        """
        tabs = tabs if tabs is not None else self.tabs()
        for t in tabs[:10]:
            try:
                v = self._eval(t, "JSON.stringify([document.visibilityState, document.hasFocus()])")
                vis, foc = json.loads(v) if isinstance(v, str) else (None, None)
            except Exception:
                continue
            if vis == "visible" and foc:
                return t
        for t in tabs[:10]:
            try:
                v = self._eval(t, "document.visibilityState")
            except Exception:
                continue
            if v == "visible":
                return t
        return tabs[0] if tabs else None

    def close(self, tab_id: str) -> bool:
        """Close a tab.

        Args:
            tab_id (str): Identifier of the tab.

        Returns:
            bool: True if that was done, otherwise False.
        """
        try:
            return self.http.get(f"{self.base}/json/close/{tab_id}", timeout=self.timeout).status_code == 200
        except Exception:
            return False

    def activate(self, tab_id: str) -> bool:
        """Bring a tab to the front.

        Args:
            tab_id (str): Identifier of the tab.

        Returns:
            bool: True for yes, False for no.
        """
        try:
            return self.http.get(f"{self.base}/json/activate/{tab_id}", timeout=self.timeout).status_code == 200
        except Exception:
            return False

    def open(self, url: str) -> bool:
        """Open a page in a new tab.

        Args:
            url (str): URL to fetch or open.

        Returns:
            bool: True if that was done, otherwise False.
        """
        try:
            r = self.http.put(f"{self.base}/json/new?{quote(url, safe=':/?&=%#')}", timeout=self.timeout)
            return r.status_code == 200
        except Exception:
            return False


def norm_url(url: str) -> str:
    """Write an address so that spellings can be compared.

    Args:
        url (str): URL to fetch or open.

    Returns:
        str: An address so that spellings can be compared.
    """
    p = urlparse(url)
    return (p.hostname or "").removeprefix("www.") + p.path.rstrip("/") + ("?" + p.query if p.query else "")


def pick(tabs: list[Tab], text: str, active: Optional[Tab] = None) -> list[Tab]:
    """Which tabs a request means: '@github', 'tab 3', 'tabs 2 and 4', 'last 5 tabs', 'all tabs', 'this page'.

    Args:
        tabs (list[Tab]): The open tabs.
        text (str): The text to work on.
        active (Optional[Tab]): The tab you are looking at. Optional.

    Returns:
        list[Tab]: Which tabs a request means: '@github', 'tab 3', 'tabs 2 and 4', 'last 5 tabs',
            'all tabs', 'this page'.
    """
    t = (text or "").lower()
    if not tabs:
        return []
    if re.search(r"\b(?:all|every)\s+(?:my\s+|of my\s+|open\s+)*tabs\b|\bacross (?:my )?tabs\b|\bmy (?:open )?tabs\b", t):
        return tabs
    m = re.search(r"\b(?:last|first|top)\s+(\d+)\s+tabs\b", t)
    if m:
        k = int(m.group(1))
        return tabs[:k]
    nums = re.findall(r"\btabs?\s+((?:\d+\s*(?:,|and|&)?\s*)+)", t)
    if nums:
        idx = [int(x) for x in re.findall(r"\d+", nums[0])]
        return [tabs[i - 1] for i in idx if 1 <= i <= len(tabs)]
    mentions = re.findall(r"@([\w.-]+)", text or "")
    words = mentions or [w for w in re.findall(r"\bthe ([\w.-]+) (?:tabs?|pages?)\b", t) if w not in ("this", "current", "open", "other", "last", "same", "duplicate", "all")]
    if words:
        out = []
        for w in words:
            w = w.lower()
            best = [tb for tb in tabs if w in (tb.title.lower() + " " + tb.domain)]
            out += [b for b in best if b not in out]
        if out:
            return out
    if re.search(r"\b(?:this|current|the open|my current)\s+(?:page|tab|site|article|website|doc|video)\b|\bon (?:this|the) page\b|\bhere\b", t):
        return [active] if active else tabs[:1]
    return []


def find(tabs: list[Tab], query: str) -> list[tuple[float, Tab]]:
    """Find open tabs by words.

    Args:
        tabs (list[Tab]): The open tabs.
        query (str): The user's query.

    Returns:
        list[tuple[float, Tab]]: Open tabs by words.
    """
    q = set(terms(query))
    out = []
    for tb in tabs:
        hay = set(terms(tb.title + " " + re.sub(r"[./:?=&_-]+", " ", tb.domain + " " + tb.url)))
        s = len(q & hay)
        if s:
            out.append((s, tb))
    return sorted(out, key=lambda x: -x[0])


def duplicates(tabs: list[Tab]) -> list[Tab]:
    """Find tabs that show the same page.

    Args:
        tabs (list[Tab]): The open tabs.

    Returns:
        list[Tab]: The entries, each a ``Tab``.
    """
    seen, dup = set(), []
    for tb in tabs:
        k = norm_url(tb.url)
        if k in seen:
            dup.append(tb)
        else:
            seen.add(k)
    return dup


def organise(tabs: list[Tab]) -> dict[str, list[Tab]]:
    """Group tabs by topic: the same site, or titles sharing distinctive words.

    Args:
        tabs (list[Tab]): The open tabs.

    Returns:
        dict[str, list[Tab]]: What was collected, with ``str`` keys.
    """
    groups: dict[str, list[Tab]] = {}
    by_dom: dict[str, list[Tab]] = {}
    for tb in tabs:
        by_dom.setdefault(tb.domain, []).append(tb)
    rest = []
    for dom, ts in by_dom.items():
        if len(ts) >= 2:
            groups[dom] = ts
        else:
            rest += ts
    used = set()
    for i, a in enumerate(rest):
        if a.id in used:
            continue
        wa = set(terms(a.title)) - {"home", "page", "the", "new", "tab"}
        cluster = [a]
        for b in rest[i + 1:]:
            if b.id in used:
                continue
            if len(wa & set(terms(b.title))) >= 2:
                cluster.append(b)
                used.add(b.id)
        if len(cluster) >= 2:
            common = wa
            for c in cluster[1:]:
                common &= set(terms(c.title))
            groups[" ".join(sorted(common)[:3]) or a.domain] = cluster
            used.add(a.id)
    others = [tb for tb in rest if tb.id not in used and not any(tb in g for g in groups.values())]
    if others:
        groups["other"] = others
    return groups


def setup_instructions(port: int = 9222) -> str:
    """Say how to connect your browser on this system.

    Args:
        port (int): TCP port. Defaults to ``9222``.

    Returns:
        str: The finished text.
    """
    sysname = platform.system()
    if sysname == "Windows":
        prof = r"%LOCALAPPDATA%\Hestia\BrowserProfile"
        cmds = [rf'"C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port={port} --user-data-dir="{prof}"',
                rf'"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" --remote-debugging-port={port} --user-data-dir="{prof}"',
                rf'"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe" --remote-debugging-port={port} --user-data-dir="{prof}"']
    elif sysname == "Darwin":
        cmds = [f'open -na "Google Chrome" --args --remote-debugging-port={port} --user-data-dir="$HOME/.hestia-browser"',
                f'open -na "Microsoft Edge" --args --remote-debugging-port={port} --user-data-dir="$HOME/.hestia-browser"',
                f'open -na "Brave Browser" --args --remote-debugging-port={port} --user-data-dir="$HOME/.hestia-browser"']
    else:
        cmds = [f"google-chrome --remote-debugging-port={port} --user-data-dir=$HOME/.hestia-browser",
                f"microsoft-edge --remote-debugging-port={port} --user-data-dir=$HOME/.hestia-browser",
                f"brave-browser --remote-debugging-port={port} --user-data-dir=$HOME/.hestia-browser"]
    return ("To let me see and work with your tabs, start your browser with a debugging port and its own profile "
            "(Chrome 136+ won't allow it on the default profile; sign in to your sites in that profile once):\n"
            + "\n".join(f"  {c}" for c in cmds)
            + "\nMake a desktop shortcut with that command so it's always on. The port only accepts connections from "
              "this computer. Firefox isn't supported. If you use another port, set prometheus.navigator.cdp_url.")
