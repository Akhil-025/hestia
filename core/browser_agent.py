"""A browser without a window, for pages that a plain request can't read.

Used for searching, reading pages, filling in forms and looking up flights. Anything that sends data
asks for your yes first. The browsers run in one thread of their own, because Playwright requires it.
"""

import contextvars
import functools
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Callable

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# How many failure screenshots to keep on disk (oldest are deleted first).
_MAX_FAILURE_SHOTS = 20

# Upper bound for ``pool_size``: every pooled browser is a full Chromium
# process, so a typo like 50 must not be able to exhaust the machine.
_MAX_POOL_SIZE = 8

# Form-field discovery. Only plain typed-text controls can be
# filled by ``page.fill`` (selects, checkboxes and files need other calls), so
# only those are offered. The sensitive-name filter is a guard, not a promise:
# card, ID and one-time-code fields are left out so a spoken command can never
# end up typing them into a page.
_FILLABLE_TYPES = frozenset({
    "input", "text", "email", "tel", "number", "url", "search", "date", "time",
    "datetime-local", "month", "week", "textarea",
})
_SENSITIVE_FIELD = re.compile(
    r"pass(word|code)?|pwd|card|cvv|cvc|ccnum|iban|routing|account.?n(o|um)|"
    r"\bpin\b|otp|one.?time|ssn|social.?security|aadhaa?r|\bpan\b|passport",
    re.I,
)
_MAX_DISCOVERED_FIELDS = 30
_SAFE_ID = re.compile(r"^[A-Za-z_][\w-]*$")
_SAFE_NAME = re.compile(r"^[^\"'\\\s\]\[]+$")

# Runs in the page. Returns plain data only; every decision about what is safe
# to offer is made in Python (``form_fields_from_raw``) where it can be tested.
_DISCOVER_JS = """
() => {
  const text = (v) => (v || '').replace(/\\s+/g, ' ').trim().slice(0, 80);
  const labelFor = (el) => {
    const aria = el.getAttribute('aria-label');
    if (aria) return text(aria);
    if (el.id) {
      for (const l of document.querySelectorAll('label[for]')) {
        if (l.getAttribute('for') === el.id) return text(l.innerText);
      }
    }
    const wrap = el.closest('label');
    if (wrap) return text(wrap.innerText);
    return text(el.getAttribute('placeholder') || el.getAttribute('name') || '');
  };
  const fields = [];
  for (const el of document.querySelectorAll('input, textarea, select')) {
    const rect = el.getBoundingClientRect();
    fields.push({
      tag: el.tagName.toLowerCase(),
      type: (el.getAttribute('type') || el.tagName).toLowerCase(),
      id: el.id || '',
      name: el.getAttribute('name') || '',
      label: labelFor(el),
      disabled: !!(el.disabled || el.readOnly),
      hidden: rect.width === 0 && rect.height === 0,
    });
  }
  const submits = [];
  for (const el of document.querySelectorAll(
      'button[type=submit], input[type=submit], form button:not([type])')) {
    submits.push({
      tag: el.tagName.toLowerCase(),
      id: el.id || '',
      type: (el.getAttribute('type') || '').toLowerCase(),
    });
  }
  return {fields, submits};
}
"""


def news_results(query: str, max_results: int = 3, get: Optional[Callable[[str], bytes]] = None) -> list[dict[str, str]]:
    """Headlines from Google News' feed, for a request about news when the search pages gave nothing.

    Args:
        query (str): The user's query.
        max_results (int): How many. Defaults to ``3``.
        get (Optional[Callable[[str], bytes]]): Fetches an address; for tests. Optional.

    Returns:
        list[dict[str, str]]: ``title``, ``url`` and ``date`` each; empty when the query isn't about news or nothing came.
    """
    if not re.search(r"\b(?:news|headlines?|latest|breaking|recent developments)\b", query, re.I):
        return []
    from html import unescape
    from urllib.parse import quote_plus
    topic = re.sub(r"\b(?:the |any )?(?:latest|recent|breaking|current|todays?|today's)\b|\b(?:news|headlines?)\b(?: (?:on|about|of|in|from))?", " ", query, flags=re.I)
    topic = " ".join(topic.split())
    url = f"https://news.google.com/rss/search?q={quote_plus(topic)}&hl=en-IN&gl=IN&ceid=IN:en" if topic else "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
    try:
        if get is None:
            import requests
            answer = requests.get(url, timeout=12, headers={"User-Agent": _USER_AGENT})
            answer.raise_for_status()
            body = answer.content
        else:
            body = get(url)
    except Exception as exc:
        logger.warning("The news feed can't be reached: %s", exc)
        return []
    out = []
    for item in re.findall(r"<item>(.*?)</item>", body[:2_000_000].decode("utf-8", "replace"), re.S)[:max_results]:
        part = {k: unescape(re.sub(r"<!\[CDATA\[|\]\]>", "", m[1])).strip() if (m := re.search(rf"<{k}[^>]*>(.*?)</{k}>", item, re.S)) else "" for k in ("title", "link", "pubDate")}
        if part["title"] and part["link"].startswith("https://"):
            out.append({"title": part["title"], "url": part["link"], "date": part["pubDate"][:16]})
    return out


def _in_browser_thread(fn: Callable) -> Callable:
    """Run a method on the agent's own thread.

    Playwright's browser belongs to the thread that opened it. Requests come in on several (the terminal, the web page,
    background jobs), and every one but the first used to fail with "Cannot switch to a different thread".

    Args:
        fn (Callable): The method.

    Returns:
        Callable: The method, safe to call from any thread.
    """
    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        """Hand the call over, unless this already is the agent's thread.

        Args:
            self: The agent.
            *args: Passed on.
            **kwargs: Passed on.

        Returns:
            What the method returns.
        """
        if threading.get_ident() == self._thread_id:
            return fn(self, *args, **kwargs)
        with self._worker_lock:
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HestiaBrowser", initializer=self._claim_thread)
        return self._worker.submit(contextvars.copy_context().run, fn, self, *args, **kwargs).result()
    return run


class _Slot:
    """One pooled browser: the browser itself, its shared context, and the
    pages opened on it (so the pool can tell which browser is least busy).
    """

    __slots__ = ("browser", "context", "pages")

    def __init__(self, browser):
        """Initialise the ``_Slot``.

        Args:
            browser: Browser to use.
        """
        self.browser = browser
        self.context = None
        self.pages: list = []

    def live_pages(self) -> int:
        """Number of pages still open. Forgets pages that have been closed.
        Anything that can't confirm it is open (``is_closed()`` raising or not
        returning False) counts as closed, so a broken page never pins a
        browser as busy.

        Returns:
            int: Number of pages still open.
        """
        alive = []
        for page in self.pages:
            try:
                if page.is_closed() is False:
                    alive.append(page)
            except Exception:
                continue
        self.pages = alive
        return len(alive)


class HestiaBrowserAgent:
    """Playwright-powered browser automation with voice confirmation before acting."""

    def __init__(
        self,
        confirm_fn: Callable[[str], bool] = None,
        headless: bool = True,
        *,
        screenshot_dir: Optional[str] = None,
        slow_mo_ms: int = 0,
        idle_timeout_seconds: float = 0.0,
        pool_size: int = 1,
        light: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Initialise the ``HestiaBrowserAgent``.

        Args:
            confirm_fn: Callable that speaks a question and returns True if user
                        confirms (says yes), False otherwise.
                        If None, all actions auto-confirm (use carefully).
            headless: Run browser headlessly (default True).
                      Set False for debugging or actions needing visible browser
                      (``python main.py --headed`` does this).
            screenshot_dir: When set, a failed page action saves a full-page
                        screenshot here and logs the path. Off by
                        default because a screenshot can capture personal pages.
                        Only the newest few are kept.
            slow_mo_ms: Milliseconds Playwright waits between actions. Useful
                        with headless=False so you can follow what it's doing.
                        0 = full speed.
            idle_timeout_seconds: Close the browser(s) after this long without
                        use and relaunch on the next request.
                        0 = keep them open until close(). Checked on the next
                        call and once a minute while a browser is open.
            pool_size: Most browsers to keep open at once,
                        clamped to 1-8. Default 1 = one reused browser, exactly
                        as before. With more than one, a request goes to the
                        least-busy open browser and another is launched only
                        when every open one still has a page in use, so the
                        pool grows under concurrent work and stays at one
                        browser for sequential work. Each browser has its own
                        context, so cookies are shared per browser, not across
                        the pool.
            light (Any): A ``core.light_browser.LightBrowser`` that reads pages first; Chromium takes what it can't. Optional.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to
                ``time.monotonic``.
        """
        self.confirm_fn = confirm_fn
        self.light = light
        self.headless = headless
        self.screenshot_dir = screenshot_dir
        self.slow_mo_ms = max(0, int(slow_mo_ms or 0))
        self.idle_timeout_seconds = max(0.0, float(idle_timeout_seconds or 0.0))
        try:
            requested = int(pool_size or 1)
        except (TypeError, ValueError):
            requested = 1
        self.pool_size = max(1, min(requested, _MAX_POOL_SIZE))
        self.last_failure_screenshot: Optional[str] = None
        self._clock = clock
        self._playwright = None
        # Pooled browsers, oldest first. Each keeps one
        # long-lived context shared by every page opened on it, so pages no
        # longer each create (and leak) a fresh context, and cookies and
        # consent choices persist until close() or the idle timeout.
        self._slots: list[_Slot] = []
        self._last_used = self._clock()
        self._lock = threading.Lock()
        self._closer: Optional[threading.Thread] = None
        self._worker: Optional[ThreadPoolExecutor] = None           # made on first use; see _in_browser_thread
        self._worker_lock = threading.Lock()
        self._thread_id = 0

    def _claim_thread(self) -> None:
        """Note which thread the browser belongs to."""
        self._thread_id = threading.get_ident()

    # Single-browser views of the pool, kept so code and tests written for one
    # browser still read naturally. They describe the first (oldest) browser.
    @property
    def _browser(self):
        """The browser of the first slot, for code from before there were several.

        Returns:
            The browser of the first slot, for code from before there were several.
        """
        return self._slots[0].browser if self._slots else None

    @property
    def _context(self):
        """The browser context of the first slot.

        Returns:
            The browser context of the first slot.
        """
        return self._slots[0].context if self._slots else None

    @property
    def _context_browser(self):
        """The browser behind the first slot's context.

        Returns:
            The browser behind the first slot's context.
        """
        return self._browser if self._context is not None else None

    # ------------------------------------------------------------------
    # Browser / session lifecycle
    # ------------------------------------------------------------------

    def _get_browser(self):
        """Lazy-init Playwright and return a browser to open a page on: the
        least-busy open one, or a newly launched one while the pool has room
        and every open browser is in use. Returns None if Playwright isn't
        installed.

        Returns:
            The value of ``slot.browser``. None if ``slot is None``.
        """
        with self._lock:
            if self._slots and self._idle_expired():
                logger.info("Browser idle for over %.0fs; closing it.", self.idle_timeout_seconds)
                self._close_locked()
            self._drop_dead_slots()
            slot = self._pick_slot()
            if slot is None:
                slot = self._launch_slot()
            if slot is None:
                return None
            self._last_used = self._clock()
            return slot.browser

    def _drop_dead_slots(self) -> None:
        """Forget browsers whose connection is gone so they get relaunched."""
        alive = []
        for slot in self._slots:
            try:
                connected = bool(slot.browser.is_connected())
            except Exception:
                # Playwright crashed or the connection is dead.
                connected = False
            if connected:
                alive.append(slot)
                continue
            logger.warning("A pooled browser lost its connection; dropping it.")
            for closer in (
                lambda s=slot: s.context.close() if s.context else None,
                lambda s=slot: s.browser.close(),
            ):
                try:
                    closer()
                except Exception:
                    logging.getLogger(__name__).debug("ignored error in _drop_dead_slots", exc_info=True)
        self._slots = alive

    def _pick_slot(self) -> Optional[_Slot]:
        """Least-busy open browser, or None when a new one should be launched
        (nothing open yet, or all busy and the pool still has room).

        Returns:
            Optional[_Slot]: The browser window.
        """
        if not self._slots:
            return None
        least = min(self._slots, key=lambda s: s.live_pages())
        if len(self._slots) < self.pool_size and least.live_pages() > 0:
            return None
        return least

    def _launch_slot(self) -> Optional[_Slot]:
        """Launch one more browser. Caller holds self._lock. The first launch
        failing raises, as it always has; failing to grow an already-working
        pool just reuses an open browser.

        Returns:
            Optional[_Slot]: The browser window. None if ``ImportError`` is caught.
        """
        reused_playwright = self._playwright is not None
        if self._playwright is None:
            try:
                from playwright.sync_api import sync_playwright
            except ImportError:
                logger.error("playwright not installed. Run: pip install playwright && playwright install chromium")
                return None
            self._playwright = sync_playwright().__enter__()
        launch_kwargs = {"headless": self.headless}
        if self.slow_mo_ms:
            launch_kwargs["slow_mo"] = self.slow_mo_ms
        try:
            browser = self._playwright.chromium.launch(**launch_kwargs)
        except Exception:
            if self._slots:
                logger.warning("Could not launch another browser; reusing an open one.", exc_info=True)
                return min(self._slots, key=lambda s: s.live_pages())
            if reused_playwright:
                # The driver itself may have died with the last browser; one
                # retry on a fresh Playwright before giving up.
                self._exit_playwright()
                return self._launch_slot()
            self._exit_playwright()                # left running, it would hide the reason behind an asyncio error at the next try
            raise
        slot = _Slot(browser)
        self._slots.append(slot)
        self._watch_idle()
        return slot

    def _watch_idle(self) -> None:
        """Look once a minute whether the browser can be closed, for as long as one is open."""
        if not self.idle_timeout_seconds or (self._closer is not None and self._closer.is_alive()):
            return

        def look() -> None:
            """Wait, look, and end with the last browser."""
            while self._slots:
                time.sleep(min(60.0, max(1.0, self.idle_timeout_seconds / 2)))
                try:
                    self.run_background_jobs()
                except Exception:
                    logger.debug("the idle browser couldn't be closed", exc_info=True)
        self._closer = threading.Thread(target=look, name="browser-closer", daemon=True)
        self._closer.start()

    def _idle_expired(self) -> bool:
        """Whether nobody has used the browser for longer than the allowed idle time.

        Returns:
            bool: True if nobody has used the browser for longer than the allowed idle time,
                otherwise False.
        """
        return (
            self.idle_timeout_seconds > 0
            and (self._clock() - self._last_used) > self.idle_timeout_seconds
        )

    def _exit_playwright(self) -> None:
        """Shut down Playwright itself."""
        try:
            if self._playwright:
                self._playwright.__exit__(None, None, None)
        except Exception:
            logging.getLogger(__name__).debug("ignored error in _exit_playwright", exc_info=True)
        self._playwright = None

    def _close_locked(self) -> None:
        """Close every context and browser, then Playwright. Caller holds self._lock."""
        for slot in self._slots:
            for closer in (
                lambda s=slot: s.context.close() if s.context else None,
                lambda s=slot: s.browser.close(),
            ):
                try:
                    closer()
                except Exception:
                    logging.getLogger(__name__).debug("ignored error in _close_locked", exc_info=True)
        self._slots = []
        self._exit_playwright()

    @_in_browser_thread
    def close(self) -> None:
        """Close every browser and the Playwright instance cleanly."""
        with self._lock:
            self._close_locked()

    @_in_browser_thread
    def close_if_idle(self) -> bool:
        """Close the browser(s) if they have sat unused past ``idle_timeout_seconds``.
        Returns True if they were closed. Safe to call from a periodic job.

        Returns:
            bool: True if that was done, otherwise False.
        """
        with self._lock:
            if self._slots and self._idle_expired():
                self._close_locked()
                logger.info("The browser was idle, so it was closed and its memory is free.")
                return True
        return False

    def run_background_jobs(self) -> int:
        """Close the browser once it has been idle; ``_watch_idle`` calls this.

        Returns:
            int: 1 when it was closed.
        """
        if not self._slots or not self._idle_expired() or any(s.live_pages() for s in list(self._slots)):       # nothing to do: don't wait behind a page that is being read
            return 0
        return int(self.close_if_idle())

    def _light_text(self, url: str, max_chars: int) -> Optional[str]:
        """A page's text from the light browser.

        Args:
            url (str): The page.
            max_chars (int): How many characters at most.

        Returns:
            Optional[str]: The text, or None when Chromium should read it.
        """
        if self.light is None:
            return None
        try:
            return self.light.text(url if url.startswith("http") else "https://" + url, max_chars)
        except Exception:
            logger.warning("The light browser stumbled; Chromium reads the page.", exc_info=True)
            return None

    def pool_stats(self) -> dict:
        """Snapshot for diagnostics: configured size, browsers open, pages in use.

        Returns:
            dict: A dictionary with ``pool_size``, ``browsers_open`` and ``pages_open``.
        """
        with self._lock:
            return {
                "pool_size": self.pool_size,
                "browsers_open": len(self._slots),
                "pages_open": sum(s.live_pages() for s in self._slots),
            }

    def _confirm(self, question: str) -> bool:
        """Ask user to confirm an action. Returns True if confirmed.

        Args:
            question (str): The user's question.

        Returns:
            bool: True if that was done, otherwise False.
        """
        if self.confirm_fn is None:
            return True
        return self.confirm_fn(question)

    def _slot_for(self, browser) -> _Slot:
        """The pool slot holding *browser* (adopting it if it isn't pooled yet).

        Args:
            browser: The running browser.

        Returns:
            _Slot: The pool slot holding *browser* (adopting it if it isn't pooled yet).
        """
        for slot in self._slots:
            if slot.browser is browser:
                return slot
        slot = _Slot(browser)
        self._slots.append(slot)
        return slot

    def _get_context(self, slot: _Slot):
        """Return the slot's shared context, creating it on first use (or
        after it was discarded because it failed).

        Args:
            slot (_Slot): The browser window for one use.

        Returns:
            The slot's shared context.
        """
        if slot.context is None:
            slot.context = slot.browser.new_context(user_agent=_USER_AGENT)
            if getattr(self, "block_trackers", True):
                # Ads and trackers never load in Hestia's browser: faster pages, nothing reported about you.
                try:
                    from modules.prometheus.nav.fetch import TRACKER_HOSTS, is_blocked
                    hosts = getattr(self, "blocked_hosts", None) or TRACKER_HOSTS
                    slot.context.route("**/*", lambda route: route.abort() if is_blocked(route.request.url, hosts)
                                       else route.continue_())
                except Exception:
                    logger.debug("tracker blocking unavailable for this context", exc_info=True)
        return slot.context

    def _new_page(self):
        """Open a new browser page. Returns page or None on failure.

        Returns:
            A new browser page. None if ``not browser`` or ``Exception`` is caught.
        """
        browser = self._get_browser()
        if not browser:
            return None
        slot = None
        try:
            slot = self._slot_for(browser)
            page = self._get_context(slot).new_page()
            slot.pages.append(page)
            return page
        except Exception as e:
            logger.warning("Failed to open page: %s", e)
            # The shared context may have been closed or crashed; forget it so
            # the next call builds a fresh one rather than failing forever.
            if slot is not None:
                slot.context = None
            return None

    # ------------------------------------------------------------------
    # Failure diagnostics
    # ------------------------------------------------------------------

    def _snap_failure(self, page, label: str) -> Optional[str]:
        """Save a screenshot of *page* for debugging, if screenshot_dir is set.
        Never raises; returns the file path or None.

        Args:
            page: The open page.
            label (str): Label text.

        Returns:
            Optional[str]: The file path or None. None if ``not self.screenshot_dir or page is
                None`` or ``Exception`` is caught.
        """
        if not self.screenshot_dir or page is None:
            return None
        try:
            directory = Path(self.screenshot_dir)
            directory.mkdir(parents=True, exist_ok=True)
            slug = re.sub(r"[^a-zA-Z0-9]+", "-", label).strip("-")[:40] or "page"
            path = directory / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{slug}.png"
            page.screenshot(path=str(path), full_page=True)
            self.last_failure_screenshot = str(path)
            logger.warning("Saved failure screenshot: %s", path)
            shots = sorted(directory.glob("*.png"))
            for old in shots[:-_MAX_FAILURE_SHOTS]:
                try:
                    old.unlink()
                except OSError:
                    pass
            return str(path)
        except Exception as e:
            logger.debug("Could not save failure screenshot: %s", e)
            return None

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    @_in_browser_thread
    def search_web(self, query: str) -> str:
        """Open DuckDuckGo, search for query, return top 3 result titles and snippets.
        Does NOT require confirmation — read-only action.

        Args:
            query (str): The user's query.

        Returns:
            str: The text.
        """
        results = self.search_web_results(query, max_results=3)
        if results:
            return " | ".join(r["title"] for r in results if r.get("title"))
        return f"No results found for '{query}'."

    _JUNK_HOSTS = ("microsoft.com/edge", "microsoftedge", "go.microsoft.com", "support.google.com",
                   "accounts.google.com", "bing.com/ck/")

    def _api_search(self, query: str, max_results: int = 3) -> list[dict[str, str]]:
        """Search without driving a browser. Never raises; [] means "try the next way".

        Args:
            query (str): The user's query.
            max_results (int): Maximum number of results to return. Defaults to ``3``.

        Returns:
            list[dict[str, str]]: The entries, each a ``dict``.
        """
        import os
        import json as _json
        import urllib.request
        from core import api_hub
        n = max(1, int(max_results))

        def _clean(items):
            """Turn a search service's results into title and address, and leave out the incomplete
            ones.

            Args:
                items: Items to work on.

            Returns:
                The cleaned value.
            """
            out = []
            for it in items:
                url = (it.get("url") or "").strip()
                title = (it.get("title") or "").strip()
                if title and url.startswith("http") and not any(j in url.lower() for j in self._JUNK_HOSTS):
                    out.append({"title": title, "url": url})
            return out[:n]

        key = os.environ.get("TAVILY_API_KEY", "").strip()
        if key:
            try:
                api_hub.spend("tavily")
                req = urllib.request.Request(
                    "https://api.tavily.com/search",
                    data=_json.dumps({"query": query, "max_results": n}).encode(),
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = _json.loads(r.read().decode())
                hits = _clean([{"title": x.get("title"), "url": x.get("url")} for x in data.get("results", [])])
                if hits:
                    return hits
            except Exception as exc:
                logger.warning("Tavily search failed: %s", exc)

        for name, ask in (("tinyfish", lambda: api_hub.get("tinyfish", "https://api.search.tinyfish.ai", {"query": query, "location": "IN", "language": "en"}, ttl=900)),
                          ("exa", lambda: api_hub.get("exa", "https://api.exa.ai/search", body={"query": query, "numResults": n}, ttl=900))):
            if api_hub.ready(name):
                try:
                    hits = _clean((ask() or {}).get("results", []))
                    if hits:
                        return hits
                except ValueError as exc:
                    logger.warning("%s", exc)

        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS  # older package name
            with DDGS() as d:
                raw = list(d.text(query, max_results=n + 3))
            return _clean([{"title": x.get("title"), "url": x.get("href") or x.get("url")} for x in raw])
        except ImportError:
            logger.info("ddgs not installed (pip install ddgs); falling back to browser search.")
        except Exception as exc:
            logger.warning("ddgs search failed: %s", exc)
        return []

    def search_web_results(self, query: str, max_results: int = 3) -> list[dict[str, str]]:
        """Open DuckDuckGo, search for query, return up to *max_results*
        ``{"title": ..., "url": ...}`` dicts. Unlike search_web(), this keeps
        the result URLs so callers (e.g. Prometheus.search_and_summarize)
        can scrape each result page instead of just showing its title.
        Does NOT require confirmation — read-only action.

        Order: Tavily/Brave if a key is set in the environment, then the
        keyless ``ddgs`` package, then the search pages in the browser, and for
        news a news feed, which doesn't block programs.

        Args:
            query (str): The user's query.
            max_results (int): How many to give at most. Defaults to ``3``.

        Returns:
            list[dict[str, str]]: The entries, each a ``dict``.
        """
        return self._api_search(query, max_results) or self._search_pages(query, max_results) or news_results(query, max_results)

    @_in_browser_thread
    def _search_pages(self, query: str, max_results: int) -> list[dict[str, str]]:
        """Search in the browser: DuckDuckGo, its light version, then Bing.

        Args:
            query (str): The user's query.
            max_results (int): How many results.

        Returns:
            list[dict[str, str]]: ``title`` and ``url`` each; empty when all of them block the automated browser.
        """
        page = self._new_page()
        if not page:
            logger.warning("search_web_results: browser not available.")
            return []

        try:
            from urllib.parse import quote_plus
            url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
            if not url.startswith("http"):
                url = "https://" + url
            page.goto(url, timeout=20000)

            # wait for basic content instead of fragile selectors
            page.wait_for_load_state("domcontentloaded", timeout=10000)

            links = page.query_selector_all("a.result__a")[:max_results]

            out: list[dict[str, str]] = []
            for link in links:
                title = (link.inner_text() or "").strip()
                href = (link.get_attribute("href") or "").strip()
                if title:
                    out.append({"title": title, "url": href})

            if not out:
                # The HTML endpoint often serves a bot-check page with no
                # results. Retry once on DuckDuckGo's lite endpoint, which
                # has different markup, before reporting "no results".
                try:
                    logger.warning("search_web_results: no results from html endpoint "
                                   "(url=%r title=%r html_len=%d); trying lite.",
                                   page.url[:80], (page.title() or "")[:60], len(page.content()))
                except Exception:
                    logger.warning("search_web_results: no results from html endpoint; trying lite.")
                page.goto(f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}",
                          timeout=20000)
                page.wait_for_load_state("domcontentloaded", timeout=10000)
                for link in page.query_selector_all("a.result-link")[:max_results]:
                    title = (link.inner_text() or "").strip()
                    href = (link.get_attribute("href") or "").strip()
                    if title:
                        out.append({"title": title, "url": href})

            if not out:
                # Last resort: Bing, which does not bot-wall headless Chromium
                # as aggressively.
                page.goto(f"https://www.bing.com/search?q={quote_plus(query)}", timeout=20000)
                page.wait_for_load_state("domcontentloaded", timeout=10000)
                for link in page.query_selector_all("li.b_algo h2 a")[:max_results]:
                    title = (link.inner_text() or "").strip()
                    href = (link.get_attribute("href") or "").strip()
                    if title:
                        out.append({"title": title, "url": href})
                if not out:
                    logger.warning("search_web_results: bing returned nothing either "
                                   "(url=%r title=%r).", page.url[:80], (page.title() or "")[:60])

            page.close()
            return out

        except Exception as e:
            logger.warning("search_web_results error: %s", e)
            self._snap_failure(page, "search")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in search_web_results", exc_info=True)
            return []

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    @_in_browser_thread
    def open_url(self, url: str, confirm: bool = True) -> str:
        """Navigate to a URL and return the page title.
        Requires confirmation if confirm=True.

        Args:
            url (str): URL to fetch or open.
            confirm (bool): Whether to ask you before opening the page. Defaults to ``True``.

        Returns:
            str: The text.
        """
        if confirm:
            if not self._confirm(f"Should I open {url} in the browser?"):
                return "Okay, I won't open that."
        page = self._new_page()
        if not page:
            return "Browser is not available."
        try:
            if not url.startswith("http"):
                url = "https://" + url
            page.goto(url, timeout=20000)
            title = page.title()
            page.close()
            return f"Opened {title}."
        except Exception as e:
            logger.warning("open_url error: %s", e)
            self._snap_failure(page, f"open-{url}")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in open_url", exc_info=True)
            return f"I couldn't open that page."

    @_in_browser_thread
    def fill_form(self, url: str, fields: dict[str, str], submit_selector: str = None) -> str:
        """Navigate to URL, fill form fields, optionally submit.
        fields: dict mapping CSS selector -> value to type.
        submit_selector: CSS selector for submit button (optional).
        Always requires confirmation before submitting.

        If any field can't be filled the form is NOT submitted: a half-filled
        application is worse than no application, so the reply names the
        selectors that failed instead.

        Args:
            url (str): URL to fetch or open.
            fields (dict[str, str]): Dict mapping CSS selector -> value to type.
            submit_selector (str): CSS selector for submit button (optional).

        Returns:
            str: The text.
        """
        if not self._confirm(f"I'll fill out a form at {url}. Should I proceed?"):
            return "Okay, cancelled."
        page = self._new_page()
        if not page:
            return "Browser is not available."
        try:
            if not url.startswith("http"):
                url = "https://" + url
            page.goto(url, timeout=20000)
            failed: list[str] = []
            for selector, value in fields.items():
                try:
                    page.fill(selector, value)
                    time.sleep(0.3)
                except Exception as e:
                    logger.warning("fill_form field error (%s): %s", selector, e)
                    failed.append(selector)

            if failed:
                self._snap_failure(page, "form-fields")

            if submit_selector:
                if failed:
                    page.close()
                    return (
                        f"I couldn't fill {len(failed)} field(s) ({', '.join(failed)}), "
                        "so I didn't submit the form."
                    )
                if not self._confirm("Form filled. Should I submit it now?"):
                    page.close()
                    return "Form filled but not submitted."
                page.click(submit_selector)
                try:
                    page.wait_for_load_state("networkidle", timeout=10000)
                except Exception as e:
                    # The click already happened; don't claim failure or success.
                    logger.warning("fill_form: page did not settle after submit: %s", e)
                    self._snap_failure(page, "form-after-submit")
                    page.close()
                    return (
                        "I clicked submit, but the page didn't finish loading, "
                        "so I can't confirm it went through."
                    )
                title = page.title()
                page.close()
                return f"Form submitted. Page title is now: {title}."
            page.close()
            if failed:
                return (
                    f"Form partly filled ({len(failed)} field(s) failed) "
                    "but not submitted — no submit button specified."
                )
            return "Form filled but not submitted — no submit button specified."
        except Exception as e:
            logger.warning("fill_form error: %s", e)
            self._snap_failure(page, "form")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in fill_form", exc_info=True)
            return "Something went wrong filling that form."

    @_in_browser_thread
    def discover_form_fields(self, url: str) -> Optional[dict]:
        """Open *url* and list the fields a person could fill,
        so a form can be saved by voice without anyone speaking a CSS selector.

        Returns ``{"fields": [{"selector", "label", "key"}...], "submit_selector",
        "skipped_sensitive", "skipped_other"}``, or ``None`` when the page
        couldn't be loaded. Read-only: nothing is typed or clicked, so it needs
        no confirmation.

        Args:
            url (str): The address of the page.

        Returns:
            Optional[dict]: A dictionary with the details. None if ``not page`` or ``Exception`` is
                caught.
        """
        page = self._new_page()
        if not page:
            return None
        try:
            if not url.startswith("http"):
                url = "https://" + url
            page.goto(url, timeout=20000)
            page.wait_for_load_state("domcontentloaded", timeout=8000)
            raw = page.evaluate(_DISCOVER_JS)
            page.close()
            return form_fields_from_raw(raw)
        except Exception as e:
            logger.warning("discover_form_fields error: %s", e)
            self._snap_failure(page, f"discover-{url}")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in discover_form_fields", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Reading pages
    # ------------------------------------------------------------------

    def _load_text(self, url: str, max_chars: int, wait_ms: int = 0):
        """Load *url* and return ``(text, error)``. ``error`` is None on
        success, ``"unavailable"`` when no browser could be opened, or
        ``"failed"`` when the page couldn't be read.

        Args:
            url (str): The address of the page.
            max_chars (int): How many characters at most.
            wait_ms (int): How long to wait for the page, in milliseconds. Defaults to ``0``.

        Returns:
            The text and the error; one of them is empty.
        """
        page = self._new_page()
        if not page:
            return None, "unavailable"
        try:
            if not url.startswith("http"):
                url = "https://" + url
            page.goto(url, timeout=20000)
            page.wait_for_load_state("domcontentloaded", timeout=8000)
            if wait_ms:
                # Let client-side rendering finish on script-built pages.
                page.wait_for_timeout(wait_ms)
            text = page.inner_text("body")
            text = " ".join(text.split())[:max_chars]
            page.close()
            return text, None
        except Exception as e:
            logger.warning("get_page_text error: %s", e)
            self._snap_failure(page, f"read-{url}")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in _load_text", exc_info=True)
            return None, "failed"

    def get_page_text(self, url: str) -> str:
        """A page's first 500 visible characters, from the light browser when it can.

        Args:
            url (str): URL to fetch or open.

        Returns:
            str: The visible text, or a sentence why there is none.
        """
        return self._light_text(url, 500) or self._chromium_page_text(url)

    @_in_browser_thread
    def _chromium_page_text(self, url: str) -> str:
        """Fetch a page and return visible text content (first 500 chars).
        Read-only — no confirmation needed.

        Args:
            url (str): URL to fetch or open.

        Returns:
            str: The visible text, at most the first 500 characters.
        """
        text, error = self._load_text(url, 500)
        if error == "unavailable":
            return "Browser is not available."
        if error:
            return "I couldn't read that page."
        return text or "Page loaded but no readable content found."

    def fetch_text(self, url: str, max_chars: int = 20000, wait_ms: int = 1500) -> Optional[str]:
        """A page's visible text, from the light browser when it can. Several pages can be read at once that way.

        Args:
            url (str): URL to fetch or open.
            max_chars (int): How many characters to give at most. Defaults to ``20000``.
            wait_ms (int): How long Chromium waits for the page, in milliseconds. Defaults to ``1500``.

        Returns:
            Optional[str]: The text; None on any failure.
        """
        return self._light_text(url, max(100, min(int(max_chars), 100_000))) or self._chromium_text(url, max_chars, wait_ms)

    @_in_browser_thread
    def _chromium_text(self, url: str, max_chars: int = 20000, wait_ms: int = 1500) -> Optional[str]:
        """Fetch a page's visible text, up to *max_chars* (default 20,000).

        Unlike get_page_text() this returns ``None`` on any failure — browser
        unavailable, load error, or an empty page — instead of a sentence
        that looks like content. Page monitors rely on that: an error message
        must never be mistaken for the page having changed.

        Args:
            url (str): URL to fetch or open.
            max_chars (int): How many characters to give at most. Defaults to ``20000``.
            wait_ms (int): How long to wait for the page, in milliseconds. Defaults to ``1500``.

        Returns:
            Optional[str]: A page's visible text. None if ``error or not text``.
        """
        max_chars = max(100, min(int(max_chars), 100_000))
        text, error = self._load_text(url, max_chars, wait_ms=wait_ms)
        if error or not text:
            return None
        return text

    def fetch_elements(self, url: str, selector: str, max_items: int = 50, wait_ms: int = 1500) -> Optional[list[str]]:
        """The visible text of the elements that fit a CSS selector, from the light browser when it finds some.

        Args:
            url (str): URL to fetch or open.
            selector (str): Which elements to read.
            max_items (int): How many to give at most. Defaults to ``50``.
            wait_ms (int): How long Chromium waits for the page, in milliseconds. Defaults to ``1500``.

        Returns:
            Optional[list[str]]: The texts; None when the page couldn't be loaded, empty when nothing fits.
        """
        if self.light is not None:
            try:
                if rows := self.light.elements(url if url.startswith("http") else "https://" + url, selector, max_items):
                    return rows
            except Exception:
                logger.warning("The light browser stumbled; Chromium reads the page.", exc_info=True)
        return self._chromium_elements(url, selector, max_items, wait_ms)

    @_in_browser_thread
    def _chromium_elements(
        self, url: str, selector: str, max_items: int = 50, wait_ms: int = 1500
    ) -> Optional[list[str]]:
        """Return the visible text of every element matching CSS *selector*
        (up to *max_items*), for site-specific scrapers.

        ``None`` means the page couldn't be loaded; ``[]`` means it loaded but
        nothing matched, which usually means the site's layout changed.

        Args:
            url (str): URL to fetch or open.
            selector (str): Which elements to read.
            max_items (int): How many to give at most. Defaults to ``50``.
            wait_ms (int): How long to wait for the page, in milliseconds. Defaults to ``1500``.

        Returns:
            Optional[list[str]]: The visible text of every element matching CSS *selector* (up to
                *max_items*), for site-specific scrapers. None if ``not page`` or ``Exception`` is
                caught.
        """
        page = self._new_page()
        if not page:
            return None
        try:
            if not url.startswith("http"):
                url = "https://" + url
            page.goto(url, timeout=20000)
            page.wait_for_load_state("domcontentloaded", timeout=8000)
            if wait_ms:
                page.wait_for_timeout(wait_ms)
            items: list[str] = []
            for el in page.query_selector_all(selector)[: max(1, int(max_items))]:
                text = " ".join((el.inner_text() or "").split())
                if text:
                    items.append(text)
            page.close()
            return items
        except Exception as e:
            logger.warning("fetch_elements error: %s", e)
            self._snap_failure(page, f"select-{url}")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in fetch_elements", exc_info=True)
            return None

    @_in_browser_thread
    def check_flight_status(self, flight_number: str) -> str:
        """Search Google Flights for a flight status.
        Read-only — no confirmation needed.

        Args:
            flight_number (str): The number of the flight, such as ``AI302``.

        Returns:
            str: The text.
        """
        query = f"{flight_number} flight status today"
        page = self._new_page()
        if not page:
            return "Browser is not available."
        try:
            page.goto(
                f"https://www.google.com/search?q={query.replace(' ', '+')}",
                timeout=15000
            )
            page.wait_for_load_state("domcontentloaded", timeout=8000)
            # Try to get the flight info card
            selectors = [
                "[data-attrid='kc:/travel/flight:status']",
                ".kp-wholepage",
                "#rso .g"
            ]
            for sel in selectors:
                try:
                    el = page.query_selector(sel)
                    if el:
                        text = el.inner_text()
                        text = " ".join(text.split())[:300]
                        page.close()
                        return text
                except Exception:
                    continue
            page.close()
            return f"I couldn't find status for flight {flight_number}."
        except Exception as e:
            logger.warning("check_flight_status error: %s", e)
            self._snap_failure(page, f"flight-{flight_number}")
            try:
                page.close()
            except Exception:
                logging.getLogger(__name__).debug("ignored error in check_flight_status", exc_info=True)
            return "I couldn't check that flight status."


# ----------------------------------------------------------------------
# Form-field discovery helpers. Pure functions so the safety
# rules (what is offered, what is left out) are testable without a browser.
# ----------------------------------------------------------------------

def _field_key(label: str, name: str, ident: str) -> str:
    """A short spoken-friendly key (``full_name``) for a field.

    Args:
        label (str): Label text.
        name (str): Name to use.
        ident (str): The name or number of the field.

    Returns:
        str: A short spoken-friendly key (``full_name``) for a field.
    """
    for source in (label, name, ident):
        slug = re.sub(r"[^a-z0-9]+", "_", str(source or "").lower()).strip("_")
        if slug:
            return slug[:30]
    return "field"


def _field_selector(ident: str, name: str) -> Optional[str]:
    """Build a page selector from an element's id or name, if it is safe to use one.

    Args:
        ident (str): The name or number of the field.
        name (str): Name to use.

    Returns:
        Optional[str]: A page selector from an element's id or name. None when there is nothing to
            give.
    """
    if ident and _SAFE_ID.match(ident):
        return f"#{ident}"
    if name and _SAFE_NAME.match(name):
        return f'[name="{name}"]'
    return None


def form_fields_from_raw(raw) -> dict:
    """Turn the page's raw control list into fields safe to offer for saving.

    Left out, and counted: password, card, ID and one-time-code fields
    (``skipped_sensitive``); and anything else ``page.fill`` can't type into or
    that has no usable selector (``skipped_other``: hidden, disabled, selects,
    checkboxes, files, buttons).

    Args:
        raw: The fields as the browser gives them.

    Returns:
        dict: A dictionary with ``fields``, ``submit_selector``, ``skipped_sensitive`` and
            ``skipped_other``.
    """
    raw = raw if isinstance(raw, dict) else {}
    fields: list[dict] = []
    seen_selectors: set[str] = set()
    used_keys: set[str] = set()
    sensitive = other = 0
    for item in raw.get("fields") or []:
        if not isinstance(item, dict):
            continue
        ident, name = str(item.get("id") or ""), str(item.get("name") or "")
        label = str(item.get("label") or "")
        ftype = str(item.get("type") or "").lower()
        if ftype == "password" or _SENSITIVE_FIELD.search(" ".join((label, name, ident))):
            sensitive += 1
            continue
        selector = _field_selector(ident, name)
        if (
            ftype not in _FILLABLE_TYPES
            or item.get("hidden") or item.get("disabled")
            or selector is None or selector in seen_selectors
        ):
            other += 1
            continue
        if len(fields) >= _MAX_DISCOVERED_FIELDS:
            other += 1
            continue
        key = base = _field_key(label, name, ident)
        n = 2
        while key in used_keys:
            key = f"{base}_{n}"
            n += 1
        used_keys.add(key)
        seen_selectors.add(selector)
        fields.append({"selector": selector, "label": label or name or ident, "key": key})

    submit = None
    for item in raw.get("submits") or []:
        if not isinstance(item, dict):
            continue
        ident = str(item.get("id") or "")
        if ident and _SAFE_ID.match(ident):
            submit = f"#{ident}"
        elif item.get("tag") == "input":
            submit = "input[type=submit]"
        else:
            submit = "button[type=submit]" if item.get("type") == "submit" else "form button"
        break
    return {
        "fields": fields,
        "submit_selector": submit,
        "skipped_sensitive": sensitive,
        "skipped_other": other,
    }
