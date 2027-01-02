"""
modules/prometheus/engine.py

PrometheusEngine: everything Hestia does on the web. Searching and answering with sources, the browser and its tabs, pages
that are watched, forms, the web agent, and (skills.py and the files beside it) feeds, the web of the past, sites taken
apart, shops judged, tables pulled out of pages and whole sites that can be asked questions.

Hephaestus had all this together with engineering before; the old names still work (config/intent_renames.yaml).

Design notes
------------
- The browser agent is handed in; without it, whatever needs no browser still works and the rest says so.
- A crash of the browser never reaches the orchestrator.
- Everything beyond ``PrometheusEngine(browser)`` (watch store, scrapers, forms, politeness delay) is optional.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from core.replies import clarify as _clarify, err as _err, extract as _extract, ok as _ok, truthy as _truthy
from core.request_origin import as_typed
from modules.base import BaseModule
from modules.prometheus import site
from modules.prometheus.monitor import (
    DEFAULT_INTERVAL_MINUTES,
    MIN_INTERVAL_MINUTES,
    MonitorStore,
    analyse_change,
    format_price,
    host_of,
    normalize,
    validate_monitor_url,
)
from modules.prometheus.scrapers import ScraperRegistry

logger = logging.getLogger(__name__)

_NAVIGATE_ACTIONS: frozenset[str] = frozenset(
    {"open", "browse", "navigate", "go", "go to", "visit", "load"}
)
_NOT_AVAILABLE = (
    "Browser automation is not available. "
    "Ask me to enable it or check that the browser agent is configured."
)
_UNHANDLED = "I'm not sure what browser action to take."
_NO_MONITORING = (
    "Page watching isn't set up. It needs a monitor database; check the "
    "prometheus section of your config."
)
_NAV_HANDLERS: dict[str, str] = {
    "ask_web": "ask", "deep_research": "deep_research", "fact_check": "fact_check", "page_ask": "page",
    "browser_tabs": "tabs", "history_search": "history", "compare_pages": "compare", "video_summary": "video",
    "text_tool": "text_tool", "web_agent": "agent", "agent_continue": "agent_continue", "web_tasks": "task_list",
    "task_cancel": "task_cancel", "connect_browser": "connect",
}
_AGENT_ERROR_TEXTS: frozenset[str] = frozenset({
    "Browser is not available.",
    "I couldn't read that page.",
    "Page loaded but no readable content found.",
})
_MAX_CHECKS_PER_RUN = 10        # monitors fetched per heartbeat tick / "check now"
_MONITOR_FETCH_TIMEOUT = 120.0  # seconds before one monitor fetch counts as failed
_SCRAPER_TEXT_CAP = 2000        # chars of site-scraper output handed back to chat
_MAX_POLITE_WAIT = 10.0         # never stall a request longer than this
_MAX_SAVED_FORMS = 20           # forms saved by voice (config forms don't count)
_FORM_SAVE_ACTIONS = frozenset({"save", "add", "create", "remember", "learn", "record", "define"})
_FORM_FORGET_ACTIONS = frozenset({"forget", "delete", "remove", "drop"})
_FORM_LIST_ACTIONS = frozenset({"list", "show", "which"})
_PRICE_WORDS = re.compile(r"price|cheaper|discount|sale|deal|drop", re.I)
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_INTERVAL_UNITS = {"minute": 1, "min": 1, "hour": 60, "hr": 60, "day": 24 * 60, "week": 7 * 24 * 60}

# These do their own fetching, so they work without the browser agent.
_BROWSERLESS_INTENTS: frozenset[str] = frozenset({
    "list_watches", "stop_watching", "price_history", "site_check", "ask_web", "deep_research", "fact_check",
    "page_ask", "browser_tabs", "history_search", "compare_pages", "video_summary", "text_tool", "web_agent",
    "agent_continue", "web_tasks", "task_cancel", "connect_browser",
})


class PrometheusError(Exception):
    """Base exception for PrometheusEngine failures."""


class BrowserAgentError(PrometheusError):
    """Raised when the browser agent returns an error or raises unexpectedly."""


class PrometheusEngine(BaseModule):
    """The web. Its own intents are in ``_INTENTS``; the deeper abilities are skills (skills.py)."""

    SKILLS = "modules.prometheus.skills"

    name = "prometheus"
    QUERIES = {"flight_status": "query_flight_status", "recipe_page": "query_recipe_page", "web_results": "query_web_results",
               "page_text": "query_page_text", "link_state": "query_link_state"}

    _INTENTS: frozenset[str] = frozenset({
        "browser_action", "search_web", "check_flight", "scrape_page", "watch_page", "list_watches", "stop_watching",
        "check_watches", "fill_form", "price_history", "site_check", "ask_web", "deep_research", "fact_check",
        "page_ask", "browser_tabs", "history_search", "compare_pages", "video_summary", "text_tool", "web_agent",
        "agent_continue", "web_tasks", "task_cancel", "connect_browser",
    })

    def __init__(
        self,
        browser_agent: Any = None,
        *,
        monitor_store: Optional[MonitorStore] = None,
        monitor_browser: Any = None,
        scrapers: Optional[ScraperRegistry] = None,
        forms: Optional[dict[str, dict]] = None,
        forms_store_path: Optional[str] = None,
        llm: Any = None,
        navigator: Optional[dict] = None,
        min_host_interval: float = 0.0,
        quiet_hours: Optional[tuple[int, int]] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now_fn: Optional[Callable[[], datetime]] = None,
        local_now_fn: Optional[Callable[[], datetime]] = None,
    ) -> None:
        """Initialise the ``PrometheusEngine``.

        Args:
            browser_agent (Any): A ``HestiaBrowserAgent`` instance (or compatible duck-typed object). Injected
                by the orchestrator at startup. Optional.
            monitor_store (Optional[MonitorStore]): ``MonitorStore`` backing the watch intents. Without one
                they reply that watching isn't set up. Optional.
            monitor_browser (Any): A *separate* browser agent for monitors. Playwright's sync API is tied to
                the thread that started it, so monitor fetches always run on one dedicated worker thread;
                sharing the chat browser would break whichever thread didn't launch it. Falls back to
                ``browser_agent``. Optional.
            scrapers (Optional[ScraperRegistry]): ``ScraperRegistry`` of site-specific scrapers. Optional.
            forms (Optional[dict[str, dict]]): ``{name: {"url", "fields": {selector: value},
                "submit_selector"}}`` profiles for ``fill_form``. Invalid entries are dropped. Optional.
            forms_store_path (Optional[str]): JSON file where forms saved by voice are kept so they survive a
                restart. Without it they last until Hestia stops. Forms in ``forms`` always win over a saved
                one with the same name and can't be changed or forgotten by voice. Optional.
            llm (Any): Language-model client, for answers and summaries. Optional.
            navigator (Optional[dict]): Options of the navigator (nav/). Optional.
            min_host_interval (float): Seconds to leave between two requests to the same site. 0 disables the
                delay. Defaults to ``0.0``.
            quiet_hours (Optional[tuple[int, int]]): ``(start_hour, end_hour)`` during which monitor alerts
                are held back and delivered afterwards; may wrap midnight, e.g. ``(23, 7)``. Optional.
            clock (Callable[[], float]): Clock function returning the current time. Defaults to
                ``time.monotonic``.
            sleep (Callable[[float], None]): Waits; for tests. Defaults to ``time.sleep``.
            now_fn (Optional[Callable[[], datetime]]): Gives the present time; for tests. Optional.
            local_now_fn (Optional[Callable[[], datetime]]): Gives the present time where you are;
                for tests. Optional.
        """
        self._browser = browser_agent
        self._monitor_store = monitor_store
        self._monitor_browser = monitor_browser or browser_agent
        self._scrapers = scrapers if scrapers is not None else ScraperRegistry()
        self._config_forms = _clean_forms(forms)
        self._forms_store_path = forms_store_path or None
        self._saved_forms = _load_saved_forms(self._forms_store_path)
        for _key in list(self._saved_forms):
            if _key in self._config_forms:
                del self._saved_forms[_key]   # config always wins
        self._forms = {**self._saved_forms, **self._config_forms}
        self._forms_lock = threading.Lock()
        self._llm = llm
        self._navigator_cfg = dict(navigator or {})
        self._nav = None
        self._min_host_interval = max(0.0, float(min_host_interval or 0.0))
        self._quiet_hours = _clean_quiet_hours(quiet_hours)
        self._clock = clock
        self._sleep = sleep
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        self._local_now = local_now_fn or datetime.now
        self._host_last: dict[str, float] = {}
        self._host_lock = threading.Lock()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._pool_lock = threading.Lock()
        logger.info("PrometheusEngine ready (browser_agent=%s).", type(browser_agent).__name__ if browser_agent else "None")

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Dispatch an intent to the appropriate handler.

        Returns a "not available" response when the browser agent is absent
        — except for the intents in ``_BROWSERLESS_INTENTS``, which do
        their own fetching. Never raises.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent not in _BROWSERLESS_INTENTS and not self._is_ready():
            logger.warning("handle(%r): browser agent not ready.", intent)
            return _err(_NOT_AVAILABLE)

        try:
            return self._dispatch(intent, entities)
        except Exception:
            logger.exception(
                "PrometheusEngine.handle() raised for intent=%s.", intent
            )
            return _err("Something went wrong in the browser module.")

    def inbox_items(self) -> list[dict]:
        """Watched pages that changed and haven't been announced yet, and web tasks that finished or wait for you.
        Read-only.

        Returns:
            list[dict]: Watched pages that changed and haven't been announced yet, and web tasks
                that finished or wait for you.
        """
        items: list[dict] = []
        if getattr(self, "_nav", None) is not None:
            try:
                items += self._nav.inbox_items()
            except Exception:
                logger.debug("navigator inbox failed", exc_info=True)
        try:
            from modules.prometheus.feeds import inbox as feed_items
            items += feed_items() if os.path.exists("data/prometheus/book.db") else []
        except Exception:
            logger.debug("feeds inbox failed", exc_info=True)
        store = getattr(self, "_monitor_store", None)
        if store is None or not hasattr(store, "pending_alerts"):
            return items
        return items + [{"key": f"watch:{a['id']}", "kind": "watch",
                         "title": str(a.get("text") or "A watched page changed"),
                         "priority": 1} for a in store.pending_alerts()[:20]]

    def get_context(self) -> dict:
        """Tell the other modules whether the web is there and how many pages are watched.

        Returns:
            dict: A dictionary with ``prometheus_available``.
        """
        ctx: dict[str, Any] = {"prometheus_available": self._is_ready()}
        if self._monitor_store is not None:
            try:
                ctx["prometheus_watches"] = len(self._monitor_store.list())
            except Exception:
                logger.debug("get_context: could not count watches.", exc_info=True)
        return ctx

    def close(self) -> None:
        """Release the monitor worker thread and the dedicated monitor browser."""
        with self._pool_lock:
            pool, self._pool = self._pool, None
        if self._monitor_browser is not None and self._monitor_browser is not self._browser:
            try:
                if pool is not None:
                    pool.submit(self._monitor_browser.close).result(timeout=15)
                else:
                    self._monitor_browser.close()
            except Exception:
                logger.debug("monitor browser close raised; ignoring.", exc_info=True)
        if pool is not None:
            pool.shutdown(wait=False)

    def _dispatch(self, intent: str, entities: dict) -> dict:
        """Route a validated intent to its handler.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent in _NAV_HANDLERS:
            return self._navigate(intent, entities)
        if intent == "list_watches":
            return self._list_watches()
        if intent in self._INTENTS:
            return getattr(self, f"_{intent}")(entities)
        return _err(_UNHANDLED)

    def _is_ready(self) -> bool:
        """Return True when the browser agent is present and operational.

        Returns:
            bool: True if the browser agent is present and operational, otherwise False.
        """
        return self._browser is not None

    def _get_nav(self):
        """The part for search, tabs and web tasks, made on first use.

        Returns:
            The part for search, tabs and web tasks, made on first use.
        """
        if getattr(self, "_nav", None) is None:
            from modules.prometheus.nav.navigator import Navigator
            cfg = getattr(self, "_navigator_cfg", {})
            self._nav = Navigator(cfg, llm=getattr(self, "_llm", None), browser_agent=getattr(self, "_browser", None),
                                  data_dir=cfg.get("data_dir", "data"))
        return self._nav

    def run_background_jobs(self) -> int:
        """Look at the followed feeds; what is new waits in the inbox.

        Returns:
            int: How many entries are new.
        """
        if not os.path.exists("data/prometheus/book.db"):
            return 0
        from modules.prometheus.feeds import check_all
        try:
            return check_all()
        except Exception:
            logger.exception("Looking at the feeds failed.")
            return 0

    def start_background_tasks(self) -> None:
        """Called at start-up: recurring web tasks keep running after a restart (only if any were ever created).
        """
        cfg = getattr(self, "_navigator_cfg", {})
        if getattr(self, "_nav", None) is None and os.path.exists(os.path.join(cfg.get("data_dir", "data"), "web_tasks.db")):
            try:
                self._get_nav()
            except Exception:
                logger.warning("Navigator failed to start; web tasks start on first use.", exc_info=True)

    def _navigate(self, intent: str, entities: dict) -> dict:
        """Cited web answers, tabs, history, the web agent and background tasks (modules/prometheus/nav).

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        nav = self._get_nav()
        entities = {k: as_typed(v) if isinstance(v, str) else v for k, v in entities.items()}       # a link's path depends on its capitals
        res = getattr(nav, _NAV_HANDLERS[intent])(entities, str(entities.get("raw_query") or ""))
        if res.get("needs_confirmation"):
            return res
        if res.get("data", {}).get("needs_clarification"):
            return {"response": res["response"], "data": res["data"], "confidence": res.get("confidence", 0.5)}
        return _ok(res["response"], data=res.get("data"), confidence=res.get("confidence", 0.9))

    def _site_check(self, entities: dict) -> dict:
        """Say whether a site can be reached and how fast it is.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        target = _extract(entities, "url", "site", "website", "domain", "host")
        if not target:
            m = re.search(r"((?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?(?:/\S*)?)",
                          str(entities.get("raw_query") or ""), re.I)
            target = m.group(1) if m else ""
        if not target:
            return _clarify("Which site should I check?")
        r = site.check(target)
        return _ok(site.format_check(r), data=r, confidence=0.9)

    def query_web_results(self, params: dict) -> Optional[list]:
        """Search results for another module that needs the web, such as Artemis for job openings.

        Args:
            params (dict): ``q``, ``n`` (up to 20, default 10), ``focus`` (``web`` or ``news``) and ``time`` (``d``, ``w``, ``m`` or ``y``).

        Returns:
            Optional[list]: ``title``, ``url``, ``snippet`` and ``date`` of each; None when nothing could be reached.
        """
        q = str(params.get("q") or "").strip()[:300]
        if not q:
            return []
        try:
            hits = self._get_nav().searcher.search(q, n=max(1, min(20, int(params.get("n") or 10))), focus=str(params.get("focus") or "web"), timelimit=params.get("time") or None)
        except Exception:
            logger.exception("web_results query failed.")
            return None
        return [{"title": h.title, "url": h.url, "snippet": h.snippet, "date": h.date} for h in hits]

    def query_page_text(self, params: dict) -> dict:
        """The readable text of a public page, for another module. Sentences that give orders to an assistant are taken out.

        Args:
            params (dict): ``url`` and ``most`` characters (default 12000).

        Returns:
            dict: ``title`` and ``text``; empty when it can't be read.
        """
        from modules.prometheus.market_skills import page
        got = page(self, str(params.get("url") or ""))
        return {"title": got.title, "text": got.text[:max(200, int(params.get("most") or 12000))]} if got else {}

    def query_link_state(self, params: dict) -> dict:
        """Whether some addresses open.

        Args:
            params (dict): ``urls``, up to 25.

        Returns:
            dict: Address to ``ok`` or a sentence that says what is wrong.
        """
        from modules.prometheus import web

        def look(url: str) -> str:
            """Open one address.

            Args:
                url (str): The address.

            Returns:
                str: ``ok`` or what is wrong.
            """
            try:
                web.load(url, largest=2000, timeout=10)
            except ValueError as exc:
                return str(exc)
            return "ok"
        urls = [str(u) for u in (params.get("urls") or [])][:25]
        with ThreadPoolExecutor(6) as pool:
            return dict(zip(urls, pool.map(look, urls)))

    def query_recipe_page(self, params: dict) -> dict:
        """The recipe on a web page you name, for Demeter.

        Args:
            params (dict): ``url``.

        Returns:
            dict: As ``recipe.read`` gives it, or ``problem`` with a sentence.
        """
        from modules.prometheus import recipe
        try:
            return recipe.read(str((params or {}).get("url") or ""))
        except ValueError as exc:
            return {"problem": str(exc)}

    def query_flight_status(self, params: dict) -> str:
        """What a web search says about a flight, for other modules through the Query Port.

        Args:
            params (dict): ``number``, such as ``AI 542``.

        Returns:
            str: The text found, or empty when there is none.
        """
        number = str((params or {}).get("number") or "").strip()
        if not number or self._browser is None:
            return ""
        text = str(self._browser.check_flight_status(number) or "")
        return "" if text.startswith(("I couldn't", "Browser is not")) else text

    def _check_flight(self, entities: dict) -> dict:
        """Look up real-time flight status by flight number.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        flight = _extract(entities, "flight_number", "flight", "query", "raw_query")
        if not flight:
            return _clarify(
                "Which flight number should I look up? "
                "(e.g. AI202, EK507)"
            )

        try:
            result: str = self._browser.check_flight_status(flight)
        except Exception:
            logger.exception("check_flight_status() raised for flight=%r.", flight)
            return _err(f"I couldn't retrieve the status for flight {flight!r}.")

        if not result or not result.strip():
            logger.warning("check_flight_status() returned empty result for %r.", flight)
            return _err(f"No status information found for flight {flight!r}.")

        logger.info("check_flight: status retrieved for %r.", flight)
        return _ok(result.strip(), confidence=0.9)

    def _search_web(self, entities: dict) -> dict:
        """Run a web search and return a summarised result.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        query = _extract(entities, "query", "topic", "raw_query")
        # An alias/classifier hit carries only raw_query ("search the web for
        # latest iPhone price"); search for the subject, not the command.
        query = re.sub(
            r"^\s*(?:please\s+)?(?:search|google|look up|find)\s+(?:the\s+)?"
            r"(?:web|internet|online)?\s*(?:for|about)?\s+", "", query or "",
            flags=re.I).strip() or (query or "")
        if not query:
            return _clarify("What would you like me to search for?")

        try:
            result: str = self._browser.search_web(query)
            if result.startswith("No results found"):
                result += (" The search page came back empty, which usually means "
                           "the search engine blocked the automated browser or the "
                           "connection failed — it isn't that nothing exists.")
        except Exception:
            logger.exception("search_web() raised for query=%r.", query[:80])
            return _err("I couldn't complete that web search.")

        if not result or not result.strip():
            logger.warning("search_web() returned empty result for query=%r.", query[:80])
            return _err(f"I didn't find anything useful for {query!r}.")

        logger.info("search_web: results returned for query=%r.", query[:60])
        return _ok(result.strip(), confidence=0.85)

    def _browser_action(self, entities: dict) -> dict:
        """Execute a browser action: navigate to a URL or search by query.

        Resolution order
        ----------------
        1. If a ``url`` entity is present and the action is a navigation
           verb (or absent), open the URL directly.
        2. If a ``query`` / ``topic`` / ``raw_query`` is present, perform
           a web search.
        3. Otherwise ask for clarification.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        action = (entities.get("action") or "").strip().lower()
        url = (entities.get("url") or "").strip()
        query = _extract(entities, "query", "topic", "raw_query")

        if url:
            if not action or action in _NAVIGATE_ACTIONS:
                return self._open_url(url)
            logger.debug(
                "_browser_action: action=%r is not a recognized navigation verb "
                "but a url is present; opening it anyway (no other url-consuming "
                "action exists in this module).",
                action,
            )
            return self._open_url(url)

        if query:
            return self._search_web(entities)

        return _clarify(
            "What would you like me to do in the browser? "
            "You can give me a URL to open or something to search for."
        )

    def _open_url(self, url: str) -> dict:
        """Navigate the browser to *url* and return the agent's response.

        Args:
            url (str): The address of the page.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if not _looks_like_url(url):
            logger.warning("_open_url: %r does not look like a URL.", url)
            return _clarify(
                f"{url!r} doesn't look like a valid URL. "
                "Please include https:// or www."
            )

        try:
            result: str = self._browser.open_url(url)
        except Exception:
            logger.exception("open_url() raised for url=%r.", url)
            return _err(f"I couldn't open {url!r}.")

        if not result or not result.strip():
            logger.warning("open_url() returned empty result for %r.", url)
            return _err(f"I opened {url!r} but received no response.")

        logger.info("open_url: navigated to %r.", url)
        return _ok(result.strip(), confidence=0.9)

    def _scrape_page(self, entities: dict) -> dict:
        """Fetch and extract readable text.

        Resolution order
        -----------------
        1. If a ``url`` entity is present, scrape that URL directly.
        2. Otherwise, if a ``query``/``topic`` is present, search for it and
           scrape the top result (e.g. "scrape wikipedia for Alan Turing").
        3. Otherwise ask for clarification.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        url = (entities.get("url") or "").strip()
        query = _extract(entities, "query", "topic", "raw_query")

        if url:
            try:
                text = self.scrape_url(url)
            except Exception:
                logger.exception("scrape_url() raised for url=%r.", url)
                return _err(f"I couldn't read {url!r}.")
            if not text:
                return _err(f"I couldn't extract any readable content from {url!r}.")
            return _ok(text, data={"url": url}, confidence=0.85)

        if query:
            try:
                results = self.search_and_summarize(query)
            except Exception:
                logger.exception("search_and_summarize() raised for query=%r.", query[:80])
                return _err("I couldn't complete that search.")
            if not results:
                return _clarify(f"I couldn't find anything to scrape for {query!r}.")
            top = results[0]
            return _ok(
                top.get("summary") or top.get("title") or "",
                data={"results": results, "query": query},
                confidence=0.8,
            )

        return _clarify(
            "What should I scrape? Give me a URL, or a topic to search and read."
        )

    def _watch_page(self, entities: dict) -> dict:
        """Start watching a page: read it once now, store the baseline, and let
        the heartbeat re-check it. Refuses unreadable or unsafe pages up front
        rather than leaving a watch that can never work.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        store = self._monitor_store
        if store is None:
            return _err(_NO_MONITORING)
        raw_url = _extract(entities, "url", "link", "page", "site")
        if not raw_url:
            return _clarify("Which page should I watch? Give me its address.")
        url, problem = validate_monitor_url(raw_url)
        if problem:
            return _clarify(f"I can't watch that: {problem}.")

        keywords = _as_list(entities.get("keywords") or entities.get("keyword"))
        watch_for = _extract(entities, "watch_for", "condition")
        track_price = _truthy(entities.get("track_price")) or bool(
            watch_for and _PRICE_WORDS.search(watch_for)
        ) or bool(_extract(entities, "target_price", "price_below"))
        target_price = None
        raw_target = _extract(entities, "target_price", "price_below")
        if raw_target:
            target_price = _parse_price_value(raw_target)
            if target_price is None:
                return _clarify(f"I couldn't read {raw_target!r} as a price. What price should I alert you at?")
        selector = _extract(entities, "selector", "css_selector") or None
        interval = _parse_interval_minutes(entities)
        if interval == 0:
            return _clarify("How often should I check? For example: every hour, daily, or weekly.")
        interval = interval or DEFAULT_INTERVAL_MINUTES
        clamped = interval < MIN_INTERVAL_MINUTES
        interval = max(interval, MIN_INTERVAL_MINUTES)

        name = _extract(entities, "name", "label", "title") or _default_watch_name(url)
        if any(m["name"].lower() == name.lower() for m in store.list()):
            return _err(f"I'm already watching something called {name!r}. Stop that one first, or give this a different name.")

        scraper = self._scrapers.find(url)
        draft = {
            "name": name, "url": url, "selector": selector,
            "scraper": scraper.name if scraper else None,
        }
        now = self._now()
        try:
            text = self._run_in_monitor_thread(lambda: self._fetch_monitor_snapshot(draft))
        except Exception:
            logger.exception("watch_page: baseline fetch raised for %r.", url)
            text = None
        finally:
            self._release_monitor_browser()
        if not text or not text.strip():
            return _err(
                f"I couldn't read {url}, so I haven't set up the watch. "
                "Check the address, or try again in a bit."
            )
        snapshot = normalize(text)
        first = analyse_change(
            None, snapshot, keywords=keywords, track_price=track_price,
            target_price=target_price,
        )
        if track_price and first["price"] is None:
            return _clarify(
                "I couldn't find a price on that page. Give me a CSS selector for the "
                "price, or I can watch for keywords instead."
            )
        try:
            monitor_id = store.add(
                name=name, url=url, now=now, keywords=keywords, track_price=track_price,
                target_price=target_price, selector=selector,
                scraper=draft["scraper"], interval_minutes=interval,
            )
        except ValueError as exc:
            if str(exc) == "limit":
                return _err(
                    f"I'm already watching the maximum of {store.max_monitors} pages. "
                    "Stop one before adding another."
                )
            return _err(f"I'm already watching something called {name!r}.")
        store.record_success(
            monitor_id, snapshot=snapshot, now=now, changed=False,
            price=first["price"], currency=first["symbol"],
        )
        for alert in first["alerts"]:   # e.g. already at or below the target price
            store.add_alert(monitor_id, f"{name}: {alert}", now)

        bits = [f"Watching {name}, checking {_describe_interval(interval)}."]
        if clamped:
            bits.append(f"That's as often as I check ({MIN_INTERVAL_MINUTES} minutes).")
        if track_price:
            bits.append(f"The price right now is {format_price(first['price'], first['symbol'])}.")
        if keywords:
            bits.append("I'll tell you when " + _join_words([f"“{k}”" for k in keywords]) + " appears.")
        if not keywords and not track_price:
            bits.append("I'll tell you when the content meaningfully changes.")
        if scraper:
            bits.append(f"Using the {scraper.name} scraper.")
        return _ok(" ".join(bits), data={"monitor_id": monitor_id, "name": name, "url": url,
                                         "interval_minutes": interval}, confidence=0.9)

    def _list_watches(self) -> dict:
        """Answer requests such as "what pages am I watching".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        store = self._monitor_store
        if store is None:
            return _err(_NO_MONITORING)
        monitors = store.list()
        if not monitors:
            return _ok("You're not watching any pages.", data={"watches": []}, confidence=0.9)
        lines = []
        for m in monitors:
            what = []
            if m["keywords"]:
                what.append("for " + _join_words([f"“{k}”" for k in m["keywords"]]))
            if m["track_price"]:
                what.append("price" + (
                    f" (now {format_price(m['last_price'], m['currency'])})" if m["last_price"] is not None else ""))
            if not what:
                what.append("any meaningful change")
            state = ""
            if m["failures"]:
                state = f", failing ({m['failures']} in a row)"
            lines.append(f"{m['name']} ({', '.join(what)}; {_describe_interval(m['interval_minutes'])}{state})")
        n = len(monitors)
        return _ok(
            f"You're watching {n} page{'s' if n != 1 else ''}: " + "; ".join(lines) + ".",
            data={"watches": [{k: m[k] for k in ("id", "name", "url", "interval_minutes",
                                                 "keywords", "track_price", "last_checked")}
                              for m in monitors]},
            confidence=0.9,
        )

    def _price_history(self, entities: dict) -> dict:
        """Lowest, highest, current and the trend for a price-tracked watch, from every check that found a price.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        store = self._monitor_store
        if store is None:
            return _err(_NO_MONITORING)
        priced = [m for m in store.list() if m["track_price"]]
        if not priced:
            return _ok("You're not tracking any prices. Say \"watch the price of <page>\" to start.", confidence=0.85)
        target = _extract(entities, "name", "label", "url", "page", "query")
        raw = str(entities.get("raw_query") or "").lower()
        if target:
            ids = {m["id"] for m in store.find(target)}
            matches = [m for m in priced if m["id"] in ids]
        else:
            matches = [m for m in priced if m["name"].lower() in raw] or (priced if len(priced) == 1 else [])
        if not matches:
            return _clarify("Which one? You're tracking prices on: " + ", ".join(m["name"] for m in priced) + ".")
        if len(matches) > 1:
            return _clarify("That matches more than one: " + ", ".join(m["name"] for m in matches) + ". Which one?")
        m = matches[0]
        hist = store.price_history(m["id"])
        if not hist:
            return _ok(f"I haven't found a price on {m['name']} yet; it's checked "
                       f"{_describe_interval(m['interval_minutes'])}.", confidence=0.8)
        cur = m["currency"] or hist[-1]["currency"]
        prices = [h["price"] for h in hist]
        now_p, low, high = prices[-1], min(prices), max(prices)
        low_at = next(h["checked_at"] for h in hist if h["price"] == low)[:10]
        text = (f"{m['name']}: now {format_price(now_p, cur)}; lowest {format_price(low, cur)} (on {low_at}), "
                f"highest {format_price(high, cur)}, over {len(prices)} check{'s' if len(prices) != 1 else ''} "
                f"since {hist[0]['checked_at'][:10]}.")
        if len(prices) >= 2 and prices[0] > 0:
            change = (now_p - prices[0]) / prices[0] * 100
            if abs(change) >= 0.5:
                text += f" That's {abs(change):.0f}% {'down' if change < 0 else 'up'} since tracking started."
            else:
                text += " Unchanged since tracking started."
        if now_p == low and len(set(prices)) > 1:
            text += " It's at its lowest right now."
        if m["target_price"] is not None:
            gap = now_p - m["target_price"]
            text += (f" Below your target of {format_price(m['target_price'], cur)}." if gap <= 0 else
                     f" {format_price(gap, cur)} above your target of {format_price(m['target_price'], cur)}.")
        return _ok(text, data={"name": m["name"], "history": hist, "low": low, "high": high, "now": now_p},
                   confidence=0.95)

    def _stop_watching(self, entities: dict) -> dict:
        """Stop watching a page.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        store = self._monitor_store
        if store is None:
            return _err(_NO_MONITORING)
        target = _extract(entities, "name", "label", "url", "page", "query", "raw_query")
        monitors = store.list()
        if not monitors:
            return _ok("You're not watching any pages.", confidence=0.9)
        names = ", ".join(m["name"] for m in monitors)
        if not target:
            return _clarify(f"Which one should I stop watching? You have: {names}.")
        matches = store.find(target)
        if not matches:
            # NLU often hands over the whole sentence; accept a watch name inside it.
            low = target.lower()
            matches = [m for m in monitors if m["name"].lower() in low]
        if not matches:
            return _clarify(f"I don't have a watch matching {target!r}. You have: {names}.")
        if len(matches) > 1:
            return _clarify("That matches more than one watch: " + ", ".join(m["name"] for m in matches) + ". Which one?")
        m = matches[0]
        store.remove(m["id"])
        return _ok(f"Okay, I've stopped watching {m['name']}.", data={"name": m["name"]}, confidence=0.9)

    def _check_watches(self, entities: dict) -> dict:
        """Check watched pages right now instead of waiting for the heartbeat.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        store = self._monitor_store
        if store is None:
            return _err(_NO_MONITORING)
        monitors = store.list()
        if not monitors:
            return _ok("You're not watching any pages.", confidence=0.9)
        target = _extract(entities, "name", "label", "url", "page")
        if target:
            monitors = store.find(target)
            if not monitors:
                return _clarify(f"I don't have a watch matching {target!r}.")
        checked = self._run_checks(monitors[:_MAX_CHECKS_PER_RUN])
        text = self._deliver_alerts(respect_quiet=False)
        tail = ""
        if len(monitors) > _MAX_CHECKS_PER_RUN:
            tail = f" I checked the first {_MAX_CHECKS_PER_RUN}; ask again for the rest."
        if text:
            return _ok(text + tail, data={"checked": checked}, confidence=0.9)
        n = len(monitors[:_MAX_CHECKS_PER_RUN])
        return _ok(f"Nothing new on {n} watched page{'s' if n != 1 else ''}." + tail,
                   data={"checked": checked}, confidence=0.9)

    def check_web_monitors(self) -> Optional[str]:
        """Heartbeat hook: re-check whatever is due, return text to speak.

        Cadence lives here (each monitor has its own interval), so calling this
        on every tick is safe. Alerts raised during quiet hours are kept and
        delivered on the first tick after they end. Returns ``None`` when there
        is nothing to say. Never raises.

        Returns:
            Optional[str]: The text. None if ``store is None or self._monitor_browser is None`` or
                ``Exception`` is caught.
        """
        store = self._monitor_store
        if store is None or self._monitor_browser is None:
            return None
        try:
            due = store.due(self._now())[:_MAX_CHECKS_PER_RUN]
            if due:
                self._run_checks(due)
            return self._deliver_alerts(respect_quiet=True)
        except Exception:
            logger.exception("check_web_monitors failed.")
            return None

    def _run_checks(self, monitors: list[dict]) -> int:
        """Look at each page that is due.

        Args:
            monitors (list[dict]): The watched pages.

        Returns:
            int: The exit code: 0 when all went well.
        """
        done = 0
        try:
            for m in monitors:
                try:
                    self._check_monitor(m)
                    done += 1
                except Exception:
                    logger.exception("Checking monitor %r failed.", m.get("name"))
        finally:
            self._release_monitor_browser()
        return done

    def _check_monitor(self, m: dict) -> None:
        """Look at one page and note what changed.

        Args:
            m (dict): The watched page.
        """
        store = self._monitor_store
        now = self._now()
        try:
            text = self._run_in_monitor_thread(lambda: self._fetch_monitor_snapshot(m))
        except Exception:
            logger.warning("Monitor %r: fetch failed.", m["name"], exc_info=True)
            text = None
        if not text or not text.strip():
            count, should_alert = store.record_failure(m["id"], now)
            if should_alert:
                store.add_alert(
                    m["id"],
                    f"I couldn't read {m['name']} for {count} checks in a row. "
                    "The page may be down or its layout may have changed.",
                    now,
                )
            return
        snapshot = normalize(text)
        result = analyse_change(
            m["snapshot"], snapshot, keywords=m["keywords"], track_price=m["track_price"],
            old_price=m["last_price"], target_price=m["target_price"],
        )
        store.record_success(
            m["id"], snapshot=snapshot, now=now,
            changed=bool(m["snapshot"]) and snapshot != m["snapshot"],
            price=result["price"], currency=result["symbol"],
        )
        for alert in result["alerts"]:
            store.add_alert(m["id"], f"{m['name']}: {alert}", now)

    def _fetch_monitor_snapshot(self, m: dict) -> Optional[str]:
        """Page text for one monitor, or ``None`` on any failure.

        Args:
            m (dict): The watched page.

        Returns:
            Optional[str]: Page text for one monitor, or ``None`` on any failure.
        """
        browser = self._monitor_browser
        url = m["url"]
        self._polite_wait(url)
        scraper = self._scrapers.get(m["scraper"]) if m.get("scraper") else None
        if scraper is not None:
            return scraper.scrape(url, browser)
        if m.get("selector"):
            fetch_elements = getattr(browser, "fetch_elements", None)
            if not callable(fetch_elements):
                return None
            items = fetch_elements(url, m["selector"])
            return "\n".join(items) if items else None
        fetch_text = getattr(browser, "fetch_text", None)
        if callable(fetch_text):
            return fetch_text(url)
        text = browser.get_page_text(url)
        return None if (not text or text in _AGENT_ERROR_TEXTS) else text

    def _run_in_monitor_thread(self, fn: Callable[[], Any]) -> Any:
        """Run *fn* on the single monitor worker thread (see class docs).

        Args:
            fn (Callable[[], Any]): The function to run.

        Returns:
            Any: Response dict with the reply text under ``response``.
        """
        with self._pool_lock:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hephaestus-monitor")
            pool = self._pool
        return pool.submit(fn).result(timeout=_MONITOR_FETCH_TIMEOUT)

    def _release_monitor_browser(self) -> None:
        """Close a dedicated monitor browser after a batch so a daily check
        doesn't leave Chromium running all day. Never closes the chat browser.
        """
        browser = self._monitor_browser
        if browser is None or browser is self._browser:
            return
        close = getattr(browser, "close", None)
        if not callable(close):
            return
        try:
            self._run_in_monitor_thread(close)
        except Exception:
            logger.debug("monitor browser close raised; ignoring.", exc_info=True)

    def _deliver_alerts(self, *, respect_quiet: bool) -> Optional[str]:
        """Tell you what changed, unless you want quiet.

        Args:
            respect_quiet (bool): Whether to stay silent in your quiet hours.

        Returns:
            Optional[str]: The finished text. None if ``respect_quiet and self._in_quiet_hours()``
                or ``not alerts``.
        """
        store = self._monitor_store
        if respect_quiet and self._in_quiet_hours():
            return None
        alerts = store.pending_alerts()
        if not alerts:
            return None
        store.mark_delivered([a["id"] for a in alerts])
        texts = [a["text"] for a in alerts]
        if len(texts) > 3:
            return " ".join(texts[:3]) + f" Plus {len(texts) - 3} more watch alerts."
        return " ".join(texts)

    def _in_quiet_hours(self) -> bool:
        """Whether these are your quiet hours.

        Returns:
            bool: True if these are your quiet hours, otherwise False.
        """
        if not self._quiet_hours:
            return False
        start, end = self._quiet_hours
        hour = self._local_now().hour
        return start <= hour < end if start < end else (hour >= start or hour < end)

    def _polite_wait(self, url: str) -> None:
        """Space out requests to the same site. Slots are reserved under
        a lock, so two threads hitting one host queue instead of racing.

        Args:
            url (str): URL to fetch or open.
        """
        if self._min_host_interval <= 0:
            return
        host = host_of(url)
        if not host:
            return
        with self._host_lock:
            now = self._clock()
            last = self._host_last.get(host)
            wait = 0.0 if last is None else max(0.0, self._min_host_interval - (now - last))
            wait = min(wait, _MAX_POLITE_WAIT)
            self._host_last[host] = now + wait
        if wait > 0:
            self._sleep(wait)

    def _fill_form(self, entities: dict) -> dict:
        """Fill a form saved under ``hephaestus.forms``.

        Selectors and values live in config, never in what's spoken, so a
        misheard command can't invent fields. Always two-phase: the first call
        only describes what would happen (host and field count, never the
        values) and the orchestrator asks for a yes before the second call
        touches the browser. Nothing is submitted unless the saved profile
        has a ``submit_selector``.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        action = _extract(entities, "action", "form_action").lower()
        if action in _FORM_SAVE_ACTIONS:
            return self._save_form(entities)
        if action in _FORM_FORGET_ACTIONS:
            return self._forget_form(entities)
        if action in _FORM_LIST_ACTIONS:
            return self._list_forms()
        if not self._forms:
            return _err(
                "No forms are saved yet. Say \"save the form at <address> as <name>\", or add "
                "them under hephaestus.forms in your config with a URL, the fields to fill "
                "and optionally a submit button."
            )
        listing = ", ".join(f["label"] for f in self._forms.values())
        query = _extract(entities, "form", "form_name", "name", "query", "raw_query")
        if not query:
            return _clarify(f"Which form should I fill? I have: {listing}.")
        low = query.lower()
        hits = [k for k in self._forms if k in low]
        if not hits:
            return _clarify(f"I don't have a form matching {query!r}. I have: {listing}.")
        key = max(hits, key=len)
        if sum(1 for k in hits if len(k) == len(key)) > 1:
            return _clarify(f"That matches more than one form: {listing}. Which one?")
        profile = self._forms[key]

        values = entities.get("values")
        values = {str(k): str(v) for k, v in values.items()} if isinstance(values, dict) else {}
        fields: dict[str, str] = {}
        missing: list[str] = []
        for selector, template in profile["fields"].items():
            def _fill(m, _missing=missing):
                """Put a saved answer into its place, or note that it is missing.

                Args:
                    m: The place to fill.
                    _missing: Collects the names that have no saved answer. Defaults to ``missing``.

                Returns:
                    The text to put in this place.
                """
                name = m.group(1)
                if name not in values:
                    if name not in _missing:
                        _missing.append(name)
                    return m.group(0)
                return values[name]
            fields[selector] = _PLACEHOLDER.sub(_fill, template)
        if missing:
            return _clarify("To fill that form I also need: " + ", ".join(missing) + ".")

        submit = profile["submit_selector"]
        host = host_of(profile["url"])
        if not entities.get("_confirmed"):
            action = "and submit it" if submit else "without submitting it"
            keep = {k: v for k, v in entities.items() if k != "_confirmed"}
            keep["form"] = profile["label"]
            return {
                "response": (
                    f"Fill in the {profile['label']} form at {host} ({len(fields)} "
                    f"field{'s' if len(fields) != 1 else ''}) {action}? Say yes to go ahead."
                ),
                "data": {"form": profile["label"], "url": profile["url"], "fields": len(fields),
                         "submit": bool(submit)},
                "confidence": 0.9,
                "needs_confirmation": True,
                "confirm_intent": "fill_form",
                "confirm_entities": keep,
                "confirm_label": f"fill in the {profile['label']} form",
            }

        self._polite_wait(profile["url"])
        try:
            result = self._browser.fill_form(profile["url"], fields, submit)
        except Exception:
            logger.exception("fill_form() raised for form %r.", profile["label"])
            return _err(f"Something went wrong filling the {profile['label']} form.")
        if not result or not str(result).strip():
            return _err(f"I tried the {profile['label']} form but got no response from the browser.")
        result = str(result).strip()
        return _ok(result, data={"form": profile["label"], "submitted": result.startswith("Form submitted")},
                   confidence=0.85)

    def _list_forms(self) -> dict:
        """List the forms whose answers are saved.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if not self._forms:
            return _ok("No forms are saved yet.", data={"forms": []}, confidence=0.9)
        names = [f["label"] for f in self._forms.values()]
        return _ok("I have these forms: " + ", ".join(names) + ".",
                   data={"forms": names}, confidence=0.9)

    def _save_form(self, entities: dict) -> dict:
        """Save a form by voice without anyone speaking a selector.

        The page is opened read-only and its text fields are listed; each one
        becomes a ``{placeholder}`` asked for when the form is filled, unless
        a value was given now (``values``), in which case it is kept as fixed
        text. Password, card, ID and one-time-code fields are never offered.
        The saved form has no submit button unless ``submit`` is true, so
        nothing is sent without that being asked for. Filling a saved form
        still needs a spoken yes.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name = re.sub(r"\s+", " ", _extract(entities, "form", "form_name", "name")).strip()[:40]
        raw_url = _extract(entities, "url", "link", "page", "address")
        if not name:
            return _clarify("What should I call this form?")
        if not raw_url:
            return _clarify("Which page is the form on? Give me its address.")
        key = name.lower()
        if key in self._config_forms:
            return _err(f"The {name} form is set up in your config, so I can't change it from here.")
        if key not in self._saved_forms and len(self._saved_forms) >= _MAX_SAVED_FORMS:
            return _err(f"I can only keep {_MAX_SAVED_FORMS} saved forms. Forget one first.")
        url, problem = validate_monitor_url(raw_url)
        if problem:
            return _err(f"I can't use that address: {problem}.")
        discover = getattr(self._browser, "discover_form_fields", None)
        if discover is None:
            return _err("This browser can't read a page's form fields.")
        self._polite_wait(url)
        try:
            found = discover(url)
        except Exception:
            logger.exception("discover_form_fields() raised for %r.", name)
            return _err("Something went wrong reading that page.")
        if not found:
            return _err("I couldn't open that page to read its form.")
        fields = found.get("fields") or []
        left_out = int(found.get("skipped_sensitive") or 0)
        if not fields:
            extra = (f" I left out {left_out} sensitive field(s) such as passwords and card numbers."
                     if left_out else "")
            return _err("I didn't find any text fields I can fill on that page." + extra)

        given = entities.get("values")
        given = {_form_key(k): str(v) for k, v in given.items()} if isinstance(given, dict) else {}
        templates: dict[str, str] = {}
        fixed: list[str] = []
        asked: list[str] = []
        for f in fields:
            value = _match_given(given, f["key"])
            if value is not None and "{" not in value and "}" not in value:
                templates[f["selector"]] = value
                fixed.append(f["key"])
            else:
                templates[f["selector"]] = "{" + f["key"] + "}"
                asked.append(f["key"])
        submit = found.get("submit_selector") if _truthy(entities.get("submit")) else None

        profile = {"label": name, "url": url, "fields": templates, "submit_selector": submit}
        with self._forms_lock:
            self._saved_forms[key] = profile
            self._forms[key] = profile
            persisted = self._persist_saved_forms()
        parts = [f"Saved the {name} form at {host_of(url)} with {len(fields)} field"
                 f"{'s' if len(fields) != 1 else ''}."]
        if fixed:
            parts.append("I'll fill in " + ", ".join(fixed) + " myself.")
        if asked:
            parts.append("I'll ask you for " + ", ".join(asked) + " each time.")
        parts.append("It will be submitted after you say yes." if submit else
                     "I won't submit it; to have me submit, save it again and say so.")
        if left_out:
            parts.append(f"I left out {left_out} sensitive field(s) (passwords, cards, IDs); "
                         "you'll need to fill those yourself.")
        if not persisted:
            parts.append("I couldn't write it to disk, so it will be forgotten when I restart.")
        return _ok(" ".join(parts), data={
            "form": name, "fields": len(fields), "fixed": fixed, "asked": asked,
            "submit": bool(submit), "skipped_sensitive": left_out, "persisted": persisted,
        }, confidence=0.9)

    def _forget_form(self, entities: dict) -> dict:
        """Forget the saved answers of a form.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        query = _extract(entities, "form", "form_name", "name", "query", "raw_query").lower()
        if not query:
            return _clarify("Which saved form should I forget?")
        hits = [k for k in {**self._saved_forms, **self._config_forms} if k in query]
        if not hits:
            return _clarify(f"I don't have a form matching {query!r}.")
        key = max(hits, key=len)
        if key in self._config_forms:
            return _err(f"The {self._config_forms[key]['label']} form is set up in your config, "
                        "so I can't forget it from here.")
        with self._forms_lock:
            label = self._saved_forms.pop(key)["label"]
            self._forms.pop(key, None)
            persisted = self._persist_saved_forms()
        note = "" if persisted else " I couldn't update the file on disk."
        return _ok(f"Forgot the {label} form.{note}", data={"form": label}, confidence=0.9)

    def _persist_saved_forms(self) -> bool:
        """Write voice-saved forms to ``forms_store_path`` (atomically).
        Returns False when there is nowhere to write or the write failed.

        Returns:
            bool: True if that was done, otherwise False.
        """
        path = self._forms_store_path
        if not path:
            return False
        payload = {
            p["label"]: {"url": p["url"], "fields": p["fields"],
                         "submit_selector": p["submit_selector"]}
            for p in self._saved_forms.values()
        }
        try:
            folder = os.path.dirname(os.path.abspath(path))
            os.makedirs(folder, exist_ok=True)
            tmp = f"{path}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
            return True
        except OSError:
            logger.exception("Could not save forms to %s.", path)
            return False

    def scrape_url(self, url: str) -> str:
        """Fetch *url* and return its readable text content.

        A registered site scraper is tried first and its output is
        returned in full (up to ``_SCRAPER_TEXT_CAP`` chars); if none matches,
        or it can't read the page, the generic scraper runs. Requests to the
        same site are spaced by ``min_host_interval``.

        Args:
            url (str): The address of the page.

        Returns:
            str: The text.

        Raises:
            BrowserAgentError: When the wrapped operation fails.
            PrometheusError: If ``not self._is_ready()``.
        """
        if not self._is_ready():
            raise PrometheusError("Browser automation is not available.")
        self._polite_wait(url)
        scraper = self._scrapers.find(url)
        if scraper is not None:
            try:
                scraped = scraper.scrape(url, self._browser)
            except Exception:
                logger.exception("Scraper %r raised for %r; using generic scrape.", scraper.name, url)
                scraped = None
            if scraped and scraped.strip():
                return scraped.strip()[:_SCRAPER_TEXT_CAP]
        try:
            text: str = self._browser.get_page_text(url)
        except Exception as exc:
            # This method (and search_and_summarize below) is documented as
            # a direct-call helper for OTHER modules that bypass handle()'s
            # own try/except — so a raw browser-agent crash must not escape
            # here uncaught, same guarantee every intent handler above gets.
            raise BrowserAgentError(f"get_page_text failed for {url!r}: {exc}") from exc
        return (text or "").strip()

    def search_and_summarize(self, query: str, max_results: int = 3) -> list[dict[str, str]]:
        """Search the web for *query* and return up to *max_results* results,
        each scraped for a short text summary.

        Returns a list of ``{"title": ..., "url": ..., "summary": ...}``
        dicts (``url``/``summary`` may be empty if unavailable — the browser
        agent's search only guarantees titles; scraping each result page is
        best-effort and failures are skipped rather than raised).

        Args:
            query (str): The words to look for.
            max_results (int): How many to give at most. Defaults to ``3``.

        Returns:
            list[dict[str, str]]: A list of ``{"title".

        Raises:
            BrowserAgentError: When the wrapped operation fails.
            PrometheusError: If ``not self._is_ready()``.
        """
        if not self._is_ready():
            raise PrometheusError("Browser automation is not available.")

        try:
            raw_results = self._browser.search_web_results(query, max_results=max_results) \
                if hasattr(self._browser, "search_web_results") \
                else [{"title": t, "url": ""} for t in _split_titles(self._browser.search_web(query))]
        except Exception as exc:
            raise BrowserAgentError(f"web search failed for {query!r}: {exc}") from exc

        out: list[dict[str, str]] = []
        for r in raw_results[:max_results]:
            title = (r.get("title") or "").strip()
            url = (r.get("url") or "").strip()
            summary = ""
            if url:
                try:
                    summary = self.scrape_url(url)
                except Exception:
                    logger.debug("search_and_summarize: scrape failed for %r; skipping summary.", url)
            out.append({"title": title, "url": url, "summary": summary})
        return out


def _split_titles(joined: str) -> list[str]:
    """Fallback for browser agents without search_web_results(): split the
    legacy ``" | "``-joined title string search_web() returns.

    Args:
        joined (str): The titles in one text.

    Returns:
        list[str]: Fallback for browser agents without search_web_results(): split the legacy ``" |
            "``-joined title string search_web() returns.
    """
    if not joined or joined.startswith("No results") or joined.startswith("Search failed"):
        return []
    return [t.strip() for t in joined.split(" | ") if t.strip()]


def _looks_like_url(value: str) -> bool:
    """Return True if *value* plausibly represents a URL.

    Accepts:
    - Strings starting with ``http://`` or ``https://``
    - Strings starting with ``www.``
    - Strings containing a dot followed by a known TLD token
      (lightweight heuristic, not RFC-compliant)

    Args:
        value (str): The value.

    Returns:
        bool: True if *value* plausibly represents a URL, otherwise False.
    """
    lower = value.lower()
    if lower.startswith(("http://", "https://", "www.")):
        return True
    # Minimal heuristic: at least one dot with something on both sides
    parts = lower.split(".")
    return len(parts) >= 2 and all(p for p in parts)


def _parse_price_value(raw: Any) -> Optional[float]:
    """'₹50,000', 'Rs. 499.50', '$20' or a bare number -> float, else None.

    Args:
        raw (Any): The price as it stands on the page.

    Returns:
        Optional[float]: The parsed price value.
    """
    m = re.search(r"\d[\d,]*(?:\.\d+)?", str(raw))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _as_list(value: Any) -> list[str]:
    """Entity that may be a list or a comma/"and"-separated string.

    Args:
        value (Any): The value to work on.

    Returns:
        list[str]: Entity that may be a list or a comma/"and"-separated string.
    """
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(v) for v in value]
    else:
        items = re.split(r",|;|\band\b|\bor\b", str(value))
    return [i.strip().strip("\"'“”") for i in items if i and i.strip().strip("\"'“”")]


def _join_words(words: list[str]) -> str:
    """Join words with commas and "or".

    Args:
        words (list[str]): Words to work on.

    Returns:
        str: The finished text.
    """
    if len(words) <= 1:
        return "".join(words)
    return ", ".join(words[:-1]) + " or " + words[-1]


def _default_watch_name(url: str) -> str:
    """Name a watched page after its address.

    Args:
        url (str): URL to fetch or open.

    Returns:
        str: A watched page after its address.
    """
    host = host_of(url).removeprefix("www.")
    path = url.split("://", 1)[-1].split("/", 1)[1:] or [""]
    tail = path[0].split("?")[0].strip("/").split("/")[-1]
    return f"{host} {tail}".strip() if tail else host


def _parse_interval_minutes(entities: dict) -> Optional[int]:
    """Minutes between checks. ``None`` = not specified; ``0`` = unparseable.

    Args:
        entities (dict): Entities the NLU extracted for this request.

    Returns:
        Optional[int]: The parsed interval minutes.
    """
    for key, factor in (("interval_minutes", 1), ("interval_hours", 60), ("interval_days", 1440)):
        raw = entities.get(key)
        if raw not in (None, ""):
            try:
                return max(0, int(float(raw) * factor))
            except (TypeError, ValueError):
                return 0
    text = _extract(entities, "interval", "frequency", "schedule").lower()
    if not text:
        return None
    if re.search(r"twice a day|twice daily", text):
        return 12 * 60
    if re.fullmatch(r"(every\s*)?(hourly|hour)|every hour|each hour", text):
        return 60
    if re.fullmatch(r"(daily|every day|each day|day|once a day)", text):
        return 24 * 60
    if re.fullmatch(r"(weekly|every week|each week|week|once a week)", text):
        return 7 * 24 * 60
    m = re.search(r"(\d+(?:\.\d+)?)\s*(minute|min|hour|hr|day|week)s?", text)
    if m:
        return max(0, int(float(m.group(1)) * _INTERVAL_UNITS[m.group(2)]))
    return 0


def _describe_interval(minutes: int) -> str:
    """Write how often a page is looked at.

    Args:
        minutes (int): Duration in minutes.

    Returns:
        str: The text.
    """
    if minutes % (7 * 24 * 60) == 0:
        n = minutes // (7 * 24 * 60)
        return "weekly" if n == 1 else f"every {n} weeks"
    if minutes % (24 * 60) == 0:
        n = minutes // (24 * 60)
        return "daily" if n == 1 else f"every {n} days"
    if minutes % 60 == 0:
        n = minutes // 60
        return "hourly" if n == 1 else f"every {n} hours"
    return f"every {minutes} minutes"


def _clean_quiet_hours(value: Any) -> Optional[tuple[int, int]]:
    """Read the hours in which you aren't told anything.

    Args:
        value (Any): The value to work on.

    Returns:
        Optional[tuple[int, int]]: The cleaned quiet hours.
    """
    try:
        start, end = int(value[0]), int(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (0 <= start <= 23 and 0 <= end <= 24) or start == end:
        return None
    return start, end


def _form_key(name: Any) -> str:
    """Normalise a spoken field name the way saved field keys are made.

    Args:
        name (Any): Name to use.

    Returns:
        str: The value in its usual form.
    """
    return re.sub(r"[^a-z0-9]+", "_", str(name or "").lower()).strip("_")


def _match_given(given: dict[str, str], key: str) -> Optional[str]:
    """The value spoken for a field, matching its key exactly or by one
    containing the other (``email`` for ``email_address``); None if none.

    Args:
        given (dict[str, str]): The answers in your request.
        key (str): Lookup key.

    Returns:
        Optional[str]: The value spoken for a field, matching its key exactly or by one containing
            the other (``email`` for ``email_address``); None if none.
    """
    if key in given:
        return given[key]
    for spoken, value in given.items():
        if len(spoken) >= 3 and (spoken in key or key in spoken):
            return value
    return None


def _load_saved_forms(path: Optional[str]) -> dict[str, dict]:
    """Read voice-saved forms back from *path*, validated like config forms.
    A missing or unreadable file means no saved forms; it never stops startup.

    Args:
        path (Optional[str]): Where the file is.

    Returns:
        dict[str, dict]: What was collected, with ``str`` keys.
    """
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable saved-forms file %s.", path, exc_info=True)
        return {}
    return _clean_forms(raw if isinstance(raw, dict) else {})


def _clean_forms(forms: Optional[dict]) -> dict[str, dict]:
    """Validate ``hephaestus.forms`` config. A bad profile is logged and
    skipped; it must not stop the module (or Hestia) from starting.

    Args:
        forms (Optional[dict]): The forms from the settings.

    Returns:
        dict[str, dict]: The cleaned forms.

    Raises:
        ValueError: If ``problem or not label or (not isinstance(fields, dict)) or (not fields)``.
    """
    out: dict[str, dict] = {}
    for name, cfg in (forms or {}).items():
        label = str(name).strip()
        try:
            url, problem = validate_monitor_url(str((cfg or {}).get("url", "")))
            fields = (cfg or {}).get("fields") or {}
            if problem or not label or not isinstance(fields, dict) or not fields:
                raise ValueError(problem or "needs a name, a url and at least one field")
            out[label.lower()] = {
                "label": label,
                "url": url,
                "fields": {str(k): str(v) for k, v in fields.items()},
                "submit_selector": (str((cfg or {}).get("submit_selector") or "").strip() or None),
            }
        except Exception as exc:
            logger.warning("Ignoring hephaestus form %r: %s", name, exc)
    return out
