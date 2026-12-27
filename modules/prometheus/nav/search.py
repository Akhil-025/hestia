"""
Search across providers, in order of preference, merging and de-duplicating results:

* SearXNG (your own metasearch instance; most private) when ``search.searxng_url`` is set
* Tavily, TinyFish and Exa when they have a (free) key
* DuckDuckGo via ``ddgs`` (no key needed)
* Hestia's headless browser as the last resort

Focus modes: web, news (dated, recent), academic (arXiv + Semantic Scholar, with citation counts), discussions
(Reddit, Hacker News, Stack Exchange, forums), video (YouTube), code (GitHub, Stack Overflow, docs), and site: filters.
Time filters: day / week / month / year.
"""
from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib.parse import quote_plus, urlparse

logger = logging.getLogger(__name__)

_JUNK = ("duckduckgo.com/y.js", "bing.com/aclick", "googleadservices", "/aclk?", "doubleclick")
FOCUS_SITES = {
    "discussions": ["reddit.com", "news.ycombinator.com", "stackexchange.com", "quora.com"],
    "video": ["youtube.com"],
    "code": ["github.com", "stackoverflow.com"],
}


@dataclass
class Hit:
    """Hit record."""
    title: str
    url: str
    snippet: str = ""
    date: str = ""
    engine: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def domain(self) -> str:
        """The site of the result.

        Returns:
            str: The site of the result.
        """
        return (urlparse(self.url).hostname or "").removeprefix("www.")


def detect_focus(text: str) -> tuple[str, Optional[str]]:
    """(focus, timelimit d/w/m/y or None) from the request wording.

    Args:
        text (str): The text to work on.

    Returns:
        tuple[str, Optional[str]]: In this order: ``focus`` and ``tl``.
    """
    t = (text or "").lower()
    focus = "web"
    if re.search(r"\b(?:papers?|research(?:ers)? (?:say|show)|studies|study|academic|scholarly|arxiv|journal|peer[- ]reviewed|literature)\b", t):
        focus = "academic"
    elif re.search(r"\b(?:news|headlines|latest|breaking|this week'?s|today'?s|announced|update[sd]?)\b", t):
        focus = "news"
    elif re.search(r"\b(?:reddit|forums?|people say|opinions?|discussions?|hacker news|experiences?|reviews from users)\b", t):
        focus = "discussions"
    elif re.search(r"\b(?:youtube|videos?|tutorial video)\b", t):
        focus = "video"
    elif re.search(r"\b(?:github|stack ?overflow|code|library|api docs?|error|exception|python|javascript|npm|pip)\b", t) and \
            re.search(r"\b(?:how|why|fix|error|example|use|install)\b", t):
        focus = "code"
    tl = None
    if re.search(r"\b(?:today|past day|last 24 hours|breaking)\b", t):
        tl = "d"
    elif re.search(r"\b(?:this week|past week|last week|last 7 days)\b", t):
        tl = "w"
    elif re.search(r"\b(?:this month|past month|last month|recent(?:ly)?)\b", t):
        tl = "m"
    elif re.search(r"\b(?:this year|past year|last year|20\d\d)\b", t) and focus == "news":
        tl = "y"
    if focus == "news" and tl is None:
        tl = "m"
    return focus, tl


class Searcher:
    """Asks several search services at once and joins what they find."""
    def __init__(self, searxng_url: Optional[str] = None, browser_search: Optional[Callable] = None,
                 http_get: Optional[Callable] = None, ddgs_factory: Optional[Callable] = None, region: str = "in-en"):
        """Initialise the ``Searcher``.

        Args:
            searxng_url (Optional[str]): The address of your own search service. Optional.
            browser_search (Optional[Callable]): Searches with the browser when nothing else
                answers. Optional.
            http_get (Optional[Callable]): Fetches an address; for tests. Optional.
            ddgs_factory (Optional[Callable]): Makes the DuckDuckGo search; for tests. Optional.
            region (str): The region for the search, such as ``in-en``. Defaults to ``'in-en'``.
        """
        self.searxng_url = (searxng_url or "").rstrip("/") or None
        self.browser_search = browser_search
        self.region = region
        self._ddgs_factory = ddgs_factory
        if http_get is None:
            import requests
            sess = requests.Session()
            sess.headers["User-Agent"] = "Hestia/1.0 (local assistant)"
            http_get = sess.get
        self.http_get = http_get

    # -- providers ---------------------------------------------------------------------------------------------------
    def _ddgs(self, query, n, timelimit, news):
        """Search with DuckDuckGo.

        Args:
            query: The user's query.
            n: How many items to return.
            timelimit: How old results may be: ``d``, ``w``, ``m`` or ``y``.
            news: Whether to search the news only.

        Returns:
            The results.
        """
        try:
            if self._ddgs_factory:
                d = self._ddgs_factory()
            else:
                from ddgs import DDGS
                d = DDGS()
            if news:
                raw = d.news(query, region=self.region, max_results=n, timelimit=timelimit or "m")
                return [Hit(x.get("title", ""), x.get("url") or x.get("href", ""), x.get("body", ""),
                            x.get("date", ""), "ddgs-news", {"source": x.get("source", "")}) for x in raw]
            raw = d.text(query, region=self.region, max_results=n, timelimit=timelimit)
            return [Hit(x.get("title", ""), x.get("href") or x.get("url", ""), x.get("body", ""), "", "ddgs") for x in raw]
        except Exception as exc:
            logger.info("ddgs search failed: %s", exc)
            return []

    def _searxng(self, query, n, timelimit, news):
        """Search with your own SearXNG, if you have one.

        Args:
            query: The user's query.
            n: How many items to return.
            timelimit: How old results may be: ``d``, ``w``, ``m`` or ``y``.
            news: Whether to search the news only.

        Returns:
            The results.
        """
        if not self.searxng_url:
            return []
        params = f"q={quote_plus(query)}&format=json" + ("&categories=news" if news else "")
        if timelimit:
            params += "&time_range=" + {"d": "day", "w": "week", "m": "month", "y": "year"}[timelimit]
        try:
            r = self.http_get(f"{self.searxng_url}/search?{params}", timeout=12)
            data = r.json()
        except Exception as exc:
            logger.info("SearXNG search failed: %s", exc)
            return []
        return [Hit(x.get("title", ""), x.get("url", ""), x.get("content", ""), x.get("publishedDate") or "", "searxng")
                for x in data.get("results", [])[:n]]

    def _api(self, query, n):
        """Search with services that need a key, if one is set.

        Args:
            query: The user's query.
            n: How many items to return.

        Returns:
            The results.
        """
        out = []
        key = os.environ.get("TAVILY_API_KEY", "").strip()
        if key:
            try:
                import requests
                from core import api_hub
                api_hub.spend("tavily")
                r = requests.post("https://api.tavily.com/search", json={"query": query, "max_results": n},
                                  headers={"Authorization": f"Bearer {key}"}, timeout=15)
                out += [Hit(x.get("title", ""), x.get("url", ""), x.get("content", ""), "", "tavily") for x in r.json().get("results", [])]
            except Exception as exc:
                logger.info("Tavily failed: %s", exc)
        if not out:
            out = self._hub(query, n)
        return out

    @staticmethod
    def _hub(query, n):
        """TinyFish and Exa, when they have a key (core/api_hub.py).

        Args:
            query: The user's query.
            n: How many items to return.

        Returns:
            What the first of them finds.
        """
        from core import api_hub as hub
        ways = (("tinyfish", lambda: [Hit(x.get("title") or "", x["url"], x.get("snippet") or "", str(x.get("date") or ""), "tinyfish")
                                      for x in (hub.get("tinyfish", "https://api.search.tinyfish.ai", {"query": query, "location": "IN", "language": "en"}, ttl=900, timeout=15) or {}).get("results", [])[:n]]),
                ("exa", lambda: [Hit(x.get("title") or "", x["url"], " ".join(str(x.get("text") or "").split())[:400], str(x.get("publishedDate") or "")[:10], "exa")
                                 for x in (hub.get("exa", "https://api.exa.ai/search", body={"query": query, "numResults": n, "contents": {"text": {"maxCharacters": 400}}}, ttl=900, timeout=15) or {}).get("results", [])]))
        if not any(hub.ready(name) for name, _ in ways):
            return []
        try:
            return hub.first(*ways)[1]
        except ValueError as exc:
            logger.info("The search services failed: %s", exc)
            return []

    def _arxiv(self, query, n):
        """Search arXiv for papers.

        Args:
            query: The user's query.
            n: How many items to return.

        Returns:
            The results.
        """
        try:
            r = self.http_get("https://export.arxiv.org/api/query?search_query=all:" + quote_plus(query)
                              + f"&start=0&max_results={n}&sortBy=relevance", timeout=15)
            from lxml import etree
            root = etree.fromstring(r.content)
        except Exception as exc:
            logger.info("arXiv failed: %s", exc)
            return []
        ns = {"a": "http://www.w3.org/2005/Atom"}
        out = []
        for e in root.findall("a:entry", ns):
            title = " ".join((e.findtext("a:title", "", ns) or "").split())
            url = e.findtext("a:id", "", ns)
            summ = " ".join((e.findtext("a:summary", "", ns) or "").split())
            date = (e.findtext("a:published", "", ns) or "")[:10]
            authors = [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)][:4]
            out.append(Hit(title, url, summ[:600], date, "arxiv", {"authors": authors}))
        return out

    def _semantic_scholar(self, query, n):
        """Search Semantic Scholar for papers.

        Args:
            query: The user's query.
            n: How many items to return.

        Returns:
            The results.
        """
        try:
            r = self.http_get("https://api.semanticscholar.org/graph/v1/paper/search?query=" + quote_plus(query)
                              + f"&limit={n}&fields=title,url,abstract,year,citationCount,authors,venue,openAccessPdf",
                              timeout=15)
            data = r.json()
        except Exception as exc:
            logger.info("Semantic Scholar failed: %s", exc)
            return []
        out = []
        for p in data.get("data", []) or []:
            url = ((p.get("openAccessPdf") or {}).get("url")) or p.get("url") or ""
            out.append(Hit(p.get("title", ""), url, (p.get("abstract") or "")[:600], str(p.get("year") or ""),
                           "semanticscholar", {"citations": p.get("citationCount"), "venue": p.get("venue"),
                                               "authors": [a.get("name") for a in (p.get("authors") or [])[:4]]}))
        return out

    # -- public --------------------------------------------------------------------------------------------------------
    def search(self, query: str, n: int = 8, focus: str = "web", timelimit: Optional[str] = None,
               sites: Optional[list] = None) -> list[Hit]:
        """Search the web, papers or news, and put the best results first.

        Args:
            query (str): The user's query.
            n (int): How many items to return. Defaults to ``8``.
            focus (str): What the answer should pay attention to. Defaults to ``'web'``.
            timelimit (Optional[str]): How old results may be: ``d``, ``w``, ``m`` or ``y``.
                Optional.
            sites (Optional[list]): Only these sites. Optional.

        Returns:
            list[Hit]: The entries, each a ``Hit``.
        """
        q = query
        sites = list(sites or []) + FOCUS_SITES.get(focus, [])
        if sites:
            q += " (" + " OR ".join(f"site:{s}" for s in sites) + ")"
        news = focus == "news"
        jobs = []
        with ThreadPoolExecutor(max_workers=4) as ex:
            if focus == "academic":
                jobs += [ex.submit(self._arxiv, query, n), ex.submit(self._semantic_scholar, query, n)]
            jobs += [ex.submit(self._searxng, q, n, timelimit, news), ex.submit(self._ddgs, q, n, timelimit, news)]
            if not self.searxng_url:
                jobs.append(ex.submit(self._api, q, n))
            results = []
            for j in jobs:
                try:
                    results.append(j.result(timeout=25))
                except Exception:
                    results.append([])
        merged = _interleave(results)
        if not merged and self.browser_search is not None:
            try:
                merged = [Hit(x.get("title", ""), x.get("url", ""), "", "", "browser") for x in self.browser_search(q, n)]
            except Exception:
                logger.debug("browser search failed", exc_info=True)
        return _dedupe(merged)[: max(n, 1) * (2 if focus == "academic" else 1)]


def _interleave(lists: list[list[Hit]]) -> list[Hit]:
    """Take turns between several lists.

    Args:
        lists (list[list[Hit]]): The results of each service.

    Returns:
        list[Hit]: The entries, each a ``Hit``.
    """
    out, i = [], 0
    while any(i < len(lst) for lst in lists):
        for lst in lists:
            if i < len(lst):
                out.append(lst[i])
        i += 1
    return out


def _norm(url: str) -> str:
    """Write an address so that spellings can be compared.

    Args:
        url (str): URL to fetch or open.

    Returns:
        str: An address so that spellings can be compared.
    """
    p = urlparse(url)
    return (p.hostname or "").removeprefix("www.") + p.path.rstrip("/")


def _dedupe(hits: list[Hit]) -> list[Hit]:
    """Leave out results with the same address.

    Args:
        hits (list[Hit]): The results.

    Returns:
        list[Hit]: The entries, each a ``Hit``.
    """
    seen, out = set(), []
    for h in hits:
        if not h.url.startswith("http") or any(j in h.url for j in _JUNK) or not h.title:
            continue
        k = _norm(h.url)
        if k in seen:
            continue
        seen.add(k)
        out.append(h)
    return out
