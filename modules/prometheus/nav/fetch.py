"""
Fetching pages: plain HTTP first (fast, no JavaScript), the headless browser for pages that need JavaScript, PDFs
read directly. Tracking parameters are stripped, responses are capped, results are cached for an hour, and every page
read is kept in a local full-text store (``data/web_pages.db``) so "that article you read me last week" is findable.
"""
from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from .extract import Page, parse_html, parse_pdf

logger = logging.getLogger(__name__)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36 Hestia/1.0")
MAX_BYTES = 6_000_000
_TRACKING = re.compile(r"^(?:utm_\w+|fbclid|gclid|dclid|msclkid|mc_cid|mc_eid|igshid|yclid|_hsenc|_hsmi|ref_src|"
                       r"spm|scid|si|trk|vero_id|oly_\w+|__s)$", re.I)

# Ad and tracker hosts blocked in Hestia's own browser (and never fetched). Small, high-impact list; add EasyList-style
# hosts files with hephaestus.browser.blocklist_file.
TRACKER_HOSTS = {
    "doubleclick.net", "googlesyndication.com", "googleadservices.com", "google-analytics.com", "googletagmanager.com",
    "googletagservices.com", "adservice.google.com", "pagead2.googlesyndication.com", "connect.facebook.net",
    "facebook.net", "analytics.twitter.com", "ads-twitter.com", "static.ads-twitter.com", "bat.bing.com",
    "scorecardresearch.com", "quantserve.com", "quantcount.com", "criteo.com", "criteo.net", "taboola.com",
    "outbrain.com", "adnxs.com", "rubiconproject.com", "pubmatic.com", "openx.net", "casalemedia.com",
    "advertising.com", "adsrvr.org", "amazon-adsystem.com", "moatads.com", "hotjar.com", "mixpanel.com",
    "segment.io", "segment.com", "fullstory.com", "mouseflow.com", "crazyegg.com", "clarity.ms", "newrelic.com",
    "nr-data.net", "chartbeat.com", "chartbeat.net", "parsely.com", "branch.io", "app-measurement.com",
    "adform.net", "serving-sys.com", "smartadserver.com", "teads.tv", "yieldmo.com", "sharethrough.com",
    "33across.com", "indexww.com", "media.net", "zedo.com", "bidswitch.net", "contextweb.com", "lijit.com",
    "adroll.com", "pinimg.com/ct", "ct.pinterest.com", "snap.licdn.com", "px.ads.linkedin.com", "tiktok-analytics.com",
    "analytics.tiktok.com", "yandex.ru/metrika", "mc.yandex.ru", "matomo.cloud", "cdn.onesignal.com", "onesignal.com",
    "pushcrew.com", "adcolony.com", "unityads.unity3d.com", "applovin.com", "inmobi.com", "mopub.com",
}


def load_blocklist(path: Optional[str]) -> set:
    """Read the list of sites that are never asked.

    Args:
        path (Optional[str]): Filesystem path to work on.

    Returns:
        set: The list of sites that are never asked.
    """
    hosts = set(TRACKER_HOSTS)
    if not path:
        return hosts
    try:
        for line in Path(path).expanduser().read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "!", "[")):
                continue
            m = re.match(r"^(?:0\.0\.0\.0|127\.0\.0\.1)\s+(\S+)", line) or re.match(r"^\|\|([^/^$]+)\^", line) or \
                re.match(r"^([a-z0-9.-]+\.[a-z]{2,})$", line, re.I)
            if m:
                hosts.add(m.group(1).lower())
    except OSError:
        logger.warning("Couldn't read the blocklist %s", path)
    return hosts


def is_blocked(url: str, hosts: set) -> bool:
    """Return whether blocked.

    Args:
        url (str): URL to fetch or open.
        hosts (set): The blocked sites.

    Returns:
        bool: True if blocked, otherwise False.
    """
    host = (urlparse(url).hostname or "").lower()
    if not host:
        return False
    parts = host.split(".")
    return any(".".join(parts[i:]) in hosts for i in range(len(parts) - 1))


def clean_url(url: str) -> str:
    """Tidy an address and remove marks that only serve to follow you.

    Args:
        url (str): URL to fetch or open.

    Returns:
        str: The cleaned url.
    """
    url = (url or "").strip().strip("<>\"'")
    if not re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I):
        url = "https://" + url
    p = urlparse(url)
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)]
    return urlunparse((p.scheme, p.netloc.lower(), p.path or "/", p.params, urlencode(q), ""))


class PageStore:
    """Every page Hestia read, full-text searchable (SQLite FTS5)."""

    def __init__(self, path="data/web_pages.db"):
        """Initialise the ``PageStore``.

        Args:
            path (str): Filesystem path to work on. Defaults to ``'data/web_pages.db'``.
        """
        self.path = Path(path)
        self._lock = threading.Lock()
        self._ok = True
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._conn() as c:
                c.execute("CREATE TABLE IF NOT EXISTS pages (url TEXT PRIMARY KEY, title TEXT, site TEXT, "
                          "fetched REAL, published TEXT, text TEXT)")
                try:
                    c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(url UNINDEXED, title, text)")
                except sqlite3.OperationalError:
                    self._ok = False
        except (OSError, sqlite3.Error):
            logger.warning("Page store unavailable at %s", path, exc_info=True)
            self._ok = False

    def _conn(self):
        """Open the store of pages.

        Returns:
            The store of pages.
        """
        return sqlite3.connect(str(self.path), timeout=5)

    def add(self, page: Page) -> None:
        """Keep a page.

        Args:
            page (Page): Page to work on.
        """
        if not self._ok or not page.text:
            return
        try:
            with self._lock, self._conn() as c:
                c.execute("INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?)",
                          (page.url, page.title, page.domain, time.time(), page.published, page.text[:200_000]))
                c.execute("DELETE FROM pages_fts WHERE url = ?", (page.url,))
                c.execute("INSERT INTO pages_fts VALUES (?,?,?)", (page.url, page.title, page.text[:200_000]))
        except sqlite3.Error:
            logger.debug("page store write failed", exc_info=True)

    def search(self, query: str, limit: int = 8, since: Optional[float] = None) -> list[dict]:
        """Find pages that were read before.

        Args:
            query (str): The user's query.
            limit (int): Maximum number of items to return. Defaults to ``8``.
            since (Optional[float]): Only from this time on. Optional.

        Returns:
            list[dict]: The entries, each a ``dict``.
        """
        if not self._ok:
            return []
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 2]
        if not terms:
            return []
        fts = " OR ".join(f'"{t}"' for t in terms)
        try:
            with self._conn() as c:
                rows = c.execute(
                    "SELECT p.url, p.title, p.site, p.fetched, snippet(pages_fts, 2, '[', ']', '…', 18) "
                    "FROM pages_fts f JOIN pages p ON p.url = f.url WHERE pages_fts MATCH ? "
                    + ("AND p.fetched >= ? " if since else "") + "ORDER BY bm25(pages_fts) LIMIT ?",
                    (fts, since, limit) if since else (fts, limit)).fetchall()
        except sqlite3.Error:
            return []
        return [dict(url=r[0], title=r[1], site=r[2], when=r[3], snippet=r[4]) for r in rows]


class Fetcher:
    """Reads web pages, politely and only once."""
    def __init__(self, session=None, browser_text: Optional[Callable[[str], Optional[str]]] = None,
                 store: Optional[PageStore] = None, timeout: float = 12.0, blocklist: Optional[set] = None,
                 cache_ttl: float = 3600.0):
        """Initialise the ``Fetcher``.

        Args:
            session: Session object to use. Optional.
            browser_text (Optional[Callable[[str], Optional[str]]]): Reads a page in a browser when
                it stays empty otherwise. Optional.
            store (Optional[PageStore]): Storage backend. Optional.
            timeout (float): Timeout in seconds. Defaults to ``12.0``.
            blocklist (Optional[set]): Sites that are never opened. Optional.
            cache_ttl (float): How many seconds a result is kept. Defaults to ``3600.0``.
        """
        if session is None:
            import requests
            session = requests.Session()
            session.headers.update({"User-Agent": UA, "Accept-Language": "en-IN,en;q=0.9"})
        self.session = session
        self.browser_text = browser_text
        self.store = store
        self.timeout = timeout
        self.blocklist = blocklist or set(TRACKER_HOSTS)
        self.cache_ttl = cache_ttl
        self._cache: "OrderedDict[str, tuple[float, Page]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, url: str, use_browser: bool = True) -> Optional[Page]:
        """Read a page: from the store, over the web, or in a browser when it needs one.

        Args:
            url (str): URL to fetch or open.
            use_browser (bool): Whether to read the page in a browser. Defaults to ``True``.

        Returns:
            Optional[Page]: A page. None if ``is_blocked(url, self.blocklist)``.
        """
        url = clean_url(url)
        if is_blocked(url, self.blocklist):
            return None
        with self._lock:
            hit = self._cache.get(url)
            if hit and time.time() - hit[0] < self.cache_ttl:
                self._cache.move_to_end(url)
                return hit[1]
        page = self._http(url)
        needs_js = page is None or len(page.text) < 200 or bool(
            re.search(r"enable javascript|requires? javascript|javascript is (?:disabled|required)|please turn on javascript",
                      page.text[:2000], re.I))
        if needs_js and use_browser and self.browser_text is not None:
            try:
                txt = self.browser_text(url)
            except Exception:
                logger.debug("browser fetch failed for %s", url, exc_info=True)
                txt = None
            if txt and len(txt) > len(page.text if page else ""):
                page = page or Page(url=url)
                page.text = txt
                page.kind = "rendered"
        if page is not None and len(page.text) < 200:
            page = self._reader(url, page)
        if page is not None:
            with self._lock:
                self._cache[url] = (time.time(), page)
                while len(self._cache) > 300:
                    self._cache.popitem(last=False)
            if self.store is not None:
                self.store.add(page)
        return page

    @staticmethod
    def _reader(url: str, page: Page) -> Page:
        """Ask Jina Reader for a page that is built by JavaScript, when your key says you want that. It gets the address, so never one of your own
        network or one with a key in it. A page that refused is left alone.

        Args:
            url (str): The address.
            page (Page): What there is so far.

        Returns:
            Page: The page with its text, or what there was.
        """
        from core import api_hub as hub
        if not hub.ready("jina"):
            return page
        u = urlparse(url)
        host = u.hostname or ""
        if u.scheme != "https" or "." not in host or host.endswith((".local", ".lan", ".home", ".internal")) or re.fullmatch(r"[\d.]+", host) or u.username or re.search(r"(?i)(?:token|key|auth|session|sig|password|code)=", u.query):
            return page
        try:
            text = hub.get("jina", "https://r.jina.ai/" + url, kind="text", ttl=1800, timeout=25) or ""
        except ValueError as exc:
            logger.debug("%s", exc)
            return page
        body = text.split("Markdown Content:", 1)[-1].strip()
        if len(body) <= len(page.text):
            return page
        title = re.search(r"^Title: (.+)", text, re.M)
        page.text, page.kind = body[:200_000], "reader"
        if title and not page.title:
            page.title = title[1].strip()
        return page

    def _http(self, url: str) -> Optional[Page]:
        """Fetch a page over the web.

        Args:
            url (str): URL to fetch or open.

        Returns:
            Optional[Page]: A page over the web. None if ``Exception`` is caught or ``r.status_code
                >= 400``.
        """
        try:
            r = self.session.get(url, timeout=self.timeout, stream=True, allow_redirects=True)
        except Exception as exc:
            logger.debug("fetch %s failed: %s", url, exc)
            return None
        try:
            if r.status_code >= 400:
                return None
            ctype = (r.headers.get("Content-Type") or "").lower()
            data = b""
            for chunk in r.iter_content(65536):
                data += chunk
                if len(data) > MAX_BYTES:
                    break
        finally:
            try:
                r.close()
            except Exception:
                logger.debug("closing response failed", exc_info=True)
        final = getattr(r, "url", url) or url
        if "pdf" in ctype or data[:5] == b"%PDF-":
            return parse_pdf(data, final)
        enc = getattr(r, "encoding", None) or "utf-8"
        text = data.decode(enc if enc.lower() != "iso-8859-1" else "utf-8", errors="replace")
        if "json" in ctype:
            return Page(url=final, text=text[:200_000], kind="json")
        if "html" in ctype or "<html" in text[:2000].lower() or "<!doctype" in text[:200].lower():
            return parse_html(text, final)
        return Page(url=final, text=text[:200_000], kind="text")


def digest(text: str) -> str:
    """Name a text by its content.

    Args:
        text (str): The text to work on.

    Returns:
        str: A text by its content.
    """
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:12]
