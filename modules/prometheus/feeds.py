"""
modules/prometheus/feeds.py

Follow anything that has a feed: sites, blogs, YouTube channels, subreddits, GitHub projects, or a subject in the news.
Hestia looks every hour, keeps what is new, and says so in the inbox instead of interrupting you.
"""
from __future__ import annotations

import html
import json
import logging
import re
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any, Optional
from urllib.parse import quote_plus, urljoin, urlsplit

from core.book import book
from core.skills import Skills, listed, plural
from modules.prometheus import web

logger = logging.getLogger(__name__)
SKILLS = Skills("prometheus")
_MOST_FEEDS, _KEEP, _EVERY = 100, 60, 3300


def _when(text: str) -> float:
    """A date in a feed as a time.

    Args:
        text (str): As RFC 822 or ISO 8601.

    Returns:
        float: Seconds since 1970, or 0.
    """
    try:
        return parsedate_to_datetime(text).timestamp()
    except (TypeError, ValueError, IndexError):
        pass
    try:
        return datetime.fromisoformat(text.strip().replace("Z", "+00:00")).timestamp()
    except (ValueError, OSError):
        return 0.0


def read(body: bytes, url: str = "") -> dict:
    """Read a feed: RSS, Atom, RDF or JSON Feed.

    Args:
        body (bytes): What came.
        url (str): Its address, for relative links. Defaults to ``''``.

    Returns:
        dict: ``title`` and ``items`` with ``title``, ``url``, ``when`` and ``about``.

    Raises:
        ValueError: When it is no feed.
    """
    from lxml import etree
    if body.lstrip()[:1] == b"{":
        try:
            d = json.loads(body)
        except ValueError as exc:
            raise ValueError("That isn't a feed") from exc
        if "jsonfeed" not in str(d.get("version", "")):
            raise ValueError("That isn't a feed")
        rows = [{"title": i.get("title") or str(i.get("content_text") or "")[:80], "url": i.get("url") or i.get("external_url") or "", "when": _when(i.get("date_published") or ""), "about": str(i.get("summary") or i.get("content_text") or "")[:400]} for i in d.get("items") or []]
        return {"title": d.get("title") or url, "items": [r for r in rows if r["title"] and r["url"]]}
    try:
        root = etree.fromstring(body, etree.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=False))
    except (etree.XMLSyntaxError, ValueError) as exc:
        raise ValueError("That isn't a feed") from exc
    if root is None or etree.QName(root).localname.lower() not in ("rss", "feed", "rdf"):
        raise ValueError("That isn't a feed")

    def kid(el: Any, *names: str) -> str:
        """The text of the first child with one of these names.

        Args:
            el (Any): The element.
            *names (str): Local names.

        Returns:
            str: The text, or "".
        """
        for n in names:
            for c in el:
                if isinstance(c.tag, str) and etree.QName(c).localname.lower() == n:
                    return "".join(c.itertext()).strip()
        return ""

    def link(el: Any) -> str:
        """Where an entry leads.

        Args:
            el (Any): The entry.

        Returns:
            str: The address, or "".
        """
        found = [c for c in el if isinstance(c.tag, str) and etree.QName(c).localname.lower() == "link"]
        for c in found:
            if c.get("href") and c.get("rel", "alternate") == "alternate":
                return urljoin(url, c.get("href"))
        got = next((c.text.strip() for c in found if c.text and c.text.strip()), "") or kid(el, "guid")
        return urljoin(url, got) if got.startswith(("http", "/")) else ""
    items = [e for e in root.iter() if isinstance(e.tag, str) and etree.QName(e).localname.lower() in ("item", "entry")]
    top = next((c for c in root if isinstance(c.tag, str) and etree.QName(c).localname.lower() == "channel"), root)
    plain = lambda t: " ".join(html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(t))).split())
    out = [{"title": plain(kid(i, "title"))[:300], "url": link(i), "when": _when(kid(i, "pubdate", "published", "updated", "date")), "about": plain(kid(i, "description", "summary", "content", "encoded"))[:400]} for i in items]
    return {"title": plain(kid(top, "title")) or web.host(url), "items": [r for r in out if r["title"] and r["url"].startswith(("http://", "https://"))]}


def find(what: str) -> tuple[str, dict]:
    """The feed of a site, channel, subreddit or project, or of the news about a subject.

    Args:
        what (str): An address or "news about solid-state batteries".

    Returns:
        tuple[str, dict]: Its address and content.

    Raises:
        ValueError: When there is none.
    """
    topic = re.fullmatch(r"(?:the )?(?:news|headlines) (?:about|on|of) (.+)", what.strip(), re.I)
    sub = re.fullmatch(r"(?:the )?(?:subreddit |reddit )?r/(\w+)", what.strip(), re.I)
    if topic:
        at = f"https://news.google.com/rss/search?q={quote_plus(topic[1])}&hl=en-IN&gl=IN&ceid=IN:en"
        return at, {**read(web.load(at).body, at), "title": f"News about {topic[1]}"}
    if sub:
        at = f"https://www.reddit.com/r/{sub[1]}/top/.rss?t=week"
        return at, read(web.load(at).body, at)
    url = web.address(what, "site or feed")
    gh = re.match(r"https?://(?:www\.)?github\.com/([\w.-]+/[\w.-]+)/?$", url)
    if gh:
        at = f"https://github.com/{gh[1]}/releases.atom"
        return at, {**read(web.load(at).body, at), "title": f"Releases of {gh[1]}"}
    got = web.load(url)
    try:
        return got.url, read(got.body, got.url)
    except ValueError:
        doc = web.tree(got)
    named = doc.xpath("//link[contains(@type,'rss') or contains(@type,'atom') or contains(@type,'feed+json')]/@href")
    channel = re.search(r'"(?:channelId|externalId)":"(UC[\w-]{22})"', got.text) if "youtube.com" in got.url else None
    base = "{0.scheme}://{0.netloc}".format(urlsplit(got.url))
    tries = ([f"https://www.youtube.com/feeds/videos.xml?channel_id={channel[1]}"] if channel else []) + [n for n in named if "comments" not in n] + [base + p for p in ("/feed", "/rss.xml", "/feed.xml", "/atom.xml", "/index.xml", "/rss")]
    for at in list(dict.fromkeys(tries))[:8]:
        try:
            r = web.load(at, timeout=8)
            d = read(r.body, r.url)
            if d["items"]:
                return r.url, d
        except ValueError:
            continue
    raise ValueError(f"{web.host(url)} has no feed. I can watch the page itself instead: say \"watch {url}\"")


def _mark(item: dict) -> str:
    """What tells an entry apart.

    Args:
        item (dict): The entry.

    Returns:
        str: Its address without tracking values.
    """
    return re.sub(r"[?&](?:utm_\w+|oc|ref)=[^&]*", "", item["url"])


def look(f: dict) -> list[dict]:
    """Fetch a followed feed and keep what is new.

    Args:
        f (dict): The feed's record.

    Returns:
        list[dict]: The new entries.
    """
    b = book("prometheus")
    try:
        d = read(web.load(f["url"]).body, f["url"])
    except ValueError as exc:
        b.change(f["id"], looked=time.time(), failed=int(f.get("failed", 0)) + 1, why=str(exc)[:200])
        return []
    seen = set(f.get("seen") or [])
    fresh = [i for i in d["items"][:_KEEP] if _mark(i) not in seen]
    b.change(f["id"], looked=time.time(), failed=0, why="", seen=([_mark(i) for i in fresh] + list(f.get("seen") or []))[:_KEEP * 3], unread=(fresh + list(f.get("unread") or []))[:_KEEP])
    return fresh


def check_all(force: bool = False) -> int:
    """Look at every feed whose turn it is. Runs in the background.

    Args:
        force (bool): Whether to look now, whatever the time. Defaults to ``False``.

    Returns:
        int: How many entries are new.
    """
    n = 0
    for f in book("prometheus").all("feed"):
        wait = _EVERY * min(24, 2 ** int(f.get("failed", 0)))                # a dead feed is asked less and less
        if force or time.time() - float(f.get("looked", 0)) > wait:
            n += len(look(f))
    return n


@SKILLS.add("prometheus_feed_follow", r"follow (?P<w>(?:the )?(?:news|headlines) (?:about|on) .+|(?:the )?(?:subreddit |reddit )?r/\w+|.*(?:https?://|\w\.(?:com|org|net|in|io|dev|ai|co|edu|gov|me|blog|news)\b).*)", r"(?:subscribe to|add) (?:the )?feed (?:of |from )?(?P<w2>.+)")
def follow(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Follow a site, channel, subreddit, project or subject.

    Say, for example: "follow news about solid-state batteries".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``w`` is what.

    Returns:
        tuple[str, dict]: What is followed now.

    Raises:
        ValueError: When it has no feed or is followed already.
    """
    what = m.get("w") or m.get("w2") or ""
    if not what:
        raise ValueError("What should I follow? A site, r/name, a GitHub project, a YouTube channel, or \"news about solid-state batteries\"")
    b = book("prometheus")
    if len(b.all("feed")) >= _MOST_FEEDS:
        raise ValueError(f"You follow {_MOST_FEEDS} feeds already. Stop one first")
    url, d = find(re.sub(r"^(?:the )?(?:feed (?:of|from) |site |blog |channel |website )+", "", what, flags=re.I))
    name = d["title"][:80] or web.host(url)
    if b.all("feed", name) or any(f["url"] == url for f in b.all("feed")):
        raise ValueError(f"You follow {name} already")
    b.add("feed", name, url=url, looked=time.time(), failed=0, seen=[_mark(i) for i in d["items"][:_KEEP]], unread=[])
    top = "\n".join(f"- {i['title']}" for i in d["items"][:3])
    return f"I follow {name} from now on and look every hour." + (f" The newest there:\n{top}\n" if top else " ") + "Ask \"what's new in my feeds\" any time.", {"feed": name, "url": url}


@SKILLS.add("prometheus_feed_news", r"(?:what(?:'s| is) new|anything new|show me what's new|any news) (?:in|on|from) (?:my |the )?(?:feeds?|subscriptions|sites I follow)(?: (?:about|on) (?P<q>.+))?", r"(?:read|check|show) (?:me )?my feeds")
def feed_news(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What came in since you last asked.

    Say, for example: "what's new in my feeds".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``q`` is a word to filter by.

    Returns:
        tuple[str, dict]: The new entries by feed.

    Raises:
        ValueError: When nothing is followed.
    """
    b = book("prometheus")
    if not b.all("feed"):
        raise ValueError("You follow nothing yet. Say, for example, \"follow news about fuel cells\"")
    check_all(force=len(b.all("feed")) <= 12)
    q = (m.get("q") or "").lower()
    lines, shown, dead = [], [], []
    for f in b.all("feed"):
        new = [i for i in f.get("unread") or [] if not q or q in (i["title"] + " " + i["about"]).lower()]
        if int(f.get("failed", 0)) >= 3:
            dead.append(f["name"])
        if new:
            new.sort(key=lambda i: -i["when"])
            lines.append(f"{f['name']} ({len(new)}):")
            lines += [f"- {i['title']} {i['url']}" for i in new[:6]] + ([f"- and {len(new) - 6} more"] if len(new) > 6 else [])
            shown += new
            left = [i for i in f["unread"] if i not in new]
            b.change(f["id"], unread=left)
    if dead:
        lines.append(f"{listed(dead)} {'has' if len(dead) == 1 else 'have'} not answered for a while.")
    return ("\n".join(lines) if shown else "Nothing new" + (f" about {q}" if q else "") + " since you last asked." + (" " + lines[-1] if lines else "")), {"new": len(shown), "items": shown[:50]}


@SKILLS.add("prometheus_feed_list", r"(?:show|list|what|which)(?: me)?(?: are)?(?: my| the)? (?:feeds|subscriptions|sites)(?: do I follow| I follow)?(?: am I following)?", r"what (?:do I|am I) follow(?:ing)?(?: online| on the web)?")
def feed_list(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What you follow.

    Say, for example: "which feeds do I follow".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): Nothing.

    Returns:
        tuple[str, dict]: What you follow.
    """
    rows = book("prometheus").all("feed")
    if not rows:
        return "You follow nothing yet. Say \"follow\" and a site, r/name, a GitHub project, a YouTube channel, or \"news about\" something.", {"feeds": []}
    return f"You follow {plural(len(rows), 'feed')}:\n" + "\n".join(f"- {f['name']} ({web.host(f['url'])})" + (f", {len(f['unread'])} new" if f.get("unread") else "") + (f", not answering: {f['why']}" if f.get("failed") else "") for f in rows), {"feeds": [{"name": f["name"], "url": f["url"]} for f in rows]}


def _mine(name: Optional[str]) -> Optional[dict]:
    """The followed feed with a name.

    Args:
        name (Optional[str]): What you called it.

    Returns:
        Optional[dict]: The record, or None.
    """
    w = re.sub(r"^(?:the )?(?:feed |news about |headlines about )?", "", (name or "").lower()).strip()
    return next((f for f in book("prometheus").all("feed") if w and (w in f["name"].lower() or w in f["url"].lower())), None)


@SKILLS.add("prometheus_feed_stop", r"(?:unfollow|stop following|unsubscribe from) (?P<w>.+)", check=lambda m: _mine(m.get("w")) is not None)
def feed_stop(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Stop following something.

    Say, for example: "unfollow the verge".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``w`` is what.

    Returns:
        tuple[str, dict]: What was dropped.

    Raises:
        ValueError: When you don't follow it.
    """
    f = _mine(m.get("w"))
    if not f:
        raise ValueError("You don't follow that. Ask \"which feeds do I follow\" for the list")
    book("prometheus").drop(f["id"])
    return f"I stopped following {f['name']}.", {"feed": f["name"]}


def inbox() -> list[dict]:
    """One line for the inbox when something came in.

    Returns:
        list[dict]: One item or none.
    """
    rows = [(f["name"], len(f.get("unread") or [])) for f in book("prometheus").all("feed")]
    rows = sorted((r for r in rows if r[1]), key=lambda r: -r[1])
    n = sum(r[1] for r in rows)
    return [{"key": f"feeds:{time.strftime('%Y-%m-%d')}", "kind": "feeds", "priority": 0, "title": f"{n} new in your feeds, most from {rows[0][0]}. Ask \"what's new in my feeds\"."}] if n else []
