"""
modules/prometheus/past_skills.py

The web as it was: old copies of a page in the Internet Archive's Wayback Machine, what changed since, and keeping a page there.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any

from core import api_hub as hub
from core.skills import Skills, confirm, plural
from modules.prometheus import web
from modules.prometheus.nav.extract import parse_html

SKILLS = Skills("prometheus")
_MONTHS = "january february march april may june july august september october november december".split()
_WHEN = r"(?:in |from |on |around |since |before )?(?P<when>(?:the )?(?:(?:\d{1,2} )?[a-z]+ )?(?:19|20)\d\d|\d+ (?:year|month|week|day)s? ago|last (?:year|month|week))"


def moment(text: str) -> str:
    """A time in words as the archive writes it.

    Args:
        text (str): "2015", "March 2020", "3 years ago" or "last year".

    Returns:
        str: ``YYYYMMDD``.
    """
    t, today = text.lower(), date.today()
    m = re.search(r"(\d+) (year|month|week|day)s? ago", t) or (re.search(r"last (year|month|week)", t))
    if m:
        n, unit = (1, m[1]) if m.lastindex == 1 else (int(m[1]), m[2])
        return date.fromordinal(max(728000, today.toordinal() - round(n * {"year": 365.25, "month": 30.44, "week": 7, "day": 1}[unit]))).strftime("%Y%m%d")
    y = re.search(r"(?:19|20)\d\d", t)
    if not y:
        return today.strftime("%Y%m%d")
    mon = next((i + 1 for i, w in enumerate(_MONTHS) if re.search(rf"\b{w[:3]}(?:{w[3:]})?\b", t)), 0)
    d = re.search(r"\b(\d{1,2}) [a-z]", t)
    return f"{y[0]}{mon or 6:02d}{min(28, int(d[1])) if d and mon else 15:02d}"


def copy(url: str, near: str) -> dict:
    """The kept copy closest to a day.

    Args:
        url (str): The address.
        near (str): ``YYYYMMDD``.

    Returns:
        dict: ``when`` (a date), ``url`` (to look at) and ``page`` (its text).

    Raises:
        ValueError: When none is kept.
    """
    # The index answers with the copies nearest to a moment; the older "available" call often times out.
    rows = hub.get("wayback", "https://web.archive.org/cdx/search/cdx", {"url": url, "output": "json", "fl": "timestamp,original", "filter": "statuscode:200", "closest": near + "120000", "sort": "closest", "limit": 1}, ttl=86400, timeout=40)
    if not rows or len(rows) < 2:
        raise ValueError(f"The Wayback Machine has no copy of {url}")
    stamp, original = rows[1][:2]
    raw = hub.get("wayback", f"https://web.archive.org/web/{stamp}id_/{original}", ttl=86400, kind="text", timeout=40) or ""
    return {"when": datetime.strptime(stamp[:8], "%Y%m%d").date(), "url": f"https://web.archive.org/web/{stamp}/{original}", "page": parse_html(raw, original)}


@SKILLS.add("prometheus_page_past", rf"what did (?P<u>\S+\.\S+)(?: (?:website|site|page))? look like {_WHEN}", rf"(?:show|open|find|get)(?: me)? (?:the |an )?(?:old|earlier|archived)(?: version| copy)? of (?P<u2>\S+\.\S+)(?: {_WHEN.replace('?P<when>', '?P<when2>')})?")
def page_past(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A page as it was at some time.

    Say, for example: "what did wikipedia.org look like in 2010".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address, ``when`` the time.

    Returns:
        tuple[str, dict]: What it said, and the link to look at it.
    """
    url = web.address(m.get("u") or m.get("u2") or text)
    c = copy(url, moment(m.get("when") or m.get("when2") or "2 years ago"))
    p = c["page"]
    body = " ".join(p.text.split())
    return f"{web.host(url)} on {c['when']:%d %B %Y}" + (f", titled \"{p.title}\"" if p.title else "") + f":\n{body[:700]}{' …' if len(body) > 700 else ''}\nLook at it: {c['url']}", {"when": c["when"].isoformat(), "url": c["url"], "title": p.title}


def compare(old: str, new: str) -> tuple[list[str], list[str]]:
    """Which sentences came and which went.

    Say, for example: "compare my open tabs".

    Args:
        old (str): The earlier text.
        new (str): The later text.

    Returns:
        tuple[list[str], list[str]]: Added and removed ones, in their order.
    """
    def cut(t: str) -> list[str]:
        """Split into sentences and lines.

        Args:
            t (str): The text.

        Returns:
            list[str]: Those worth comparing.
        """
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.strip()) > 25]
    key = lambda s: re.sub(r"\W+", "", s.lower())
    a, b = cut(old), cut(new)
    ka, kb = {key(s) for s in a}, {key(s) for s in b}
    return list(dict.fromkeys(s for s in b if key(s) not in ka)), list(dict.fromkeys(s for s in a if key(s) not in kb))


@SKILLS.add("prometheus_page_changes", rf"(?:what|how) (?:has |have )?changed (?:on|at|in) (?P<u>\S+\.\S+) {_WHEN}", rf"how (?:has|did) (?P<u2>\S+\.\S+) changed? {_WHEN.replace('?P<when>', '?P<when2>')}")
def page_changes(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a page says now that it didn't, and what it no longer says.

    Say, for example: "what changed on example.com since last year".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address, ``when`` the time.

    Returns:
        tuple[str, dict]: The differences.
    """
    url = web.address(m.get("u") or m.get("u2") or text)
    c = copy(url, moment(m.get("when") or m.get("when2") or "last year"))
    now = web.load(url)
    came, went = compare(c["page"].text, parse_html(now.text, now.url).text)
    if not came and not went:
        return f"The text of {web.host(url)} is the same as on {c['when']:%d %B %Y}.", {"added": [], "removed": []}
    short = lambda s: s if len(s) < 220 else s[:220].rsplit(" ", 1)[0] + " …"
    out = [f"{web.host(url)} since {c['when']:%d %B %Y}: {plural(len(came), 'new sentence')}, {len(went)} gone."]
    out += (["New:"] + [f"- {short(s)}" for s in came[:6]] if came else []) + (["Gone:"] + [f"- {short(s)}" for s in went[:6]] if went else [])
    return "\n".join(out) + f"\nThe old one: {c['url']}", {"added": came[:50], "removed": went[:50], "url": c["url"]}


@SKILLS.add("prometheus_page_archive", r"(?:archive|preserve) (?:this |the )?(?:page |site |link |article )?(?P<u>\S+\.\S+)(?: (?:forever|in the (?:internet archive|wayback machine)))?", r"(?:save|keep|put) (?P<u2>\S+\.\S+) (?:in|to|on) the (?:internet archive|wayback machine)")
def page_archive(engine: Any, text: str, m: dict) -> Any:
    """Ask the Internet Archive to keep a page, after a yes: the copy is public.

    Say, for example: "archive https://example.com/article".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``u`` is the address.

    Returns:
        Any: The question, or where the copy is.
    """
    url = web.address(m.get("u") or m.get("u2") or text)
    if not m.get("sure"):
        return confirm("prometheus_page_archive", {"u": url}, f"I'll ask the Internet Archive to keep {url}. The copy is public and can't be taken back by me.", "archive a page")
    hub.get("wayback", f"https://web.archive.org/save/{url}", ttl=0, kind="text", timeout=90)
    return f"The Internet Archive took a copy. It appears at https://web.archive.org/web/{date.today().year}*/{url} within a few minutes.", {"url": url}
