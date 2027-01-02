"""
modules/prometheus/headline_skills.py

Today's headlines, straight from a news feed. No page is opened and no language model writes anything, so it takes about a second.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote_plus

from core.skills import Skills

SKILLS = Skills("prometheus")
_DAY = r"(?: (?:today|now|right now|this morning|tonight))?"
_FEED = "https://news.google.com/rss{path}hl=en-IN&gl=IN&ceid=IN:en"


@SKILLS.add("prometheus_headlines", rf"(?:(?:what(?:'s| is| are)|tell me|give me|show me|read me|read|get(?: me)?|any) )?(?:about )?(?:the |today's )?(?:latest |top |breaking |main )?(?:news|headlines){_DAY}(?: (?P<how>in|from|about|on) (?P<q>[\w][\w .,&'-]{{1,60}}?))?{_DAY}", rf"what(?:'s| is) happening (?P<how2>in) (?P<q2>[\w][\w .-]{{1,40}}?){_DAY}",
            check=lambda m: not re.search(r"\b(?:feeds?|events?|weekend|(?:mon|tues|wednes|thurs|fri|satur|sun)day|week|month|every|all|different|sources?|calendar|tech(?:nology)?|hacker|my)\b", f"{m.get('q') or ''} {m.get('q2') or ''}", re.I))
def headlines(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The headlines now, of a place, or about a subject.

    Say, for example: "what is the news in Mumbai".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``q`` is the place or subject.

    Returns:
        tuple[str, dict]: Seven headlines with their papers.

    Raises:
        ValueError: When the news can't be reached or has nothing.
    """
    from modules.prometheus import feeds, web
    q = re.sub(r"^today$", "", (m.get("q") or m.get("q2") or "").strip(), flags=re.I)
    url = _FEED.format(path=f"/search?q={quote_plus(q + ' when:2d')}&" if q else "?")
    try:
        items = feeds.read(web.load(url).body, url)["items"]
    except ValueError as exc:
        raise ValueError("I can't reach the news right now. Check the internet connection") from exc
    if not items:
        raise ValueError(f"I find no news about {q} from the last two days")
    rows = [{"title": i["title"], "url": i.get("url") or ""} for i in items[:7]]
    head = f"News {'about' if (m.get('how') or '').lower() in ('about', 'on') else 'from'} {q}:" if q else "The headlines now:"
    return head + "\n" + "\n".join(f"{n}. {r['title']}" for n, r in enumerate(rows, 1)), {"headlines": rows}
