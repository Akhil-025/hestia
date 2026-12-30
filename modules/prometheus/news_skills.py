"""
modules/prometheus/news_skills.py

The same subject in every newspaper and news service that is ready, side by side.
"""
from __future__ import annotations

import re
from typing import Any

from core import api_hub as hub
from core.skills import Skills, listed

SKILLS = Skills("prometheus")


@SKILLS.add("prometheus_news_sources", r"(?:headlines|news) from (?:every|all|several|different) (?:source|sources|side|sides|papers)(?: (?:about|on) (?P<q>.+))?", r"what do (?:the )?(?:different )?(?:papers|newspapers|sources) (?:say|write) about (?P<q2>.+)")
def news_sources(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """The same subject in several newspapers and news services, side by side.

    Say, for example: "headlines from every source about batteries".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``q`` is the subject.

    Returns:
        tuple[str, dict]: Headlines per service.

    Raises:
        ValueError: When none answers.
    """
    q = m.get("q") or m.get("q2") or "India"
    got = news(q, 4)
    if not got:
        from core.online import offline
        raise ValueError("I can't reach the news services right now" if offline() else f"No news service has anything about {q}")
    lines = []
    for source in dict.fromkeys(r["via"] for r in got):
        lines.append(f"{source}:")
        lines += [f"- {r['title']}" + (f" ({r['from']}, {r['date']})" if r["from"] else f" ({r['date']})") + f" {r['url']}" for r in got if r["via"] == source]
    lacking = [hub.service(n).name for n in ("newsdata", "guardian", "currents", "gnews") if not hub.ready(n)]
    if lacking:
        lines.append(f"With free keys for {listed(lacking)} there would be more.")
    return "\n".join(lines), {"headlines": got}


def news(q: str, each: int = 5) -> list[dict]:
    """Headlines about a subject from every news service that is ready.

    Args:
        q (str): The subject.
        each (int): How many from each. Defaults to ``5``.

    Returns:
        list[dict]: ``title``, ``url``, ``date``, ``from`` and ``via``.
    """
    from core.browser_agent import news_results
    ways = {
        "googlenews": lambda: [(r["title"], r["url"], r["date"], "") for r in news_results(f"news about {q}", each)],
        "newsdata": lambda: [(r["title"], r["link"], r["pubDate"], r.get("source_name")) for r in hub.get("newsdata", "https://newsdata.io/api/1/latest", {"q": q, "language": "en", "size": min(each, 10)}, ttl=1800)["results"]],
        "guardian": lambda: [(r["webTitle"], r["webUrl"], r["webPublicationDate"], r.get("sectionName")) for r in hub.get("guardian", "https://content.guardianapis.com/search", {"q": q, "order-by": "newest", "page-size": each}, ttl=1800)["response"]["results"]],
        "currents": lambda: [(r["title"], r["url"], r["published"], r.get("author")) for r in hub.get("currents", "https://api.currentsapi.services/v1/search", {"keywords": q, "language": "en"}, ttl=1800, timeout=20)["news"]],
        "gnews": lambda: [(r["title"], r["url"], r["publishedAt"], r["source"]["name"]) for r in hub.get("gnews", "https://gnews.io/api/v4/search", {"q": q, "lang": "en", "max": each}, ttl=1800)["articles"]]}
    out, seen = [], set()
    for sid, ask in ways.items():
        if not hub.ready(sid):
            continue
        try:
            rows = ask()
        except (ValueError, KeyError, TypeError):
            continue
        for title, url, day, by in rows[:each]:
            mark = re.sub(r"\W+", "", str(title).lower())[:60]
            if title and str(url).startswith("https://") and mark not in seen:
                seen.add(mark)
                out.append({"title": " ".join(str(title).split()), "url": url, "date": str(day)[:16].replace("T", " "), "from": by or "", "via": hub.service(sid).name})
    return out
