"""
modules/athena/api_skills.py

More open knowledge: a legal free copy of a paper, measured data that goes with papers, and Wikipedia's short answer.
"""
from __future__ import annotations

import html
import re
import urllib.parse
from typing import Any, Optional

from core import api_hub as hub
from core.skills import Skills, listed

SKILLS = Skills("athena")
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>{}|\\^`]+", re.I)


def _text(t: Any) -> str:
    """Text without tags.

    Args:
        t (Any): Perhaps HTML.

    Returns:
        str: Plain text.
    """
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(t or ""))).split())


@SKILLS.add("athena_free_copy", r"(?:find|get|is there)(?: me)? (?:a |an )?(?:free|open|legal|open[- ]access) (?:copy|version|pdf|full text) (?:of|for) (?P<w>.+)", r"where can i read (?P<w2>.+?) for free")
def free_copy(athena: Any, text: str, m: dict) -> tuple[str, dict]:
    """A free and legal copy of a paper, by DOI or title.

    Say, for example: "find a free copy of 10.3390/membranes16110382".

    Args:
        athena (Any): Athena, whose settings and web access are used.
        text (str): The request.
        m (dict): ``w`` is the paper.

    Returns:
        tuple[str, dict]: Where it is.

    Raises:
        ValueError: When no paper is named or nothing is free.
    """
    want = (m.get("w") or m.get("w2") or "").strip().strip("\"'“”")
    want = re.sub(r"^(?:the )?paper ", "", want, flags=re.I)
    if not want:
        raise ValueError("Which paper? Give its DOI or its title")
    doi = (_DOI.search(want) or [""])[0].rstrip(".,;)")

    def unpaywall() -> Optional[dict]:
        """Unpaywall knows by DOI.

        Returns:
            Optional[dict]: Title and address.
        """
        d = hub.get("unpaywall", "https://api.unpaywall.org/v2/" + urllib.parse.quote(doi, safe="/"), ttl=86400) if doi else None
        best = (d or {}).get("best_oa_location") or {}
        return {"title": _text(d["title"]), "url": best.get("url_for_pdf") or best.get("url"), "kind": {"publishedVersion": "the published version", "acceptedVersion": "the author's accepted version", "submittedVersion": "a version from before the review"}.get(best.get("version"), "")} if d and best else None

    def europe() -> Optional[dict]:
        """Europe PMC.

        Returns:
            Optional[dict]: Title and address.
        """
        q = f'DOI:"{doi}"' if doi else f'TITLE:"{re.sub(chr(34), "", want)}"'
        rows = ((hub.get("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest/search", {"query": q, "format": "json", "pageSize": 3, "resultType": "lite"}, ttl=86400) or {}).get("resultList") or {}).get("result") or []
        r = next((x for x in rows if x.get("pmcid") and x.get("isOpenAccess") == "Y"), None)
        return {"title": _text(r["title"]), "url": f"https://europepmc.org/articles/{r['pmcid']}?pdf=render", "kind": "open access"} if r else None

    def core() -> Optional[dict]:
        """Ask CORE for a free copy.

        Returns:
            Optional[dict]: Title and address.
        """
        rows = (hub.get("core", "https://api.core.ac.uk/v3/search/works", {"q": f'doi:"{doi}"' if doi else f'title:"{want}"', "limit": 3}, ttl=86400, timeout=25) or {}).get("results") or []
        r = next((x for x in rows if x.get("downloadUrl")), None)
        return {"title": _text(r["title"]), "url": r["downloadUrl"], "kind": "from a university's archive"} if r else None
    try:
        source, d = hub.first(("unpaywall", unpaywall), ("europepmc", europe), ("core", core))
    except ValueError as exc:
        raise ValueError(f"I found no free copy ({exc}). Writing to the author usually works") from exc
    return f"{d['title']}: {d['url']}" + (f" ({d['kind']}, by {source})" if d["kind"] else f" (by {source})") + ". Say \"ingest\" with the saved file to ask me about it.", {**d, "doi": doi, "source": source}


@SKILLS.add("athena_datasets", r"(?:find|search(?: for)?|look for|get)(?: me)? (?:some |open |free |experimental |measured )*(?:data ?sets?|data) (?:about|on|for|of) (?P<q>.+)")
def datasets(athena: Any, text: str, m: dict) -> tuple[str, dict]:
    """Open data sets, from Zenodo.

    Say, for example: "find datasets about PEM fuel cells".

    Args:
        athena (Any): Athena, whose settings and web access are used.
        text (str): The request.
        m (dict): ``q`` is the subject.

    Returns:
        tuple[str, dict]: The data sets.

    Raises:
        ValueError: When there are none.
    """
    if not m.get("q"):
        raise ValueError("Data about what? For example \"find datasets about PEM fuel cells\"")
    d = hub.get("zenodo", "https://zenodo.org/api/records", {"q": m["q"], "type": "dataset", "size": 6, "sort": "bestmatch"}, ttl=3600, timeout=25) or {}
    rows = [{"title": _text(h["metadata"]["title"]), "by": [c["name"] for c in h["metadata"].get("creators") or []][:2], "year": str(h["metadata"].get("publication_date"))[:4], "url": (h.get("links") or {}).get("self_html") or h.get("doi_url"), "mb": round(sum(f.get("size", 0) for f in h.get("files") or []) / 1e6, 1), "kinds": sorted({f["key"].rsplit(".", 1)[-1].lower() for f in h.get("files") or [] if "." in f["key"]})[:4], "license": (h["metadata"].get("license") or {}).get("id", "")} for h in (d.get("hits") or {}).get("hits") or []]
    if not rows:
        raise ValueError(f"Zenodo has no data about {m['q']}")
    return f"Open data about {m['q']}:\n" + "\n".join(f"- {r['title']} ({', '.join(r['by'])}, {r['year']}; {r['mb']:g} MB" + (f" {', '.join(r['kinds'])}" if r["kinds"] else "") + (f"; {r['license']}" if r["license"] else "") + f") {r['url']}" for r in rows), {"datasets": rows}


@SKILLS.add("athena_wikipedia", r"(?:wikipedia|wiki)(?: (?:article|page))?(?: (?:on|about|for|of))? (?P<q>.+)", r"what does wikipedia say (?:about|on) (?P<q2>.+)", r"(?:look up|search|check) (?P<q3>.+?) (?:on|in) wikipedia", r"search wikipedia for (?P<q4>.+)")
def wikipedia(athena: Any, text: str, m: dict) -> tuple[str, dict]:
    """The first lines of a Wikipedia article.

    Say, for example: "wikipedia Stirling engine".

    Args:
        athena (Any): Athena, whose settings and web access are used.
        text (str): The request.
        m (dict): ``q`` is the subject.

    Returns:
        tuple[str, dict]: The summary and its address.

    Raises:
        ValueError: When there is no article.
    """
    q = (m.get("q") or m.get("q2") or m.get("q3") or m.get("q4") or "").strip()
    if not q:
        raise ValueError("Which article? For example \"wikipedia Stirling engine\"")
    base = "https://en.wikipedia.org"
    found = ((hub.get("wikipedia", base + "/w/api.php", {"action": "query", "list": "search", "srsearch": q, "srlimit": 4, "format": "json"}, ttl=86400) or {}).get("query") or {}).get("search") or []
    if not found:
        raise ValueError(f"Wikipedia has no article about {q}")
    d = hub.get("wikipedia", f"{base}/api/rest_v1/page/summary/{urllib.parse.quote(found[0]['title'].replace(' ', '_'), safe='')}", ttl=86400) or {}
    others = [f["title"] for f in found[1:]]
    if d.get("type") == "disambiguation" or not d.get("extract"):
        return f"\"{q}\" can mean several things: {listed([f['title'] for f in found])}. Which one?", {"options": [f["title"] for f in found]}
    return f"{d['title']}: {d['extract']}\n{d['content_urls']['desktop']['page']}" + (f"\nAlso: {listed(others)}." if others else ""), {"title": d["title"], "url": d["content_urls"]["desktop"]["page"]}
