"""
modules/prometheus/market_skills.py

Markets, seen from the outside: companies that show a reason to buy this week, what changed at your competitors, and a hard question
weighed from both sides. Only public pages are read; nobody is contacted, and no account is made anywhere.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any, Optional
from urllib.parse import urlsplit

from core.book import book
from core.citations import verify
from core.skills import Skills, listed, plural
from core.text_rank import sentences, strip_injections, terms
from core.think import think
from core.untrusted import fence
from modules.prometheus import web

SKILLS = Skills("prometheus")


def page(engine: Any, url: str) -> Any:
    """A public page as the navigator reads it, without sentences that give orders to an assistant.

    Args:
        engine (Any): Prometheus.
        url (str): The address.

    Returns:
        Any: The page, or None when it can't be read or isn't public.
    """
    import copy
    try:
        web.public(url)
        got = engine._get_nav().fetcher.get(url)
    except ValueError:
        return None
    if got is None or not got.text:
        return None
    out = copy.copy(got)
    out.text = strip_injections(got.text)[0]
    return out


def look_up(engine: Any, queries: list[tuple], n: int = 8) -> list[Any]:
    """Several searches at once.

    Args:
        engine (Any): Prometheus.
        queries (list[tuple]): Words, focus (``web`` or ``news``) and time limit of each.
        n (int): Results of each. Defaults to ``8``.

    Returns:
        list[Any]: The results in turn, each address once.

    Raises:
        ValueError: When nothing answers because there is no internet.
    """
    s = engine._get_nav().searcher
    with ThreadPoolExecutor(4) as pool:
        lists = list(pool.map(lambda q: s.search(q[0], n=n, focus=q[1], timelimit=q[2]), queries))
    seen, out = set(), []
    for i in range(max(map(len, lists), default=0)):
        for x in lists:
            if i < len(x) and x[i].url not in seen:
                seen.add(x[i].url)
                out.append(x[i])
    if not out:
        from core.online import offline
        if offline():
            raise ValueError("I can't reach the internet right now")
    return out


# ------------------------------------------------------------------ companies with a reason to buy
_SIGNALS: dict[str, tuple[str, str, str]] = {
    "opening": ("a new site", r"\b(?:opens?|opened|opening|inaugurat\w+|new (?:plant|factory|facility|office|warehouse|unit|branch|campus)|expand(?:s|ed|ing)?|expansion|sets? up)\b", "opens new plant OR facility OR office"),
    "money": ("new money", r"\b(?:raises?|raised|funding|series [a-e]\b|invests?|investment|secures?|secured|ipo)\b", "raises funding OR investment"),
    "person": ("a key hire", r"\b(?:appoints?|appointed|names?|named|hires?|hired|joins?|new (?:head|chief|director|vp|ceo|cto|coo))\b", "appoints new head OR director"),
    "trouble": ("a public complaint", r"\b(?:recall\w*|complain\w*|outage|breakdown|failure|delays?|fined|penalt\w+|shutdown)\b", "complaint OR failure OR recall"),
    "change": ("a change of tools or suppliers", r"\b(?:switch(?:es|ed)?|migrat\w+|tender|rfp|modernis\w+|moderniz\w+|automat\w+|digitali[sz]\w+|partner(?:s|ed|ship)?)\b", "tender OR modernisation OR new supplier"),
}
_WHO = {"opening": "whoever runs operations or projects at the new site", "money": "the head of the department that will spend it", "person": "the person who just started", "trouble": "the head of quality or operations", "change": "the project lead or the head of purchasing"}
_VERB = r"(?:opens?|opened|inaugurates?|expands?|raises?|raised|secures?|appoints?|names?|hires?|launches|launched|recalls?|switches|partners?|invests?|sets? up|to (?:open|set up|invest|expand)|plans?|wins?|begins?|starts?|unveils?|announces?|gets?|floats?|issues?|signs?|commissions?|bags?)"
_NAME = re.compile(rf"^(?P<n>(?:[A-Z0-9][\w&.'’-]*|of|and|&)(?: (?:[A-Z0-9(][\w&.'’)-]*|of|and|&)){{0,5}}?)\s+(?:{_VERB})\b")
_NOT_A_NAME = frozenset("top how why what best new india indian govt government the a an this 10 5 this these state states union minister pm chief report global market startup startups company companies".split())


def company(title: str) -> str:
    """The company a headline is about.

    Args:
        title (str): Such as "Acme Pumps opens new plant in Pune".

    Returns:
        str: Its name, or "" when the headline doesn't begin with one.
    """
    m = _NAME.match(re.sub(r"^(?:[A-Z][\w ]{2,20}: |\W+)", "", title.strip()))
    name = m["n"].strip() if m else ""
    return "" if not name or name.lower().split()[0] in _NOT_A_NAME and len(name.split()) < 3 or len(name) < 3 else name


def signal_in(text: str) -> str:
    """Which reason to buy a text shows.

    Args:
        text (str): A headline or passage.

    Returns:
        str: A key of the signals, or "".
    """
    hits = {k: len(re.findall(rx, text, re.I)) for k, (_, rx, _) in _SIGNALS.items()}
    top = max(hits, key=lambda k: hits[k])
    return top if hits[top] else ""


def first_mail(name: str, what: str, headline: str, kind: str) -> str:
    """A first message that opens with what happened there, under 80 words.

    Args:
        name (str): The company.
        what (str): What you sell.
        headline (str): What happened.
        kind (str): The signal.

    Returns:
        str: The text.
    """
    ask = {"opening": "New sites often settle this in the first weeks", "money": "This is often when teams stop making do", "person": "The first months are often when this gets looked at again", "trouble": "I may be able to help so that it doesn't come back", "change": "If you're comparing options, one more view may help"}[kind]
    return f"Hi, I read that {headline.rstrip('.')[:140]}. {ask}. We make {what}. Would a 15-minute call next week be useful, or is somebody else the right person at {name}?"


@SKILLS.add("prometheus_find_leads", r"(?:find|show|get|look for)(?: me)? (?:new |ten |10 |some |fresh )*(?:leads|prospects|companies (?:ready|with a reason) to buy)(?: (?:for|to buy) (?P<what>.+?) (?:sold to|among|from) (?P<who>.+))?", r"i sell (?P<what2>.+?) to (?P<who2>[^:;]+?)(?:[;:,.]? (?:and )?my best customers are (?P<best>.+))?")
def find_leads(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Companies that show a reason to buy now, each with the proof, whom to write to, a fit score and a first mail.

    Say, for example: "find leads for vibration sensors sold to pump makers". "I sell vibration sensors to pump makers; my best customers are
    Asha Pumps, Ravi Motors" makes me look for what happened at those before they bought.

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``what`` and ``who``; what you said last when empty.

    Returns:
        tuple[str, dict]: The companies, the best fit first.

    Raises:
        ValueError: When it isn't clear what you sell, or nothing has proof.
    """
    b, today = book("prometheus"), date.today()
    what, who = (m.get("what") or m.get("what2") or "").strip(), (m.get("who") or m.get("who2") or "").strip()
    if what:
        old = b.one("offer", "mine") or {}
        b.put("offer", "mine", what=what, who=who, best=[x.strip() for x in re.split(r",|;| and ", m["best"]) if x.strip()][:5] if m.get("best") else old.get("best", []))
    offer = b.one("offer", "mine")
    if not offer:
        raise ValueError("What do you sell, and to whom? Like \"I sell vibration sensors to pump makers\"")
    what, who, best = offer["what"], offer["who"], offer.get("best") or []
    if m.get("what2"):
        return f"Noted: {what}, for {who}" + (f"; best customers {listed(best)}" if best else "") + ". Say \"find leads\" and I look for companies like that with a reason to buy now.", {"offer": {"what": what, "who": who, "best": best}}
    seen: Counter = Counter()
    for h in look_up(engine, [(f"{c} news", "news", "y") for c in best], 6) if best else []:
        if any(c.lower() in h.title.lower() for c in best) and (k := signal_in(h.title)):
            seen[k] += 1
    hits = look_up(engine, [(f"{who} {q}", "news", "m") for _, _, q in _SIGNALS.values()], 10)
    todo: dict[str, tuple[Any, str]] = {}
    for h in hits:
        name, kind = company(h.title), signal_in(h.title)
        if name and kind and name.lower() not in todo and not any(c.lower() in name.lower() or name.lower() in c.lower() for c in best):
            todo[name.lower()] = (h, kind)
    want = set(terms(who)) | set(terms(what))

    def check(item: tuple) -> Optional[dict]:
        """Open the page behind a headline and see whether it says so.

        Args:
            item (tuple): The search result and its signal.

        Returns:
            Optional[dict]: The company; None without proof.
        """
        h, kind = item
        name, got = company(h.title), page(engine, h.url)
        if got is None or name.lower() not in got.text.lower():
            return None
        line = next((s for s in sentences(got.text) if name.split()[0].lower() in s.lower() and re.search(_SIGNALS[kind][1], s, re.I) and len(s) < 400), "")
        if not line:
            return None
        fit = len(want & set(terms(got.text[:6000]))) / max(1, len(want))
        score = round(100 * (0.6 * fit + 0.25 * (1 if got.published or h.date else 0.4) + 0.15 * (min(1.0, seen[kind] / max(1, max(seen.values()))) if seen else 0.5)))
        return {"name": name, "signal": _SIGNALS[kind][0], "kind": kind, "headline": h.title, "proof": line, "url": h.url, "date": str(got.published or h.date or "")[:10], "score": score, "fit": fit}
    with ThreadPoolExecutor(5) as pool:
        rows = [r for r in pool.map(check, list(todo.values())[:24]) if r]
    wrote, blind = [], False
    for r in list(rows):
        mails = engine.queries.ask("hermes", "mail_with", {"who": r["name"], "days": 90}, default=None)
        blind = blind or mails is None
        if any(x["mine"] for x in mails or []):
            wrote.append(r["name"])
            rows.remove(r)
    rows = sorted(rows, key=lambda r: -r["score"])[:10]
    if not rows:
        raise ValueError(f"I found no company among {who} with a reason to buy that I can prove with a page this month. Try a wider or plainer description of your customers")
    lines = []
    for i, r in enumerate(rows, 1):
        why = f"{r['fit']:.0%} of your words are on the page" + (f", and {r['signal']} came before your best customers bought" if seen[r["kind"]] else "")
        lines += [f"{i}. {r['name']}, {r['score']} of 100 ({why})", f"   {r['signal'].capitalize()}{', ' + r['date'] if r['date'] else ''}: {r['headline']} {r['url']}", f"   Write to: {_WHO[r['kind']]}", f"   \"{first_mail(r['name'], what, r['headline'], r['kind'])}\""]
    if best and not seen:
        lines.append(f"I found no news about {listed(best)}, so the score doesn't use what happened there before they bought.")
    if wrote:
        lines.append(f"Left out, because you wrote to them in the last three months: {listed(wrote)}.")
    if blind:
        lines.append("I couldn't look at your mail, so check whether you wrote to any of them already.")
    lines.append(f"{len(todo)} headlines looked at; those without proof on the page are left out. Open the link before you write.")
    return "\n".join(lines), {"leads": rows, "looked_at": len(todo), "contacted": wrote}


# ------------------------------------------------------------------ competitors
_PARTS = (("prices", r"pric|plans?\b|tariff|rates?\b"), ("jobs", r"career|jobs?\b|hiring|vacanc|join[- ]us|work with"), ("reviews", r"review|testimonial|customers? say"))
_PRICE = re.compile(r"(?:₹|\bRs\.?|\bINR|US\$|\$|€|£)\s*\d[\d,]*(?:\.\d+)?", re.I)


def snapshot(engine: Any, rival: dict) -> dict[str, dict]:
    """The pages of a competitor as they are now.

    Args:
        engine (Any): Prometheus.
        rival (dict): ``urls`` with the first being the home page.

    Returns:
        dict[str, dict]: ``home``, ``prices``, ``jobs`` and ``reviews`` where found, each with ``url`` and ``lines``.
    """
    urls = rival["urls"]
    want = {"home": urls[0]}
    for u in urls[1:]:
        want.setdefault(next((k for k, rx in _PARTS if re.search(rx, u, re.I)), f"page {len(want)}"), u)
    first = page(engine, urls[0])
    for link in (first.links if first else []) or []:
        words, href = str(link[0]), str(link[1])
        if href.startswith("http") and web.owner(web.host(href)) == web.owner(web.host(urls[0])):
            for k, rx in _PARTS:
                if k not in want and re.search(rx, f"{words} {urlsplit(href).path}", re.I):
                    want[k] = href
    out = {}
    for k, u in list(want.items())[:6]:
        got = first if u == urls[0] else page(engine, u)
        if got:
            out[k] = {"url": u, "lines": [" ".join(s.split())[:300] for s in got.text.splitlines() if len(s.split()) > 1][:600]}
    return out


def changes(old: dict[str, dict], new: dict[str, dict]) -> list[dict]:
    """What is really different between two snapshots; small changes of wording, counters and dates don't count.

    Args:
        old (dict[str, dict]): The earlier one.
        new (dict[str, dict]): The later one.

    Returns:
        list[dict]: ``part``, ``kind`` (``price``, ``job``, ``new`` or ``gone``), ``before``, ``after`` and ``url``.
    """
    out = []
    for part in new:
        if part not in old:
            continue
        a, b = old[part]["lines"], new[part]["lines"]
        gone, came = [x for x in a if x not in set(b)], [x for x in b if x not in set(a)]
        for y in list(came):
            x = max(gone, key=lambda g: difflib.SequenceMatcher(None, g, y).ratio(), default="")
            like = difflib.SequenceMatcher(None, x, y).ratio() if x else 0
            p, q = _PRICE.findall(x), _PRICE.findall(y)
            if like > 0.6 and p != q and (p or q):
                out.append({"part": part, "kind": "price", "before": x, "after": y, "url": new[part]["url"]})
            if like > 0.6:                                         # the same line, reworded: only a price in it matters
                gone.remove(x)
                came.remove(y)

        def real(s: str) -> bool:
            """Whether a line says something of its own.

            Args:
                s (str): The line.

            Returns:
                bool: False for dates, counters and scraps.
            """
            return len(re.findall(r"[A-Za-z]{3,}", s)) >= (2 if part == "jobs" else 5) and not re.search(r"cookie|copyright|©|all rights|last updated|\bago\b", s, re.I)
        kind = "job" if part == "jobs" else ""
        out += [{"part": part, "kind": kind or "new", "before": "", "after": y, "url": new[part]["url"]} for y in came if real(y)][:5]
        out += [{"part": part, "kind": kind or "gone", "before": x, "after": "", "url": new[part]["url"]} for x in gone if real(x)][:3]
    return sorted(out, key=lambda c: ("price", "job", "new", "gone").index(c["kind"]))


_MEANS = {"price": "They may be after other customers, or feel pressure on price.", "job": "They are putting people there, so expect more from that side in some months.", "new": "They want this to be noticed.", "gone": "It may have stopped, or it no longer sells."}


@SKILLS.add("prometheus_rival_add", r"(?:watch|track|follow) (?:my |the |this )?(?:competitor|rival|competition)s? (?P<name>[^:]+?)\s*(?::| at | on )\s*(?P<u>\S+\.\S+.*)", r"(?P<off>stop watching|unfollow|drop) (?:my |the )?(?:competitor|rival) (?P<name2>.+)")
def rival_add(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Begin or stop to watch a competitor's public pages.

    Say, for example: "watch the competitor Ravi Sensors: example.com, example.com/pricing".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``name`` and ``u``, the addresses; or ``name2`` to stop.

    Returns:
        tuple[str, dict]: What is watched.

    Raises:
        ValueError: When it isn't watched, or an address isn't public.
    """
    b = book("prometheus")
    if m.get("off"):
        r = b.one("rival", m["name2"])
        if r is None:
            raise ValueError(f"I'm not watching a competitor called {m['name2']}")
        b.drop(r["id"])
        return f"I stopped watching {r['name']}.", {}
    urls = [web.address(u.strip(",;")) for u in re.findall(r"[^\s,;]+\.[^\s,;]+", m["u"])][:5]
    if not urls:
        raise ValueError("Which address? Like \"watch the competitor Ravi Sensors: example.com\"")
    b.put("rival", m["name"].strip(), urls=urls, seen={}, day="")
    return f"I'll watch {m['name'].strip()}: {listed([web.host(u) + urlsplit(u).path.rstrip('/') for u in urls])}. I look for its prices, jobs and reviews from there. \"What changed at my competitors\" makes the first copy.", {"urls": urls}


@SKILLS.add("prometheus_rival_report", r"what(?:'s| has| is)? (?:changed|new|different) (?:at|with|from) (?:my |the )?(?:competitors?|competition|rivals?)(?: this week| since last week)?", r"(?:check|compare)(?: on)? (?:my |the )?(?:competitors|rivals)(?: pages| websites)?")
def rival_report(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """Real changes on your competitors' public pages since the last look, before and after, apart from what they might mean.

    Say, for example: "what changed at my competitors".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The changes; one line when nothing important did.

    Raises:
        ValueError: When none is watched.
    """
    b, today = book("prometheus"), date.today().isoformat()
    rivals = b.all("rival")
    if not rivals:
        raise ValueError("I'm not watching any competitor yet. Say \"watch the competitor Ravi Sensors: example.com\"")
    rows, first, shut, since = [], [], [], ""
    for r in rivals:
        now = snapshot(engine, r)
        if not now:
            shut.append(r["name"])
            continue
        if r.get("seen"):
            rows += [{**c, "who": r["name"]} for c in changes(r["seen"], now)]
            since = min(since or r["day"], r["day"])
        else:
            first.append(f"{r['name']} ({listed(sorted(now))})")
        b.change(r["id"], seen={**(r.get("seen") or {}), **now}, day=today)      # a page that didn't open today keeps its last copy
    tail = ([f"First copy made of {listed(first)}. From the next look on I can compare."] if first else []) + ([f"I couldn't open the pages of {listed(shut)}."] if shut else [])
    if not rows:
        return " ".join(tail) or f"Nothing important changed at your competitors since {since}.", {"changes": [], "first": first}
    lines = [f"Since {since}:"]
    for c in rows[:12]:
        lines.append(f"- {c['who']}, {c['part']}: " + (f"\"{c['before'][:160]}\" became \"{c['after'][:160]}\"" if c["before"] and c["after"] else f"new: \"{c['after'][:200]}\"" if c["after"] else f"gone: \"{c['before'][:200]}\"") + f" {c['url']}")
    top, last = rows[0], rows[-1]
    lines += ["What it might mean (my guess, not a fact):"] + [f"- {c['who']}, {c['part']}: {_MEANS[c['kind']]}" for c in {(c["who"], c["kind"]): c for c in rows}.values()][:4]
    move = {"price": f"Put your own price next to the new one of {top['who']} and decide whether to answer.", "job": f"Look at which skills {top['who']} is hiring for; it shows what they build next.", "new": f"Read the new part at {top['who']} and check whether your customers will ask about it.", "gone": f"Ask a customer whether they noticed that {top['who']} dropped this."}[top["kind"]]
    lines += [f"Consider: {move}", f"Ignore: {'the smaller wording on ' + last['who'] + ', ' + last['part'] if last is not top else 'everything else on their pages; I found only this'}."]
    return "\n".join(lines + tail), {"changes": rows, "first": first}


# ------------------------------------------------------------------ a hard question, weighed
_KINDS = (("study", 3, r"\.edu\b|\.ac\.|doi\.org|arxiv|nature\.com|sciencedirect|springer|wiley|pubmed|ncbi|ieee|mdpi|plos|jstor"), ("official figures", 3, r"\.gov\b|\.gov\.|\.nic\.in|who\.int|oecd|worldbank|un\.org|europa\.eu|iea\.org"),
          ("news", 2, r"reuters|bbc|apnews|thehindu|indianexpress|economist|ft\.com|nytimes|guardian|bloomberg|livemint"), ("forum", 1, r"reddit|quora|ycombinator|stackexchange"))
_PAID = re.compile(r"[^.]*\b(?:funded by|sponsored by|supported by (?:a grant|the|grants)|funding (?:from|was provided|came)|commissioned by|paid for by|conflicts? of interest)\b[^.]*\.?", re.I)


def origin(got: Any) -> dict:
    """Who made a page, of what kind it is, and who paid when it says so.

    Args:
        got (Any): The page.

    Returns:
        dict: ``by``, ``kind``, ``weight`` (1 to 3), ``date``, ``paid`` and ``method``.
    """
    kind, weight = next(((k, w) for k, w, rx in _KINDS if re.search(rx, got.url, re.I)), ("website", 1))
    how = re.search(r"\b(?:meta-analysis|systematic review|randomi[sz]ed|survey of [\d,]+|sample of [\d,]+|[\d,]+ (?:participants|respondents|patients|companies|households)|case study|interviews?|simulation|experiment)\b", got.text, re.I)
    paid = _PAID.search(got.text)
    return {"by": got.author or got.site or got.domain, "kind": kind, "weight": weight, "date": str(got.published or "")[:10], "paid": " ".join(paid[0].split())[:180] if paid else "", "method": how[0] if how else ""}


def same_study(pages: list) -> list[int]:
    """Which pages repeat the same study.

    Args:
        pages (list): Pages with ``text``.

    Returns:
        list[int]: For each page the place of the first that rests on the same source: a shared DOI, or two or more shared unusual figures.
    """
    marks = [(set(re.findall(r"\b10\.\d{4,9}/[^\s\"<>)]+", p.text)), {x for x in re.findall(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\.\d+\s*%", p.text[:15000])}) for p in pages]
    out: list[int] = []
    for i, (doi, figs) in enumerate(marks):
        out.append(next((out[j] for j in range(i) if doi & marks[j][0] and len(doi) <= 3 or len(figs & marks[j][1]) >= 2), i))
    return out


@SKILLS.add("prometheus_weigh_evidence", r"(?:weigh|judge) (?:up )?(?:the )?evidence\s*(?:[:,]|on|for|about|whether)\s*(?P<q>.+)", r"what does the evidence say (?:about|on)\s*:?\s*(?P<q2>.+)")
def weigh_evidence(engine: Any, text: str, m: dict) -> tuple[str, dict]:
    """A question answered from both sides: at least eight sources opened, repeats of one study counted once, and how sure to be.

    Say, for example: "weigh the evidence: do heat pumps pay off in a mild climate".

    Args:
        engine (Any): Prometheus.
        text (str): The request.
        m (dict): ``q``.

    Returns:
        tuple[str, dict]: The answer in three sentences, both cases, confidence, and where it comes from.

    Raises:
        ValueError: When too few sources can be opened.
    """
    q = (m.get("q") or m.get("q2") or "").strip().rstrip("?")
    if len(q.split()) < 3:
        raise ValueError("Which question? Like \"weigh the evidence: do heat pumps pay off in a mild climate\"")
    # What would change the answer is written down before anything is read.
    before = think(f"Question: {q}\nBefore looking anything up: which findings would make a careful person change their mind about it, whichever way they lean? Form: {{\"yes_if\": \"...\", \"no_if\": \"...\"}}", lambda x: bool(x["yes_if"] and x["no_if"]), mine=False, most=300) or {"yes_if": "independent studies with real measurements agree on it", "no_if": "independent measurements find no effect, or only those who sell it find one"}
    hits = look_up(engine, [(q, "web", None), (f"{q} study data", "web", None), (f"{q} criticism problems evidence against", "web", None), (f"{q} review meta-analysis", "web", None)], 8)
    with ThreadPoolExecutor(6) as pool:
        pages = [p for p in pool.map(lambda h: page(engine, h.url), hits[:18]) if p is not None and len(p.text) > 400]
    pages = pages[:12]
    if len(pages) < 3:
        raise ValueError(f"I could open only {plural(len(pages), 'source')} on that, too few to weigh anything")
    first, facts = same_study(pages), [origin(p) for p in pages]
    single = [i for i, f in enumerate(first) if f == i]
    want = set(terms(q))

    def best(p: Any, most: int = 5) -> str:
        """The passages of a page that speak to the question.

        Args:
            p (Any): The page.
            most (int): How many sentences. Defaults to ``5``.

        Returns:
            str: They, in the order of the page.
        """
        s = [x for x in sentences(p.text) if 40 < len(x) < 420]
        keep = sorted(sorted(range(len(s)), key=lambda i: -(len(want & set(terms(s[i]))) + 0.5 * bool(re.search(r"\d", s[i]))))[:most])
        return " ".join(s[i] for i in keep)
    cut = {n: best(pages[i]) for n, i in enumerate(single, 1)}
    got = think(f"Question: {q}\nSources, numbered:\n" + "\n".join(fence(f"[{n}] {t}", pages[single[n - 1]].domain, 1800) for n, t in cut.items())
                + '\nUse only these sources and cite them as [n] in every sentence of the answer and in every point.\nForm: {"answer": "exactly three sentences", "for": ["point [n]"], "against": ["point [n]"], "leans": {"1": "yes, no or unclear"}, "unwelcome": "the point most people would not like to hear [n]", "would_move": "what new information would change this"}',
                lambda x: bool(x["answer"]) and isinstance(x["leans"], dict) and (x["for"] or x["against"]), mine=False, most=2000)
    where = {n: pages[i].text for n, i in enumerate(single, 1)}
    if got:
        leans = {int(k): str(v).lower() for k, v in got["leans"].items() if str(k).isdigit() and int(k) in where}
        yes, no = (sum(facts[single[n - 1]]["weight"] for n, v in leans.items() if v.startswith(w)) for w in ("yes", "no"))
        answer, stats = verify(str(got["answer"]), where)
        checked = [verify(str(x), where) for x in [*got["for"][:4], *got["against"][:4]]]
        flagged = stats["flagged"] + sum(s["flagged"] for _, s in checked)
        sides = [t for t, _ in checked]
        pro, con = sides[:len(got["for"][:4])], sides[len(got["for"][:4]):]
        total = yes + no
        agree = abs(yes - no) / total if total else 0
        sure = round(max(5, min(90, 25 + 45 * agree * min(1, total / 14) + 2 * min(8, len(single)) - 6 * flagged)))
        lines = [answer, f"How sure: {sure} of 100. {'The sources mostly agree' if agree > 0.6 else 'The sources disagree'}; {len(single)} count separately."]
        lines += ["The case for:"] + [f"- {x}" for x in pro or ["I found none."]] + ["The case against:"] + [f"- {x}" for x in con or ["I found none, which can also mean that I searched badly."]]
        if got.get("unwelcome"):
            lines.append(f"What you may not want to hear: {verify(str(got['unwelcome']), where)[0]}")
        moves = got.get("would_move") or ""
    else:
        sure, answer, moves, pro, con = None, "", "", [], []
        lines = ["Without my language model I can't weigh them, so here is what each source says, without a verdict:"] + [f"- {t[:300]} [{n}]" for n, t in list(cut.items())[:8]]
    lines.append(f"Written down before I searched: yes if {before['yes_if'].rstrip('.')}; no if {before['no_if'].rstrip('.')}." + (f" What would move it now: {moves}" if moves else ""))
    lines.append("Sources:")
    for n, i in enumerate(single, 1):
        f, twins = facts[i], sum(x == i for x in first) - 1
        lines.append(f"[{n}] {pages[i].title or pages[i].domain}, {f['by']}, {f['date'] or 'no date'}, {f['kind']}" + (f", {f['method']}" if f["method"] else "") + (f". {f['paid']}" if f["paid"] else ". It doesn't say who paid") + (f". {plural(twins, 'other article repeats', 'other articles repeat')} it, counted once" if twins else "") + f". {pages[i].url}")
    if len(single) < 8:
        lines.append(f"I wanted at least eight separate sources and could open {len(single)}, so take this with more care.")
    return "\n".join(lines), {"answer": answer, "confidence": sure, "for": pro, "against": con, "sources": [{"url": pages[i].url, **facts[i]} for i in single], "repeats": len(pages) - len(single), "before": before}
