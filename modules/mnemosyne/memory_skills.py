"""
modules/mnemosyne/memory_skills.py

A better memory: what was true at a given time, tidying up doubles, which facts stay private, one search over everything
remembered, wishes you keep repeating, and what you have mastered of a syllabus.
"""
from __future__ import annotations

import difflib
import logging
import math
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from typing import Any, Optional

from core.book import book
from core.dates import resolve_range
from core.skills import Skills, confirm, listed, plural
from core.text_rank import stem, terms

logger = logging.getLogger(__name__)
SKILLS = Skills("mnemosyne")
#: Words in a fact's name or value that make it private unless you say otherwise.
_HEALTH = re.compile(r"\b(?:health|disease|illness|diagnos\w*|allerg\w*|medic(?:ine|ation|al)\w*|blood|doctor|therapy|depress\w*|anxiety|diabet\w*|asthma|pregnan\w*|surgery|hiv)\b", re.I)
_MONEY = re.compile(r"\b(?:salary|income|debt|loan|bank|account|savings|net worth|card|upi|pan|aadhaar|ifsc|tax)\b", re.I)
_SECRET = re.compile(r"\b(?:password|passcode|pin|otp|secret|api key|token|cvv|passport|licen[cs]e number)\b", re.I)


def words(key: str) -> str:
    """A fact's name in words.

    Args:
        key (str): The name under which it is stored.

    Returns:
        str: A fact's name in words.
    """
    return re.sub(r"[_:.]+", " ", re.sub(r"^user[_:]", "", key)).strip()


def classed(key: str, value: str = "") -> str:
    """How private a fact is.

    Args:
        key (str): Its key.
        value (str): Its value. Defaults to ``''``.

    Returns:
        str: ``secret`` (never in a prompt or on another person's screen), ``health``, ``money``, ``private`` or ``normal``.
    """
    own = book("mnemosyne").one("privacy", key) if key else None
    if own and own["name"] == key:
        return str(own["level"])
    t = f"{words(key)} {value}"
    return "secret" if _SECRET.search(t) else "health" if _HEALTH.search(t) else "money" if _MONEY.search(words(key)) else "normal"


def may_use(key: str, value: str, query: str = "") -> bool:
    """Whether a fact may go into the prompt for this request.

    Args:
        key (str): Its key.
        value (str): Its value.
        query (str): What was asked. Defaults to ``''``.

    Returns:
        bool: False for secrets, for anything private when a guest asks, and for private facts the question isn't about.
    """
    from core.request_origin import is_guest
    c = classed(key, value)
    if c == "normal":
        return True
    if c == "secret":
        return False
    if is_guest():
        return False
    about = {stem(w) for w in terms(query)}
    return bool(about & {stem(w) for w in terms(f"{words(key)} {value}")}) or bool(c == "health" and _HEALTH.search(query) or c == "money" and _MONEY.search(query))


def _find(mn: Any, name: str) -> Optional[dict]:
    """The fact whose name fits best.

    Args:
        mn (Any): Mnemosyne.
        name (str): What you called it.

    Returns:
        Optional[dict]: The fact.
    """
    want = {stem(w) for w in terms(name)}
    best = max(((len(want & {stem(w) for w in terms(words(f["key"]))}) / max(1, len(want | {stem(w) for w in terms(words(f["key"]))})), f) for f in mn.db.get_all_facts(limit=5000)), key=lambda x: x[0], default=(0, None))
    return best[1] if best[0] >= 0.34 else None


@SKILLS.add("mnemosyne_fact_then", r"what (?:was|were) my (?P<k>.+?) (?P<w>(?:in|on|at|during|before|last|back in|two|three|\d+) .+)", r"where did i (?P<v>live|work|study) (?P<w2>(?:in|on|before|last|during) .+)", r"what has changed about (?:me|what you know about me)(?: (?P<since>.+))?")
def fact_then(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """What was true at an earlier time.

    Say, for example: "what was my address in march 2026".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``k`` the fact and ``w`` the time, or ``since``.

    Returns:
        tuple[str, dict]: The value then and since when.

    Raises:
        ValueError: When it isn't known.
    """
    store = mn._knowledge_store()
    if not (m.get("k") or m.get("v")):
        span = resolve_range(m.get("since") or "last month")
        a = span.start if span else date.today() - timedelta(days=30)
        rows = [h for f in mn.db.get_all_facts(limit=5000) for h in store.history(f["key"], 50) if h["old_value"] and str(h["changed_at"])[:10] >= a.isoformat() and classed(f["key"], f["value"]) != "secret"]
        rows = [h for h in rows if not str(h["key"]).startswith(("orpheus_", "metis_", "ares_"))]      # poems and plans, not facts about you
        rows.sort(key=lambda h: h["changed_at"])
        return "\n".join(f"- {words(h['key'])}: {str(h['old_value'])[:80]} became {str(h['new_value'])[:80]} on {str(h['changed_at'])[:10]}" for h in rows[-20:]) or f"Nothing changed since {a:%d %B %Y}.", {"changes": rows[-20:]}
    name = m.get("k") or {"live": "home city address live", "work": "employer company job work", "study": "college university study"}[m["v"].lower()]
    f = _find(mn, name)
    if f is None:
        raise ValueError(f"I know nothing about your {m.get('k') or m['v'] + ' place'}")
    span = resolve_range(m.get("w") or m.get("w2") or "")
    if span is None:
        raise ValueError("Which time do you mean? For example \"what was my address in March 2026\"")
    before = (m.get("w") or m.get("w2") or "").lower().startswith("before")
    at = (span.start if before else span.end).isoformat()
    rows = sorted(store.history(f["key"], 200), key=lambda h: (str(h["changed_at"]), h["id"]))
    value, since = None, None
    for h in rows:
        if str(h["changed_at"])[:10] <= at:
            value, since = h["new_value"], str(h["changed_at"])[:10]
    if value is None:
        first = rows[0] if rows else None
        if first and first["old_value"]:
            return f"Your {words(f['key'])} was {first['old_value']}, until {str(first['changed_at'])[:10]}. I don't know since when.", {"value": first["old_value"]}
        made = str(f.get("created_at") or f.get("updated_at") or "")[:10]
        if made and made <= at:
            value, since = f["value"], made
        else:
            raise ValueError(f"I didn't know your {words(f['key'])} then; I learned it on {made or 'a later day'} ({f['value']})")
    now = "" if value == f["value"] else f" Now it is {f['value']}."
    return f"Your {words(f['key'])} was {value}, as I knew it since {since}.{now}", {"value": value, "since": since}


def doubles(facts: list[dict]) -> list[tuple[dict, dict]]:
    """Facts that say the same.

    Args:
        facts (list[dict]): ``key`` and ``value``.

    Returns:
        list[tuple[dict, dict]]: Which to keep and which to drop.
    """
    by: dict[str, list[dict]] = defaultdict(list)
    for f in facts:
        by[" ".join(sorted({stem(w) for w in terms(str(f["value"]))})) or str(f["value"]).lower()].append(f)
    out = []
    for v, fs in by.items():
        if len(fs) < 2 or len(v) < 3 or re.fullmatch(r"(?:yes|no|true|false|\d+)", v):
            continue
        fs.sort(key=lambda f: (-float(f.get("importance") or 0.5), len(f["key"])))
        for f in fs[1:]:
            a, b = {stem(w) for w in terms(words(fs[0]["key"]))}, {stem(w) for w in terms(words(f["key"]))}
            if a & b or difflib.SequenceMatcher(None, words(fs[0]["key"]), words(f["key"])).ratio() > 0.7:
                out.append((fs[0], f))
    return out


@SKILLS.add("mnemosyne_tidy", r"(?:tidy|clean) up (?:my |your )?memor(?:y|ies)", r"(?:merge|remove|consolidate) (?:the )?(?:duplicate|double)s?(?: (?:facts|memories))? (?:in|from) (?:my |your )?memory")
def tidy(mn: Any, text: str, m: dict) -> Any:
    """Merge facts that say the same, after a yes. What is dropped stays in the history.

    Say, for example: "tidy up my memory".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): Unused.

    Returns:
        Any: A question, or what was merged.
    """
    pairs = doubles(mn.db.get_all_facts(limit=5000))
    if not pairs:
        return "There is nothing to merge; no two facts say the same.", {"merged": 0}
    if not m.get("sure"):
        return confirm("mnemosyne_tidy", {}, f"{plural(len(pairs), 'fact')} {'says' if len(pairs) == 1 else 'say'} the same as another: " + "; ".join(f"\"{words(b['key'])}\" and \"{words(a['key'])}\" ({str(a['value'])[:50]})" for a, b in pairs[:6]) + ". I'd keep the second of each.", f"merge {len(pairs)} doubled facts")
    for a, b in pairs:
        mn._knowledge_store().record_change(b["key"], str(b["value"]), str(b.get("source") or ""), f"merged into {a['key']}", "tidy")
        mn.forget(b["key"])
    return f"I merged {plural(len(pairs), 'fact')}.", {"merged": len(pairs)}


@SKILLS.add("mnemosyne_privacy", r"(?:mark|treat|keep) my (?P<k>.+?) (?:as )?(?P<l>private|secret|normal|public)", r"(?:show|list|what is|which (?:of my )?facts are)(?: me)? (?:my )?(?:private|secret|sensitive)(?: facts| memories| information)?")
def privacy(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """How private a fact is, and which ones are.

    Say, for example: "mark my address as private".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``k`` and ``l``.

    Returns:
        tuple[str, dict]: A confirmation or the list, without secret values.

    Raises:
        ValueError: When there is no such fact.
    """
    if m.get("k"):
        f = _find(mn, m["k"])
        if f is None:
            raise ValueError(f"I know nothing about your {m['k']}")
        level = {"public": "normal"}.get(m["l"].lower(), m["l"].lower())
        book("mnemosyne").put("privacy", f["key"], level=level)
        return f"Your {words(f['key'])} is {level} now." + {"secret": " It never goes into a prompt, not even a local one.", "private": " I only use it when you ask about it, and never for a guest.", "normal": ""}[level], {"key": f["key"], "level": level}
    rows = [(f, c) for f in mn.db.get_all_facts(limit=5000) if (c := classed(f["key"], str(f["value"]))) != "normal"]
    if not rows:
        return "Nothing I remember counts as private. Say \"mark my address as private\" to change that.", {"facts": []}
    return f"{plural(len(rows), 'fact')} I treat with care. Health, money and private ones are only used when you ask about them, and never for a guest; secret ones never:\n" + "\n".join(f"- {words(f['key'])} ({c})" for f, c in rows[:30]), {"facts": [{"key": f["key"], "level": c} for f, c in rows]}


def fuse(lists: list[list[str]], k: int = 60) -> list[str]:
    """Join ranked lists (reciprocal rank fusion).

    Args:
        lists (list[list[str]]): Names, best first.
        k (int): Smoothing. Defaults to ``60``.

    Returns:
        list[str]: Names, best first.
    """
    score: Counter = Counter()
    for one in lists:
        for i, x in enumerate(one):
            score[x] += 1 / (k + i + 1)
    return [x for x, _ in score.most_common()]


_MODULES = "ares|metis|orpheus|apollo|pluto|athena|artemis|dionysus|prometheus|iris|chronos|hermes|charon|oracle|demeter|hephaestus|tethys|soteria|aeolus"


@SKILLS.add("mnemosyne_search_all", r"(?:search|look) (?:through |in )?(?:everything you (?:know|remember)|(?:my |your )(?:whole )?memory) for (?P<q>.+)", r"what do you (?:remember|have) about (?P<q2>.+?)(?: (?:anywhere|in total|altogether))")
def search_all(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Search facts, notes, summaries, people and past conversations at once, by words, by meaning and by age.

    Say, for example: "search everything you know for the pump".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``q``.

    Returns:
        tuple[str, dict]: The best matches with what they are and when.

    Raises:
        ValueError: Without anything to look for.
    """
    q = m.get("q") or m.get("q2") or ""
    want = [stem(w) for w in terms(q)]
    if not want:
        raise ValueError("What should I look for?")
    docs: dict[str, tuple[str, str, str]] = {}
    for f in mn.db.get_all_facts(limit=5000):
        if classed(f["key"], str(f["value"])) != "secret":
            docs[f"fact:{f['key']}"] = ("fact", f"{words(f['key'])}: {f['value']}", str(f.get("updated_at") or f.get("created_at") or ""))
    for n in mn.db.get_notes_with_ids(2000):
        docs[f"note:{n.get('id')}"] = ("note", str(n["query"] or ""), "")
    for s in mn.db.get_recent_summaries(200):
        docs[f"summary:{s.get('id')}"] = ("summary", str(s.get("content") or ""), str(s.get("period_end") or ""))
    if m.get("own"):                                                      # asked for a lesson or a report: what you said yourself, not talk about talk
        docs = {k: d for k, d in docs.items() if not re.match(rf"fact:(?:{_MODULES})_", k)}
    for i in [] if m.get("own") else mn.db.get_recent_interactions(3000):
        docs[f"talk:{len(docs)}"] = ("conversation", f"{i.get('query') or ''} {str(i.get('response') or '')[:400]}", str(i.get("pushed_at") or ""))
    for p in mn._knowledge_store().people():
        docs[f"person:{p['name']}"] = ("person", f"{p['name']} {p['relation']} {'; '.join(p['notes'])}", str(p["updated"]))
    bags = {k: Counter(stem(w) for w in terms(d[1])) for k, d in docs.items()}
    n, mean = len(bags) or 1, sum(sum(b.values()) for b in bags.values()) / (len(bags) or 1) or 1
    have = Counter(w for b in bags.values() for w in set(b))

    def bm(b: Counter) -> float:
        """How well the words fit (BM25).

        Args:
            b (Counter): The words of a document.

        Returns:
            float: The score.
        """
        size = sum(b.values())
        return sum(math.log(1 + (n - have[w] + 0.5) / (have[w] + 0.5)) * b[w] * 2.2 / (b[w] + 1.2 * (0.25 + 0.75 * size / mean)) for w in want if b[w])
    by_word = [k for s, k in sorted(((bm(b), k) for k, b in bags.items()), reverse=True) if s > 0][:60]
    lists = [by_word, sorted(by_word, key=lambda k: docs[k][2], reverse=True)]
    if mn.vector_store:
        try:
            got = [r for r in mn.vector_store.search(q, n_results=20) if r.get("score", 0) >= 0.55]
            ids = [f"fact:{(r.get('metadata') or {}).get('key')}" for r in got]
            lists.append([i for i in ids if i in docs])
        except Exception:
            logger.debug("search by meaning failed", exc_info=True)
    best = fuse([lists[0], lists[0], *lists[1:]])[:8]
    if not best:
        return f"I remember nothing about {q}.", {"hits": []}
    return f"About {q}:\n" + "\n".join(f"- {docs[k][0]}{', ' + docs[k][2][:10] if docs[k][2] else ''}: {' '.join(docs[k][1].split())[:180]}" for k in best), {"hits": [{"kind": docs[k][0], "text": docs[k][1][:400], "at": docs[k][2]} for k in best]}


_WISHES = {"answer in fewer words": r"\b(?:shorter|too long|be brief|keep it short|in short|tl;?dr|less detail|too much text)\b", "answer with more detail": r"\b(?:more detail|explain more|elaborate|too short|go deeper)\b", "use bullet points": r"\b(?:in|as|with|use) (?:bullet points|bullets|a list)\b",
           "answer in simple words": r"\b(?:simpler|simple words|explain like|eli5|in plain (?:words|english))\b", "show the calculation": r"\b(?:show (?:the |your )?(?:steps|working|calculation)|step by step)\b", "answer in Hindi": r"\bin hindi\b", "answer in Marathi": r"\bin marathi\b", "give a table": r"\b(?:in|as) a table\b", "name your sources": r"\b(?:with sources|give (?:me )?(?:the )?sources?|cite)\b"}


@SKILLS.add("mnemosyne_wishes", r"what (?:do i|have i) (?:keep asking|keep repeating|always ask)(?: you)?(?: for)?", r"(?:learn|suggest) my preferences(?: from (?:how|what) i (?:ask|say))?", r"remember (?:those|these|that) preferences?")
def wishes(mn: Any, text: str, m: dict) -> Any:
    """Wishes about answers that you repeated, offered as a lasting preference.

    Say, for example: "what do i keep asking for".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): Unused.

    Returns:
        Any: A question, or a confirmation.
    """
    said: Counter = Counter()
    for i in mn.db.get_recent_interactions(1500):
        for w, rx in _WISHES.items():
            said[w] += bool(re.search(rx, str(i.get("query") or ""), re.I))
    have = str(mn.db.get_fact("answer_style") or "")
    new = [w for w, k in said.most_common() if k >= 3 and w not in have]
    if {"answer in fewer words", "answer with more detail"} <= set(new):               # it depends; don't guess
        new = [w for w in new if w not in ("answer in fewer words", "answer with more detail")]
    if not new:
        return "I see no wish that you repeated at least three times and that I don't already follow.", {"wishes": dict(said)}
    if not m.get("sure"):
        return confirm("mnemosyne_wishes", {}, f"You often ask me to {listed([f'{w} ({said[w]} times)' for w in new[:4]])}. Shall I always do that?", "remember how you like answers")
    mn.learn("answer_style", "; ".join(filter(None, [have, *new[:4]])), source="user")
    mn.db.set_fact_importance("answer_style", 0.95)
    return f"From now on I'll {listed(new[:4])}. Change it with \"forget my answer style\".", {"saved": new[:4]}


# -- learning ----------------------------------------------------------------------------------------------------------------
@SKILLS.add("mnemosyne_syllabus", r"(?:my |the )?syllabus (?:for|of) (?P<s>[^:]+?)\s*(?::|is)\s*(?P<t>.+)", r"(?:add|save) (?:the |a )?syllabus (?:for|of) (?P<s2>[^:]+?)\s*:\s*(?P<t2>.+)")
def syllabus(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Keep the topics of a subject, in the order they build on each other.

    Say, for example: "syllabus for thermodynamics: first law; second law; entropy".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``s`` and ``t``; "(needs X)" after a topic names what comes first.

    Returns:
        tuple[str, dict]: What was kept.
    """
    s, raw = (m.get("s") or m["s2"]).strip().lower(), m.get("t") or m["t2"]
    topics = []
    for part in re.split(r"[;\n]|,(?![^()]*\))", raw):
        if x := part.strip(" .-•"):
            n = re.search(r"\(needs ([^)]+)\)", x, re.I)
            topics.append({"name": re.sub(r"\s*\(needs [^)]+\)|^\d+[.)]\s*", "", x, flags=re.I).strip(), "needs": [y.strip().lower() for y in re.split(r",|\band\b", n[1])] if n else []})
    old = {t["name"].lower(): t for t in (book("mnemosyne").one("syllabus", s) or {}).get("topics", [])}
    for t in topics:
        t["marks"] = old.get(t["name"].lower(), {}).get("marks", [])
    book("mnemosyne").put("syllabus", s, topics=topics)
    return f"The syllabus of {s} has {plural(len(topics), 'topic')}. Tell me how you do, like \"I got 7 out of 10 in {topics[0]['name']}\", and ask \"what should I study in {s}\".", {"topics": topics}


def mastery(marks: list[dict], today: date) -> float:
    """How well a topic is known: recent results count more, and it fades without practice.

    Args:
        marks (list[dict]): ``day`` and ``share`` (0 to 1).
        today (date): The day that counts as today.

    Returns:
        float: 0 to 1.
    """
    if not marks:
        return 0.0
    w = [0.6 ** (len(marks) - 1 - i) for i in range(len(marks))]
    level = (sum(a * r["share"] for a, r in zip(w, marks)) + 0.5 * 0.4) / (sum(w) + 0.4)      # one good result isn't proof
    age = (today - date.fromisoformat(marks[-1]["day"])).days
    return level * (0.4 + 0.6 * math.exp(-age / (20 * (1 + len(marks)))))


@SKILLS.add("mnemosyne_topic_result", r"i (?:got|scored|had) (?P<a>\d+(?:\.\d+)?)\s*(?:out of|/|of)\s*(?P<b>\d+(?:\.\d+)?) (?:in|on|for) (?P<t>.+)", r"i (?P<k>understand|understood|don't understand|didn't understand|struggle with|have mastered|finished) (?:the topic )?(?P<t2>.+)",
            check=lambda m: any((m.get("t") or m.get("t2") or "").lower() in t["name"].lower() or t["name"].lower() in (m.get("t") or m.get("t2") or "").lower() for r in book("mnemosyne").all("syllabus") for t in r["topics"]))
def topic_result(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Note how you did in a topic.

    Say, for example: "i got 7 out of 10 in entropy".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``a`` out of ``b`` in ``t``; or ``k``.

    Returns:
        tuple[str, dict]: How well you know it now.

    Raises:
        ValueError: When no syllabus has the topic.
    """
    want = (m.get("t") or m.get("t2") or "").lower()
    share = min(1.0, float(m["a"]) / max(1e-9, float(m["b"]))) if m.get("a") else 0.2 if re.search(r"n't|struggle", m["k"], re.I) else 0.85
    for r in book("mnemosyne").all("syllabus"):
        for t in r["topics"]:
            if want in t["name"].lower() or t["name"].lower() in want:
                t["marks"] = [*t["marks"], {"day": date.today().isoformat(), "share": round(share, 3)}][-20:]
                book("mnemosyne").change(r["id"], topics=r["topics"])
                return f"Noted for {t['name']}. I put you at {mastery(t['marks'], date.today()):.0%} there.", {"topic": t["name"]}
    raise ValueError("No syllabus of yours has that topic")


@SKILLS.add("mnemosyne_study_next", r"what should i (?:study|learn|revise)(?: next)?(?: (?:in|for) (?P<s>.+))?", r"(?:show|how is) my (?:mastery|progress|syllabus)(?: (?:in|of|for) (?P<s2>.+))?", check=lambda m: bool(book("mnemosyne").all("syllabus")))
def study_next(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Which topic to study next, and why.

    Say, for example: "what should i study next".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``s``, the subject.

    Returns:
        tuple[str, dict]: The topics with how well you know them.

    Raises:
        ValueError: Without a syllabus.
    """
    s = m.get("s") or m.get("s2")
    r = book("mnemosyne").one("syllabus", s) if s else (book("mnemosyne").all("syllabus") or [None])[-1]
    if r is None:
        raise ValueError("I have no syllabus" + (f" for {s}" if s else "") + ". Say \"syllabus for thermodynamics: first law; second law; entropy (needs second law)\"")
    today = date.today()
    know = {t["name"].lower(): mastery(t["marks"], today) for t in r["topics"]}

    def ready(t: dict) -> bool:
        """Whether what it builds on is known.

        Args:
            t (dict): The topic.

        Returns:
            bool: True if so.
        """
        return all(max((v for k, v in know.items() if n in k or k in n), default=1.0) >= 0.6 for n in t["needs"])
    open_ = [t for t in r["topics"] if know[t["name"].lower()] < 0.75]
    if not open_:
        return f"You know every topic of {r['name']} well. Repeat the oldest one now and then.", {"mastery": know}
    go = [t for t in open_ if ready(t)] or open_
    fresh = max(go, key=lambda t: (bool(t["marks"]), know[t["name"].lower()] if t["marks"] else -r["topics"].index(t)))
    why = "you started it but aren't sure yet" if fresh["marks"] else "it is the next one you haven't started" + (", and you know what it builds on" if fresh["needs"] else "")
    bars = "\n".join(f"- {t['name']}: {know[t['name'].lower()]:.0%}" + ("" if t["marks"] else ", not started") + ("" if ready(t) else f", first {listed(t['needs'])}") for t in r["topics"])
    return f"Next in {r['name']}: {fresh['name']}, because {why}.\n{bars}", {"next": fresh["name"], "mastery": know}


@SKILLS.add("mnemosyne_exam_questions", r"(?:make|give|write|generate|create)(?: me)? (?P<n>\d+)?\s*(?:(?:practice|exam|exam[- ]style|theory|viva|numerical) )+questions (?:on|about|for|from) (?P<t>.+)")
def exam_questions(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """Exam questions with model answers and marks, from your own notes where there are any.

    Say, for example: "give me 5 exam questions on heat transfer".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): ``n`` and ``t``.

    Returns:
        tuple[str, dict]: The questions; ask for the answers afterwards.

    Raises:
        ValueError: When there is neither material nor a language model.
    """
    import json
    n, t = max(1, min(15, int(m.get("n") or 5))), m["t"].strip()
    want = {stem(w) for w in terms(t)}
    src = [f"{words(f['key'])}: {f['value']}" for f in mn.db.get_all_facts(limit=5000) if want & {stem(w) for w in terms(f"{f['key']} {f['value']}")} and classed(f["key"], str(f["value"])) == "normal"]
    try:
        src += list(mn._quiz_sources(t))
    except Exception:
        logger.debug("no material from the quiz", exc_info=True)
    body = "\n".join(dict.fromkeys(src))[:9000]
    lent = "" if body else mn.team.ask("overview", t)               # nothing of yours: Hecate finds somebody who has the basics
    llm = getattr(mn, "hestia_llm", None)
    qs: list[dict] = []
    if llm is not None:
        try:
            raw = llm.generate(f"Write {n} exam questions about {t}{' (numerical, with values and units)' if 'numerical' in text.lower() else ''}, from easy to hard, each with marks and a model answer.\n"
                               + (f"Use only this material:\n{body or lent}\n" if body or lent else "Use only textbook knowledge you are sure of.\n") + 'Reply as JSON: {"questions": [{"q": "...", "marks": 5, "answer": "...", "level": "remember|understand|apply|analyse"}]}', fmt="json")
            qs = [q for q in json.loads(raw).get("questions", []) if isinstance(q, dict) and q.get("q") and q.get("answer")][:n]
        except Exception:
            qs = []
    if not qs and src:                                             # without a model: ask for the facts themselves
        for line in dict.fromkeys(src):
            k, _, v = line.partition(":")
            if v.strip() and len(qs) < n:
                qs.append({"q": f"What do you know about {k.strip()}? Explain in your own words.", "marks": 3, "answer": v.strip()[:400], "level": "remember"})
    if not qs:
        raise ValueError(f"I have no notes about {t}, and no language model answers right now")
    book("mnemosyne").put("questions", "last", topic=t, items=qs)
    return "\n".join(f"{i}. {q['q']} [{q.get('marks', '?')} marks]" for i, q in enumerate(qs, 1)) + "\nSay \"show the answers\" when you have tried." + (" They are made from your own notes." if body else " They don't come from your notes, so check the answers against your book."), {"questions": qs}


@SKILLS.add("mnemosyne_exam_answers", r"(?:show|give)(?: me)? the (?:model )?answers(?: to (?:the |those )?(?:exam |practice )?questions)?", check=lambda m: bool(book("mnemosyne").all("questions")))
def exam_answers(mn: Any, text: str, m: dict) -> tuple[str, dict]:
    """The model answers to the last questions.

    Say, for example: "show the model answers".

    Args:
        mn (Any): Mnemosyne.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The model answers to the last questions.
    """
    asked = book("mnemosyne").all("questions")
    if not asked:
        raise ValueError("I haven't asked you any questions yet. Try \"give me 5 exam questions on heat transfer\"")
    r = asked[-1]
    return f"{r['topic'][:1].upper() + r['topic'][1:]}:\n" + "\n".join(f"{i}. {q['answer']}" for i, q in enumerate(r["items"], 1)), {"answers": [q["answer"] for q in r["items"]]}

