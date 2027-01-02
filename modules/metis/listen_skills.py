"""
modules/metis/listen_skills.py

Texts that other people or your own notes hold: what customers complain about most, in their words, and a task you did once turned
into steps for somebody on their first day. Names, contact details and passwords are taken out before anything is shown or written.
"""
from __future__ import annotations

import csv
import io
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

from core import documents
from core.dates import resolve_day
from core.local_files import need, new, pick
from core.redact import redact
from core.skills import Skills, listed, plural
from core.think import think
from core.untrusted import fence

SKILLS = Skills("metis")
_BAD = re.compile(r"\b(?:not|n't|never|no|can'?t|cannot|won'?t|bad|poor|slow|late|broken?|broke|fail\w*|crash\w*|error|wrong|missing|confus\w*|difficult|hard to|expensive|refund|return\w*|damaged?|leak\w*|disappoint\w*|worst|terrible|useless|waste|problem|issue|complain\w*|delay\w*|waiting|waited|stuck|rude|unclear|noisy|overheat\w*|stopped)\b", re.I)
_GOOD = re.compile(r"\b(?:love|loved|great|excellent|perfect|amazing|good|best|easy|fast|quick|helpful|friendly|recommend|reliable|happy|works (?:well|great|perfectly)|worth|solid|smooth|saved|brilliant)\b", re.I)
_BLAND = frozenset("the and for with this that was were are not but have has had very they them you your our from when what which would could should there here been being after before just only also too then than all any some more most much really still even got get can will product service item order company team app one two time day days week month customer support".split())
_CONTACT = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+|(?<!\w)\+?\d[\d ()-]{8,}\d\b")
_SHORT = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+)?")


def rows_of(path: Path) -> list[dict]:
    """What customers wrote, from a table or a text.

    Args:
        path (Path): A .csv, .xlsx, .txt or other readable file; in a text every paragraph or list item is one voice.

    Returns:
        list[dict]: ``text``, ``who`` (to count each person once), ``day`` (or None) and ``link``.

    Raises:
        ValueError: When a table has no column with texts.
    """
    if path.suffix.lower() in (".csv", ".xlsx"):
        if path.suffix.lower() == ".csv":
            table: list = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig", errors="replace"))))
        else:
            import openpyxl
            table = [list(r) for r in openpyxl.load_workbook(path, data_only=True, read_only=True).worksheets[0].iter_rows(values_only=True)]
        table = [r for r in table if any(str(c or "").strip() for c in r)]
        if len(table) < 2:
            raise ValueError(f"{path.name} is empty")
        names = [str(c or "").strip().lower() for c in table[0]]

        def at(rx: str) -> Optional[int]:
            """The column with a heading.

            Args:
                rx (str): What it looks like.

            Returns:
                Optional[int]: Its place.
            """
            return next((i for i, n in enumerate(names) if re.search(rx, n)), None)
        body = at(r"text|review|comment|message|feedback|body|description|content|answer|complaint")
        if body is None:                                           # the column with the longest texts
            size = [sum(len(str(r[i] or "")) for r in table[1:] if i < len(r)) for i in range(len(names))]
            body = max(range(len(names)), key=lambda i: size[i])
            if size[body] / (len(table) - 1) < 15:
                raise ValueError(f"I see no column with texts in {path.name}, only {listed(names[:8])}")
        who, day, link = at(r"name|user|customer|author|e-?mail|account|phone"), at(r"date|time|created|day"), at(r"link|url|ticket|\bid\b")
        out = []
        for i, r in enumerate(table[1:], 2):
            r = list(r) + [None] * (len(names) - len(r))
            if str(r[body] or "").strip():
                when = r[day] if day is not None else None
                out.append({"text": " ".join(str(r[body]).split()), "who": str(r[who] or "").strip().lower() if who is not None else "", "day": when.date() if hasattr(when, "date") else _day(str(when or "")),
                            "link": str(r[link]) if link is not None and r[link] else f"{path.name}, row {i}"})
        return out
    parts = [" ".join(re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", x).split()) for x in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d+[.)])\s)", documents.read(path))]
    return [{"text": x, "who": "", "day": None, "link": f"{path.name}, entry {i}"} for i, x in enumerate(parts, 1) if len(x.split()) > 2 and not x.startswith("#")]


def _day(t: str) -> Optional[date]:
    """A date in a cell.

    Args:
        t (str): Such as "2026-12-03 10:22" or "3/12/2026".

    Returns:
        Optional[date]: The day.
    """
    m = re.match(r"\s*(\d{4})-(\d\d)-(\d\d)", t)
    try:
        return date(int(m[1]), int(m[2]), int(m[3])) if m else resolve_day(t, date.today()) if t.strip() else None
    except ValueError:
        return None


def hide(text: str, names: set[str]) -> str:
    """A quote without names, addresses and numbers of people.

    Args:
        text (str): The words.
        names (set[str]): Names that stand in the table.

    Returns:
        str: The rest is exact.
    """
    t = _CONTACT.sub("[contact]", redact(text))
    for n in sorted(names, key=len, reverse=True):
        t = re.sub(rf"\b{re.escape(n)}\b", "[name]", t, flags=re.I)
    return re.sub(r"\b((?:Mr|Mrs|Ms|Dr|Shri|Smt)\.? )[A-Z]\w+(?: [A-Z]\w+)?", r"\1[name]", re.sub(r"(?i:\b(?:my name is|regards,?|thanks,?|i am|i'm|spoke to|spoke with|agent|talked to)) " + _SHORT.pattern, lambda m: re.sub(_SHORT.pattern + "$", "[name]", m[0]), t))


def group(texts: list[str]) -> list[int]:
    """Put texts about the same problem together.

    Args:
        texts (list[str]): What people wrote.

    Returns:
        list[int]: The group of each.
    """
    if len(texts) < 3:
        return list(range(len(texts)))
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        from core.shared_models import get_sentence_transformer
        x, far = np.asarray(get_sentence_transformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True)), 0.62
        if x.ndim != 2 or len(x) != len(texts):
            raise ValueError("no vectors")
    except Exception:                                              # without the model for meanings, words have to do
        stem = [" ".join(re.sub(r"(?:ies|ing|ed|es|s|e|y)$", "", w) if len(w) > 4 else w for w in re.findall(r"[a-z]{3,}", t.lower()) if w not in _BLAND) or "nothing" for t in texts]
        x, far = TfidfVectorizer(sublinear_tf=True).fit_transform(stem).toarray(), 0.9
    return [int(i) for i in AgglomerativeClustering(n_clusters=None, distance_threshold=far, metric="cosine", linkage="average").fit_predict(x)]


def _label(texts: list[str]) -> str:
    """A plain name for a group: the words most of its texts share.

    Args:
        texts (list[str]): The texts.

    Returns:
        str: Two or three words.
    """
    c: Counter = Counter()
    for t in texts:
        c.update({w for w in re.findall(r"[a-z]{4,}", t.lower()) if w not in _BLAND})
    return " ".join(w for w, _ in c.most_common(3)) or "other"


@SKILLS.add("metis_feedback_themes", r"(?:what do (?:my |our )?customers (?:complain about|say|want|love)|(?:listen to|go through|analy[sz]e|summari[sz]e|sort) (?:my |our |the )?(?:customer )?(?:feedback|reviews|complaints|support tickets|survey answers))(?P<rest>.*)")
def feedback(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """The five problems that most customers have, with two exact quotes each, whether they grow, what to fix first, and what people love.

    Say, for example: "analyse the customer feedback in reviews.csv".

    Args:
        me (Any): Metis.
        text (str): The request with one or more files.
        m (dict): ``rest`` of it.

    Returns:
        tuple[str, dict]: The themes.

    Raises:
        ValueError: When there is too little to sort.
    """
    kinds = (".csv", ".xlsx", ".txt", ".md", ".docx", ".pdf")
    paths = [p for p in (pick(x, kinds) for x in re.split(r"\s*(?:,| and )\s*", m.get("rest") or "") if re.search(r"\.\w{2,4}\b", x)) if p] or [need(text, kinds, "feedback")]
    rows = [r for p in dict.fromkeys(paths) for r in rows_of(p)]
    if len(rows) < 5:
        raise ValueError(f"That is {plural(len(rows), 'voice', 'voices')}, too few to find a pattern. Read them yourself, it's quicker")
    names = {w for r in rows if r["who"] and "@" not in r["who"] for w in [r["who"], *r["who"].split()] if len(w) > 2 and not w.isdigit()}
    bad = [r for r in rows if len(_BAD.findall(r["text"])) > len(_GOOD.findall(r["text"])) or len(_BAD.findall(r["text"])) == len(_GOOD.findall(r["text"])) > 0]
    good = [r for r in rows if len(_GOOD.findall(r["text"])) > len(_BAD.findall(r["text"]))]
    sets: dict[int, list[dict]] = defaultdict(list)
    for r, g in zip(bad, group([r["text"] for r in bad])):
        sets[g].append(r)
    days = sorted(r["day"] for r in rows if r["day"])
    last = days[-1] if days else None
    themes = []
    for some in sets.values():
        people = {r["who"] or r["link"] for r in some}             # each person counts once for a problem
        now = {r["who"] or r["link"] for r in some if last and r["day"] and r["day"] > last - timedelta(days=30)}
        then = {r["who"] or r["link"] for r in some if last and r["day"] and last - timedelta(days=60) < r["day"] <= last - timedelta(days=30)}
        trend = "" if not last or days[0] > last - timedelta(days=45) else "rising" if len(now) > 1.3 * len(then) and len(now) - len(then) > 1 else "falling" if len(then) > 1.3 * len(now) and len(then) - len(now) > 1 else "steady"
        quotes, had = [], set()
        for r in sorted(some, key=lambda r: abs(len(r["text"]) - 110)):
            if (r["who"] or r["link"]) not in had and len(quotes) < 2:
                had.add(r["who"] or r["link"])
                quotes.append({"words": hide(r["text"][:300], names) + ("..." if len(r["text"]) > 300 else ""), "link": r["link"]})
        themes.append({"name": _label([r["text"] for r in some]), "people": len(people), "trend": trend, "last_30": len(now), "before": len(then), "quotes": quotes})
    themes.sort(key=lambda t: (-t["people"], t["trend"] != "rising"))
    top = themes[:5]
    if not top:
        return f"None of the {len(rows)} voices complains about something I recognise.", {"themes": []}
    d = think("Name each group of customer complaints by the problem they have, not by the feature they ask for, in at most seven words.\n" + "\n".join(fence(f"{i}. " + " | ".join(q["words"] for q in t["quotes"]), f"group {i}", 700) for i, t in enumerate(top, 1))
              + '\nForm: {"names": ["name of group 1", "name of group 2"]}', lambda x: len(x["names"]) >= len(top) and all(x["names"]), most=300)
    for t, n in zip(top, d["names"] if d else []):
        t["name"] = str(n).strip()
    lines = [f"{len(rows)} voices, {len(bad)} with a complaint. The problems most people have:"]
    for i, t in enumerate(top, 1):
        lines.append(f"{i}. {t['name']}: {plural(t['people'], 'person', 'people')}" + (f", {t['trend']} ({t['before']} to {t['last_30']} in 30 days)" if t["trend"] else "") + (". Too few to trust yet" if t["people"] < 5 else ""))
        lines += [f"   \"{q['words']}\" ({q['link']})" for q in t["quotes"]]
    first = max(top, key=lambda t: t["people"] * (1.5 if t["trend"] == "rising" else 0.7 if t["trend"] == "falling" else 1))
    rest = [t for t in top if t is not first]
    lines.append(f"Fix first: {first['name']}. " + (f"{plural(first['people'], 'person', 'people')} against {rest[0]['people']} for the next" if rest else "It is the only one") + (", and it is growing" if first["trend"] == "rising" else "") + f". You'll know it worked when fewer than {max(1, round(first['people'] / 2))} mention it in as long a time.")
    if len(top) > 1 and first["people"] < 5:
        lines.append("With so few people, ask ten customers before you spend much on it.")
    loved: Counter = Counter()
    for r in good:
        for k in re.finditer(r"\b(?:love|loved|great|easy|fast|quick|reliable|perfect|helpful|saved|best|recommend|works)\b(?:[ ,]+[\w'-]+){1,5}", r["text"], re.I):
            loved[hide(" ".join(k[0].split()[:6]), names).lower().rstrip(",")] += 1
    if loved:
        lines.append("In their own words, for your website: " + listed([f"\"{k}\"" for k, _ in loved.most_common(6)]) + ".")
    if not last:
        lines.append("There are no dates in it, so I can't say what grows.")
    lines.append("I sort by wording, so one group can hold two problems. Names and contacts are taken out; look over the quotes before you publish them.")
    return "\n".join(lines), {"themes": top, "voices": len(rows), "first": first["name"], "loved": [k for k, _ in loved.most_common(6)]}


# ------------------------------------------------------------------ a guide for the first day
_SOUND = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mkv", ".mov", ".webm")
_FOG = ((r"\b(?:the usual|as usual|like (?:always|last time|before)|normal way|you know)\b", "What exactly is the usual here?"), (r"\b(?:somewhere|some folder|that (?:file|thing|page|folder)|the (?:thing|stuff))\b", "Which one, and where is it?"),
        (r"\b(?:if needed|as needed|when necessary|if (?:it's |it is )?(?:wrong|off|not right)|check (?:it|that it) (?:is |looks )?(?:ok|okay|fine|good|right))\b", "How do I see whether it is right?"), (r"\b(?:a bit|a little|some|enough|a few|roughly|about right|until it looks)\b", "How much is that, in numbers?"),
        (r"\b(?:log ?in|sign ?in)\b", "With which account, and who gives me access?"), (r"\b(?:send|give|forward|tell|ask|inform)\b(?!.*\bto [A-Z\[]|.*@)", "To whom?"), (r"\b(?:quickly|carefully|properly|correctly)\b", "What does that mean in practice?"))
_HUMAN = re.compile(r"\b(?:approve|sign(?! ?in)|decide|judge|choose|call|phone|meet|negotiat\w*|taste|look at the (?:part|machine)|lift|mount|screw|weld|inspect|pay|transfer|hand over|interview)\b", re.I)
_DO = re.compile(r"\b(?:open|click|go to|select|choose|type|enter|copy|paste|save|download|upload|export|import|check|compare|send|print|scan|create|make|add|remove|delete|fill|write|press|run|start|stop|close|attach|rename|move|mount|measure|cut|drill|turn|switch|set|call|sign|approve|log ?in|sort|filter|update|clean|wait|read|note|record|weigh|mix|connect|disconnect)\b", re.I)


def tasks_in(text: str) -> list[str]:
    """The actions in some notes, in order.

    Args:
        text (str): Notes or a transcript.

    Returns:
        list[str]: One action each.
    """
    out = []
    for s in re.split(r"(?<=[.!?;])\s+|\n+|,?\s+(?:and )?(?:then|after that|next|afterwards|finally)\b,?\s*|,?\s+and\s+(?=" + _DO.pattern + ")", text, flags=re.I):
        s = re.sub(r"^(?:\W+|\d+[.)]\s*)|^(?:okay|ok|so|now|then|next|after that|finally|first(?:ly)?|well|basically|and|um|uh|i|we|you)\b[, ]*(?:just |then |usually |always |have to |need to |will )*", "", s.strip(), flags=re.I)
        s = re.sub(r"^(?:i|we|you) (?:just |then |usually |always |have to |need to )*", "", s, flags=re.I).strip(" ,.;")
        if len(s.split()) > 1 and _DO.search(s):
            out.append(s[:1].upper() + s[1:])
    return out


def _named(steps: list[int]) -> str:
    """Some steps in words.

    Args:
        steps (list[int]): Their numbers.

    Returns:
        str: "step 2" or "steps 1 and 4".
    """
    return f"step{'s' * (len(steps) != 1)} {listed(steps)}"


@SKILLS.add("metis_process_guide", r"(?:turn|make|write)(?: up)? (?:this|these|my|the) (?P<w>notes?|recording|task|process|steps?)(?: (?:about|of|on|for) (?P<t>[^:.]{3,80}?))? (?:in)?to (?:an? )?(?:step[- ]by[- ]step )?(?:guide|procedure|instructions?|sop|how-to)\s*(?::\s*(?P<q>.+)|(?P<f>.*))?", r"write (?:an? )?(?:sop|procedure|step[- ]by[- ]step guide) (?:for|on|about) (?P<t2>[^:]{3,80}?)\s*(?::|from)\s*(?P<q2>.+)")
def process_guide(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """A task you did once as steps for somebody's first day, with the places where they would get stuck and which steps a program could take over.

    Say, for example: "write a procedure for the weekly report: I open the sales sheet, filter the last week, then export it and send it".

    Args:
        me (Any): Metis.
        text (str): The request with notes, or a file or recording.
        m (dict): ``t`` or ``t2`` the task, ``q`` or ``q2`` the notes, ``f`` a file.

    Returns:
        tuple[str, dict]: The steps, the open questions, and the file.

    Raises:
        ValueError: When the notes hold no steps.
    """
    said = (m.get("q") or m.get("q2") or "").strip()
    p = pick(said or m.get("f") or "", (*_SOUND, ".txt", ".md", ".docx", ".pdf", ".vtt", ".srt")) if re.search(r"\.\w{2,4}\b", said or m.get("f") or "") else None
    if p and p.suffix.lower() in _SOUND:
        got = me.queries.ask("iris", "recording_text", {"path": str(p)}, default=None) or {}
        if not got.get("parts"):
            raise ValueError(got.get("problem") or "I couldn't get the words out of that recording")
        said = "\n".join(x["text"] for x in got["parts"])
    elif p:
        said = documents.read(p)
    if not said:
        raise ValueError("Give me the notes, or a file: \"write a procedure for the weekly report: I open the sales sheet, ...\"")
    # Sorted before anything is hidden: a secret can end with the full stop that parts two steps.
    plain = [_CONTACT.sub("[contact]", redact(x)) for x in tasks_in(said)]
    said = _CONTACT.sub("[contact]", redact(said))
    task = (m.get("t") or m.get("t2") or (p.stem.replace("_", " ") if p else "") or "this task").strip()
    d = think(f"Turn these notes on \"{task}\" into a guide for somebody on their first day. Use only what the notes say. Where something is missing, write [ask] and don't invent it.\n" + fence(said, "the notes", 9000)
              + '\nForm: {"when": "when to use it", "done": "what a finished result looks like", "steps": [{"do": "one action, with the exact place to click if it is known", "tool": "...", "check": "how to see that it worked"}], "mistakes": ["..."]}', lambda x: len(x["steps"]) >= 2 and all(s["do"] for s in x["steps"]))
    steps = [{"do": redact(str(s["do"])), "tool": str(s.get("tool") or ""), "check": str(s.get("check") or "")} for s in d["steps"][:40]] if d else [{"do": s, "tool": "", "check": ""} for s in plain[:40]]
    if len(steps) < 2:
        raise ValueError("I find no steps in that. Say what you do one after the other: \"I open ..., then I click ..., then ...\"")
    stuck = []
    for i, s in enumerate(steps, 1):
        ask = next((q for rx, q in _FOG if re.search(rx, s["do"], re.I)), "The notes don't say this. What goes here?" if "[ask]" in f"{s['do']} {s['check']}" else "")
        if ask:
            s["ask"] = ask
            stuck.append((i, ask))
        s["person"] = bool(_HUMAN.search(s["do"]))
    alone, person = [i for i, s in enumerate(steps, 1) if not s["person"] and "ask" not in s], [i for i, s in enumerate(steps, 1) if s["person"]]
    body = [f"## When to use it\n\n{(d or {}).get('when') or 'To be filled in: when does this have to be done?'}", f"## What it looks like when it is done\n\n{(d or {}).get('done') or 'To be filled in.'}", "## Steps\n"]
    for i, s in enumerate(steps, 1):
        body.append(f"{i}. {s['do']}" + (f" (in {s['tool']})" if s["tool"] and s["tool"].lower() not in s["do"].lower() and "[ask]" not in s["tool"] else "") + (f". It worked when: {s['check']}" if s["check"] else "") + (f" [Open: {s['ask']}]" if s.get("ask") else ""))
    if d and d.get("mistakes"):
        body += ["\n## Common mistakes\n"] + [f"- {x}" for x in d["mistakes"][:6]]
    body.append("\n## Who does what\n\n" + (f"A program could take over {_named(alone)}. " if alone else "") + (f"A person is needed for {_named(person)}." if person else "No step clearly needs a person."))
    out = new("metis", f"{task[:50]} guide.docx")
    documents.write("\n".join(body), f"How to: {task}", out)
    lines = [f"\"{task}\" in {plural(len(steps), 'step')}:"] + [f"{i}. {s['do']}" + (f" ({s['check']})" if s["check"] and "[ask]" not in s["check"] else "") for i, s in enumerate(steps[:15], 1)] + (["..."] if len(steps) > 15 else [])
    if stuck:
        lines += ["Read as a beginner, I would get stuck here. Answer these and I write it again:"] + [f"- Step {i}: {q}" for i, q in stuck[:8]]
    lines.append((f"A program could take over {_named(alone)}" if alone else "I see no step for a program") + (f"; {_named(person)} {'needs' if len(person) == 1 else 'need'} a person." if person else "."))
    lines.append(f"The guide is in {out}. Passwords and contact details are taken out." + ("" if d else " Without my language model I only sorted your own words, so \"when\" and \"done\" are left open."))
    return "\n".join(lines), {"file": str(out), "steps": steps, "questions": [q for _, q in stuck], "program": alone, "person": person}
