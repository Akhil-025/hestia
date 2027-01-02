"""
modules/orpheus/skills.py

Orpheus's deeper craft tools: the metre of your verse, rhymes by sound, and the shape of a story from scene to scene.
Sounds come from the CMU Pronouncing Dictionary when the small ``pronouncing`` package is installed; without it,
stresses are estimated from spelling.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from core.skills import Skills, listed, plural

SKILLS = Skills("orpheus")
_WEAK = set("a an the of to in on at by for from with and or but nor as if than that is was are were be been am do does did has have had will would shall should can could may might must i you he she it we they me him her us them my your his its our their this so".split())
_FEET = {"iambic": "01", "trochaic": "10", "anapaestic": "001", "dactylic": "100"}
_COUNT = {1: "monometer", 2: "dimeter", 3: "trimeter", 4: "tetrameter", 5: "pentameter", 6: "hexameter", 7: "heptameter", 8: "octameter"}
_TENSE = set("""blood dead death die dying kill killed murder gun knife scream screamed fight fought war enemy danger afraid fear terror panic run ran chase chased hide hid trap trapped fire burning explosion crash broke broken shatter fall falling
wound pain hurt attack attacked threat threatened lost alone dark darkness storm shout shouted cry cried betray betrayed lie lied secret accuse angry rage furious hate desperate suddenly never too late grave blade strike struck shook trembling poison escape""".split())


def _dictionary() -> Optional[Any]:
    """The pronouncing dictionary.

    Returns:
        Optional[Any]: The package, or None when it isn't installed.
    """
    try:
        import pronouncing
        return pronouncing
    except ImportError:
        return None


def stresses(word: str) -> list[str]:
    """The ways a word can be stressed; "x" is a syllable that can go either way.

    Args:
        word (str): The word.

    Returns:
        list[str]: Patterns such as "10" for "table".
    """
    from modules.orpheus.craft import count_syllables
    w = re.sub(r"[^a-z']", "", word.lower())
    if not w:
        return []
    d = _dictionary()
    found = list(dict.fromkeys(d.stresses(p) for p in d.phones_for_word(w))) if d else []
    if found:
        out = []
        for s in found:
            s = s.replace("2", "x")
            out.append(("x" if w in _WEAK else "1") if len(s) == 1 else s)
        return list(dict.fromkeys(out))
    n = count_syllables(w)
    if n == 1:
        return ["x" if w in _WEAK else "1"]
    back = re.search(r"(?:tion|sion|ic|ical|ity|ious|ial|ian|ify)$", w)
    at = max(0, n - {"ical": 3, "ity": 3, "ify": 3}.get(back[0], 2)) if back else 1 if n == 2 and re.match(r"(?:a|be|de|re|un|en|ex|con|for|with|pro)[^aeiou]", w) and not w.endswith(("er", "y", "le")) else 0
    return ["".join("1" if i == at else "x" if abs(i - at) == 2 else "0" for i in range(n))]


def scan(line: str) -> list[str]:
    """Every likely stress pattern of a line.

    Args:
        line (str): The line of the song.

    Returns:
        list[str]: Patterns.
    """
    out = [""]
    for w in re.findall(r"[A-Za-z']+", line):
        out = list(dict.fromkeys(a + b for a in out for b in (stresses(w) or [""])))[:64]
    return out


def fit(pattern: str, foot: str) -> tuple[float, int]:
    """How well a line keeps a metre.

    Args:
        pattern (str): Its stresses.
        foot (str): The foot, such as "01".

    Returns:
        tuple[float, int]: From 0 to 1, and the number of feet. A stress in the first foot may be turned round, and one extra
        weak syllable at the end is fine, as poets do.
    """
    n = round(len(pattern) / len(foot))
    if not n:
        return 0.0, 0
    best = 0.0
    for want in (foot * n, foot * n + "0", (foot * n)[:-1] if foot[-1] == "0" else foot * n, ("10" + (foot * n)[2:]) if foot == "01" else foot * n):
        if len(want) != len(pattern):
            continue
        ok = sum(1.0 if a == b else 0.85 if a == "x" else 0.35 if len(foot) == 2 and a == "1" and b == "0" else 0.0 for a, b in zip(pattern, want))
        best = max(best, ok / len(want) - (0.04 if want.startswith("10") and foot == "01" else 0))
    return best, n


@SKILLS.add("orpheus_scan_meter", r"(?:scan|check|analy[sz]e|what is) the (?:met(?:re|er)|rhythm|scansion) (?:of|in) (?:this|my (?:last |latest )?(?:poem|verse|lyrics|song|lines?))(?:\s*[:,]?\s*(?P<t>.+))?")
def scan_meter(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """The metre of a poem, line by line, and where it stumbles.

    Say, for example: "scan the metre of my last poem".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``t``, the verse; your latest poem when empty.

    Returns:
        tuple[str, dict]: The reading.
    """
    raw = text.split(":", 1)[1] if ":" in text and m.get("t") else m.get("t") or ""
    if not raw.strip():
        last = next(iter(orp.db.get_recent("poem", 1) or orp.db.get_recent("lyrics", 1)), None)
        if last is None:
            raise ValueError("Give me the lines: \"scan the metre of this: Shall I compare thee to a summer's day?\"")
        raw = last["content"]
    lines = [x.strip() for x in re.split(r"\n|\s/\s", raw) if re.search(r"[A-Za-z]{2}", x)][:60]
    if not lines:
        raise ValueError("Those lines have no words I can scan")
    total = {f: 0.0 for f in _FEET}
    reads = []
    for line in lines:
        opts = scan(line)
        row = {f: max((fit(p, pat) + (p,) for p in opts), key=lambda r: r[0]) for f, pat in _FEET.items()}
        reads.append((line, opts, row))
        for f in total:
            total[f] += row[f][0] / len(lines)
    name = max(total, key=lambda f: total[f])
    feet = Counter(r[name][1] for _, _, r in reads)
    usual, share = feet.most_common(1)[0]
    out, marks = [], []
    for line, opts, row in reads:
        score, n, p = row[name]
        bad = score < 0.78 or n != usual and share >= 0.6 * len(lines)
        marks.append({"line": line, "pattern": p, "fit": round(score, 2), "feet": n})
        out.append(f"{p.replace('1', '/').replace('0', '-').replace('x', '~')}   {line}" + (f"   <- {'reads unevenly here' if score < 0.78 else f'{n} feet instead of {usual}'}" if bad else ""))
    clear = total[name] >= 0.78
    head = f"Mostly {name} {_COUNT.get(usual, f'with {usual} feet')}." if clear and share >= 0.6 * len(lines) else f"Mostly {name}, with lines of different length." if clear else "No regular metre, so this reads as free verse."
    off = sum("<-" in x for x in out)
    if clear and off:
        head += f" {plural(off, 'line')} of {len(lines)} step{'s' if off == 1 else ''} out."
    note = "/ is stressed, - unstressed, ~ can be either." + ("" if _dictionary() else " I estimated the stresses from spelling; \"pip install pronouncing\" makes this much more exact.")
    return "\n".join([head, *out, note]), {"metre": name if clear else "", "feet": usual, "lines": marks}


@SKILLS.add("orpheus_find_rhymes", r"(?:find |give me |what are )?(?:some )?(?:rhymes for|words that rhyme with|words rhyming with) (?P<w>[A-Za-z' -]+)", r"what rhymes with (?P<w2>[A-Za-z' -]+)")
def find_rhymes(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """Rhymes by sound, near rhymes, and which of them you have already used.

    Say, for example: "what rhymes with ocean".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``w``, the word.

    Returns:
        tuple[str, dict]: The rhymes by number of syllables.
    """
    word = (m.get("w") or m.get("w2") or "").strip().lower().split()[-1:]
    if not word:
        raise ValueError("Which word? For example \"rhymes for ocean\"")
    d = _dictionary()
    if d is None:
        raise ValueError("Rhymes need a small free package: pip install pronouncing")
    w = word[0].strip("'")
    phones = d.phones_for_word(w)
    if not phones:
        raise ValueError(f"\"{w}\" isn't in the pronouncing dictionary. Try a word that sounds the same")
    from collections import defaultdict
    own = Counter(x for c in orp.db.get_all(200) for x in re.findall(r"[a-z']+", str(c.get("content") or "").lower()))
    common = _common_words()
    by: dict[int, list[str]] = defaultdict(list)
    for r in dict.fromkeys(d.rhymes(w)):
        if re.fullmatch(r"[a-z]+", r) and r in common:
            by[d.syllable_count(d.phones_for_word(r)[0])].append(r)
    # Near rhymes: the same stressed vowel with another ending.
    tail = d.rhyming_part(phones[0]).split()
    vowels = [p for p in tail if p[-1].isdigit()]
    near = []
    for r in common:
        ph = d.phones_for_word(r)
        if ph and r != w and r not in {x for v in by.values() for x in v}:
            t = d.rhyming_part(ph[0]).split()
            if [p[:2] for p in t if p[-1].isdigit()] == [p[:2] for p in vowels] and len(t) == len(tail) and t[-1][0] == tail[-1][0] and t != tail:
                near.append(r)
    if not by and not near:
        raise ValueError(f"I know no everyday word that rhymes with {w}. Turn the line round so that it ends on another word")
    lines = [f"Rhymes for {w}:"] + [f"- {plural(n, 'syllable')}: {', '.join(sorted(v, key=lambda x: (own[x] > 0, len(x)))[:18])}" for n, v in sorted(by.items())]
    if near:
        lines.append(f"- near rhymes: {', '.join(sorted(near, key=len)[:14])}")
    used = [x for v in by.values() for x in v if own[x]]
    if used:
        lines.append(f"Already in your own writing: {listed(used[:6])}.")
    return "\n".join(lines), {"rhymes": {k: v for k, v in by.items()}, "near": near}


@lru_cache(maxsize=1)
def _common_words() -> frozenset[str]:
    """Everyday words, so that rhymes aren't surnames.

    Returns:
        frozenset[str]: The words in ``words.txt``.
    """
    rows = (Path(__file__).parent / "words.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(w for r in rows if not r.startswith("#") for w in r.split())


@SKILLS.add("orpheus_story_arc", r"(?:analy[sz]e|show|check|chart) the (?:arc|shape|pacing|structure|tension) (?:of|in) (?:this story\s*:\s*(?P<t>.+)|(?:my |the )?(?P<f>\S.*?\.(?:docx|txt|md))|my (?:last |latest )?story)")
def story_arc(orp: Any, text: str, m: dict) -> tuple[str, dict]:
    """How tension, pace, dialogue and characters run through a story.

    Say, for example: "check the pacing of my last story".

    Args:
        orp (Any): Orpheus.
        text (str): The request.
        m (dict): ``t``, the story, or ``f``, a file; your latest story when empty.

    Returns:
        tuple[str, dict]: The shape and what stands out.
    """
    if m.get("f"):
        p = Path(m["f"].strip("\"' ")).expanduser()
        if not p.is_file():
            raise ValueError(f"I can't find {m['f']}. Give its full path")
        if p.suffix.lower() == ".docx":
            import docx
            body = "\n\n".join(x.text for x in docx.Document(str(p)).paragraphs)
        else:
            body = p.read_text(encoding="utf-8", errors="replace")
    elif m.get("t"):
        body = text.split(":", 1)[1]
    else:
        last = next(iter(orp.db.get_recent("story", 1)), None)
        if last is None:
            raise ValueError("You have no saved story. Give me a file: \"check the pacing of my C:/stories/ash.docx\"")
        body = last["content"]
    words = body.split()
    if len(words) < 400:
        raise ValueError(f"That is {len(words)} words. I need at least 400 to see a shape")
    scenes = [s for s in re.split(r"\n\s*(?:\*\s*\*\s*\*|#{1,3} .*|-{3,}|Chapter \w+.*)\s*\n", body) if len(s.split()) > 60]
    if len(scenes) < 4:                                    # no scene breaks: ten equal stretches, cut at sentences
        sents, n = re.split(r"(?<=[.!?\"\u201d])\s+", body), min(10, max(5, len(words) // 250))
        size, scenes, now = len(words) / n, [], []
        for s in sents:
            now.append(s)
            if sum(len(x.split()) for x in now) >= size:
                scenes.append(" ".join(now))
                now = []
        if now:
            scenes[-1:] = [" ".join([scenes[-1], *now])] if scenes and len(" ".join(now).split()) < size / 2 else [*scenes[-1:], " ".join(now)]
    cap = Counter(w for s in re.split(r"[.!?\"\u201c\u201d]\s*", body) for w in re.findall(r"(?<=\s)[A-Z][a-z]{2,}", s))
    cast = [n for n, c in cap.most_common(12) if c >= max(3, len(words) / 1200) and n.lower() not in _WEAK and body.count(n.lower() + " ") < c][:6]
    rows = []
    for s in scenes:
        ws = re.findall(r"[a-z']+", s.lower())
        sent = [x for x in re.split(r"[.!?]+", s) if x.split()]
        talk = sum(len(x.split()) for x in re.findall(r"[\"\u201c]([^\"\u201d]+)[\"\u201d]", s)) / max(1, len(ws))
        pace = len(ws) / max(1, len(sent))
        rows.append({"words": len(ws), "talk": talk, "pace": pace, "raw": 1000 * sum(w in _TENSE for w in ws) / len(ws) + 60 / max(6.0, pace) + 4 * s.count("!") * 100 / len(ws), "who": [c for c in cast if re.search(rf"\b{c}\b", s)]})
    top = max(r["raw"] for r in rows) or 1
    lines = [f"{len(words):,} words in {plural(len(rows), 'scene' if len(scenes) != 10 else 'stretch')}:" if len(rows) != 10 else f"{len(words):,} words in 10 stretches:"]
    for i, r in enumerate(rows, 1):
        r["tension"] = r["raw"] / top
        lines.append(f"{i:>2}. {'#' * max(1, round(12 * r['tension'])):<12} {r['words']} words, {r['talk']:.0%} speech" + (f", {listed(r['who'][:4])}" if r["who"] else ""))
    t, notes = [r["tension"] for r in rows], []
    peak = t.index(max(t)) / (len(t) - 1)
    notes.append(f"Tension peaks {'early, at' if peak < 0.5 else 'near the end, at' if peak >= 0.7 else 'past the middle, at'} part {t.index(max(t)) + 1} of {len(t)}." + (" What comes after it has to earn its place." if peak < 0.5 else ""))
    mid = t[len(t) // 3: max(len(t) // 3 + 1, 2 * len(t) // 3)]
    if sum(mid) / len(mid) < 0.65 * (sum(t) / len(t)):
        notes.append("The middle sags. A setback or a discovery there would carry the reader over.")
    if max(t) - min(t) < 0.25:
        notes.append("The level hardly changes. Quiet scenes make loud ones louder.")
    for c in cast:
        seen = [i for i, r in enumerate(rows) if c in r["who"]]
        gap = max((b - a for a, b in zip(seen, seen[1:])), default=0)
        if gap > max(3, len(rows) // 3):
            notes.append(f"{c} disappears for {gap - 1} parts in between.")
        elif seen and seen[-1] < len(rows) // 2 and len(seen) > 1:
            notes.append(f"{c} isn't seen again after part {seen[-1] + 1}.")
    if any(r["talk"] > 0.75 for r in rows):
        notes.append(f"Part {next(i for i, r in enumerate(rows, 1) if r['talk'] > 0.75)} is nearly all speech; a little action would place it.")
    notes.append("Tension is read from words, sentence length and exclamations, so quiet dread won't show.")
    return "\n".join(lines + notes), {"parts": [{k: v for k, v in r.items() if k != "raw"} for r in rows], "cast": cast}

from modules.orpheus import studio_skills  # noqa: E402  (it uses the frame above)

SKILLS.items.update(studio_skills.SKILLS.items)

from modules.orpheus import content_skills  # noqa: E402  (before the forge, whose phrases are wider)

SKILLS.items.update(content_skills.SKILLS.items)

from modules.orpheus import forge_skills  # noqa: E402  (last, because it takes whatever names a kind of file)

SKILLS.items.update(forge_skills.SKILLS.items)
