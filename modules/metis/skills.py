"""
modules/metis/skills.py

Metis's deeper editing: a structural review of a whole document, and what really changed between two drafts. Both read
the file themselves and quote it; neither changes it, and neither needs a language model.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from pathlib import Path
from typing import Any

from core.skills import Skills, listed, plural

SKILLS = Skills("metis")
_FILE = r"\S.*?\.(?:docx|txt|md|tex)"
_PASSIVE = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?(?:\w{3,}ed|shown|given|made|taken|found|done|seen|known|used|built|held|kept|written|drawn|chosen)\b", re.I)
_HEDGE = re.compile(r"\b(?:perhaps|maybe|somewhat|quite|rather|fairly|arguably|it seems|it appears|might possibly|sort of|kind of|in some sense|to some extent)\b", re.I)
_BOLD = re.compile(r"\b(?:clearly|obviously|it is well known|undoubtedly|of course|everyone knows|it is evident|always|never|proves?|significant(?:ly)?|most (?:researchers|studies)|studies (?:show|have shown)|research (?:shows|has shown))\b", re.I)
_CITED = re.compile(r"\[[\d,\s\u2013-]+\]|\([A-Z][\w-]+(?: et al\.?| and [A-Z][\w-]+| & [A-Z][\w-]+)?,? \d{4}|\\cite")
_COMMON = set("the a an of to in and or for on with as by is are was were be been it its this that these those from at which can has have had not we our they their there also than then such into between more".split())


def _read(me: Any, name: str) -> tuple[list, Path]:
    """The paragraphs of a file.

    Args:
        me (Any): Metis.
        name (str): Words with its path or name.

    Returns:
        tuple[list, Path]: Paragraphs and the path.

    Raises:
        ValueError: If there is no such file.
    """
    from modules.metis import document as doc
    path = doc.find_path(name) or me._find_doc_by_name(name)
    if path is None or path.suffix.lower() not in (".docx", ".txt", ".md", ".tex"):
        raise ValueError(f"I can't find \"{name}\". Give the full path of a .docx, .md, .tex or .txt file")
    paras = [p for p in doc.read_paragraphs(path) if p.text.strip()]
    if path.suffix.lower() in (".txt", ".md"):            # line breaks inside a paragraph aren't sentences
        for p in paras:
            p.text = " ".join(p.text.split()) if p.kind == "body" else p.text
    return paras, path


def _sentences(text: str) -> list[str]:
    """Split text into sentences.

    Args:
        text (str): Your text.

    Returns:
        list[str]: The parts.
    """
    from modules.metis.analysis import split_sentences
    return [s.strip() for s in split_sentences(text) if len(s.split()) > 2]


def _short(s: str, n: int = 90) -> str:
    """Cut a quote.

    Args:
        s (str): The text.
        n (int): Most characters. Defaults to ``90``.

    Returns:
        str: The quote.
    """
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def repeated(sentences: list[str], least: int = 3) -> list[tuple[str, int]]:
    """Phrases of four words or more that come back again and again.

    Args:
        sentences (list[str]): The text.
        least (int): Fewest times. Defaults to ``3``.

    Returns:
        list[tuple[str, int]]: Phrase and count, most striking first; parts of a longer phrase are left out.
    """
    seen: Counter = Counter()
    for s in sentences:
        w = re.findall(r"[a-z][a-z'-]*", s.lower())
        for n in (4, 5, 6, 7):
            for i in range(len(w) - n + 1):
                g = w[i:i + n]
                if sum(x not in _COMMON for x in g) >= 2:
                    seen[" ".join(g)] += 1
    out: list[tuple[str, int]] = []
    for g, c in sorted(((g, c) for g, c in seen.items() if c >= least), key=lambda x: (-len(x[0].split()) * x[1], x[0])):
        runs = {" ".join(g.split()[i:i + 3]) for i in range(len(g.split()) - 2)}
        if not any(r in o for o, _ in out for r in runs):  # a window of a phrase already listed
            out.append((g, c))
    return out[:6]


def references(paras: list) -> dict[str, list[str]]:
    """Figures and tables that are never mentioned, or mentioned but missing.

    Args:
        paras (list): The paragraphs.

    Returns:
        dict[str, list[str]]: ``unmentioned`` and ``missing``.
    """
    label = re.compile(r"\b(fig(?:ure)?|table|eq(?:uation)?)s?\.?\s*\(?(\d+(?:[.-]\d+)*)\)?", re.I)
    kind = lambda w: {"f": "Figure", "t": "Table", "e": "Equation"}[w[0].lower()]     # noqa: E731
    made, used = {}, Counter()
    for p in paras:
        t = p.text.strip()
        head = label.match(t)
        caption = bool(head) and head[1][0].lower() != "e" and (p.kind == "heading" or bool(re.match(r"\s*[:.\u2013-]|\s+[A-Z]", t[head.end():])) and len(t.split()) < 45 and not re.match(r"\s*(?:shows?|gives?|lists?|presents?|is|are|compares?|illustrates?)\b", t[head.end():], re.I))
        if caption:
            made[f"{kind(head[1])} {head[2]}"] = t
        for m in label.finditer(t[head.end():] if caption else t):
            used[f"{kind(m[1])} {m[2]}"] += 1
    order = lambda x: (x.split()[0], [int(n) for n in re.findall(r"\d+", x)])          # noqa: E731
    return {"unmentioned": sorted((k for k in made if not used[k]), key=order), "missing": sorted((k for k in used if k not in made and not k.startswith("Equation")), key=order) if made else []}


@SKILLS.add("metis_deep_review", rf"(?:do (?:a |an )?|give me (?:a |an )?)?(?:deep|full|structural|thorough|complete) (?:review|edit|critique) (?:of|on|for) (?:my |the )?(?P<f>{_FILE})", rf"(?:review|critique) the structure of (?:my |the )?(?P<f2>{_FILE})")
def deep_review(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Structure, repetition, rhythm, unsupported claims, figures and numbers across a whole document.

    Say, for example: "do a deep review of thesis.docx".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``f``, the file.

    Returns:
        tuple[str, dict]: What to work on, most important first.
    """
    paras, path = _read(me, m.get("f") or m.get("f2") or text)
    body = [p for p in paras if p.kind == "body"]
    sents = [(s, i) for i, p in enumerate(body) for s in _sentences(p.text)]
    words = sum(len(p.text.split()) for p in body)
    if words < 150:
        raise ValueError(f"{path.name} has only {plural(words, 'word')} of running text, too little for a structural review. \"Polish this paragraph\" suits short pieces")
    issues: list[tuple[int, str]] = []
    # sections and their sizes
    parts: list[list] = [["(before the first heading)", 0]]
    for p in paras:
        if p.kind == "heading" and not re.match(r"(?:fig|table)", p.text.strip(), re.I):
            parts.append([_short(re.sub(r"^#+\s*|\\\w+\{|\}", "", p.text.strip()), 50), 0])
        elif p.kind == "body":
            parts[-1][1] += len(p.text.split())
    sized = [(n, c) for n, c in parts if c]
    if len(sized) >= 4:
        big = max(sized, key=lambda x: x[1])
        if big[1] > 0.45 * words:
            issues.append((3, f"\"{big[0]}\" holds {big[1] / words:.0%} of the text. Splitting it would help the reader find their way."))
        thin = [n for n, c in sized if c < 60 and n != "(before the first heading)" and n.lower() != "abstract"]
        if thin:
            issues.append((2, f"Sections with hardly any text: {listed(thin[:4])}. Fill them or merge them."))
    elif words > 1200 and len(sized) < 3:
        issues.append((3, f"{words:,} words with {plural(max(0, len(sized) - 1), 'heading')}. Headings would show the argument."))
    # figures, tables
    refs = references(paras)
    if refs["unmentioned"]:
        issues.append((4, f"Never mentioned in the text: {listed(refs['unmentioned'][:6])}."))
    if refs["missing"]:
        issues.append((4, f"Mentioned, but I see no caption: {listed(refs['missing'][:6])}."))
    # numbers in the abstract that the body doesn't have
    first = next((i for i, p in enumerate(paras) if re.match(r"\W*abstract\b", p.text.strip(), re.I)), None)
    if first is not None:
        top = paras[first].text if len(paras[first].text.split()) > 20 else " ".join(p.text for p in paras[first + 1:first + 3] if p.kind == "body")
        rest = " ".join(p.text for p in paras[first + 3:])
        lone = [x for x in dict.fromkeys(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?=\s*(?:%|[a-zA-Z\u00b5\u00b0]))", top)) if not re.search(rf"(?<![\d.]){re.escape(x)}(?![\d.]*\d)", rest)]
        if lone:
            issues.append((5, f"The abstract gives {listed(lone[:5])}, which I can't find in the rest. Check that the results say the same."))
    bold = [(s, x) for s, _ in sents if (x := _BOLD.search(s)) and not _CITED.search(s)]
    if bold:
        issues.append((3, f"{plural(len(bold), 'strong claim')} without a source, such as \"{_short(bold[0][0])}\" (\"{bold[0][1][0]}\")."))
    rep = repeated([s for s, _ in sents])
    if rep:
        issues.append((2, "Phrases that keep coming back: " + listed([f"\"{g}\" ({c} times)" for g, c in rep[:4]]) + "."))
    # rhythm
    size = [len(s.split()) for s, _ in sents]
    long = [s for s, _ in sents if len(s.split()) > 38]
    if long:
        issues.append((3 if len(long) > 0.08 * len(sents) else 1, f"{plural(len(long), 'sentence')} over 38 words. The longest has {max(size)}: \"{_short(max(long, key=lambda s: len(s.split())))}\""))
    starts = [re.findall(r"[A-Za-z']+", s)[0].lower() if re.findall(r"[A-Za-z']+", s) else "" for s, _ in sents]
    run = next((i for i in range(len(starts) - 2) if starts[i] and starts[i] == starts[i + 1] == starts[i + 2] and sents[i][1] == sents[i + 2][1]), None)
    if run is not None:
        issues.append((1, f"Three sentences in a row begin with \"{starts[run].capitalize()}\": \"{_short(sents[run][0], 60)}\""))
    passive = sum(bool(_PASSIVE.search(s)) for s, _ in sents) / len(sents)
    if passive > 0.45:
        issues.append((1, f"{passive:.0%} of sentences are passive. That suits a methods section, less the introduction and discussion."))
    hedges = sum(len(_HEDGE.findall(s)) for s, _ in sents)
    if hedges > len(sents) / 25 + 1:
        issues.append((1, f"{plural(hedges, 'hedge')} such as \"{next(h[0] for s, _ in sents if (h := _HEDGE.search(s)))}\". Say it, or drop it."))
    huge = [p for p in body if len(p.text.split()) > 230]
    if huge:
        issues.append((2, f"{plural(len(huge), 'paragraph')} over 230 words, starting \"{_short(huge[0].text, 60)}\""))
    issues.sort(key=lambda x: -x[0])
    lines = [f"{path.name}: {words:,} words, {plural(len(sents), 'sentence')} averaging {sum(size) / len(size):.0f} words, {plural(sum(p.kind == 'heading' for p in paras), 'heading')}."]
    lines += [f"{i}. {t}" for i, (_, t) in enumerate(issues[:9], 1)] or ["I found nothing structural to fix. \"Proofread\" with the file name checks spelling and grammar."]
    if issues:
        lines.append("Start at the top. I checked form, not whether the content is right.")
    return "\n".join(lines), {"words": words, "issues": [t for _, t in issues], "sections": sized, **refs}


@SKILLS.add("metis_compare_drafts", rf"(?:compare|what changed between) (?:my |the )?(?:drafts? )?(?P<a>{_FILE}) (?:with|and|to) (?:my |the )?(?P<b>{_FILE})")
def compare_drafts(me: Any, text: str, m: dict) -> tuple[str, dict]:
    """Paragraphs added, removed, moved and rewritten between two drafts, and changed figures.

    Say, for example: "compare chapter3_old.docx with chapter3.docx".

    Args:
        me (Any): Metis.
        text (str): The request.
        m (dict): ``a``, the old file, and ``b``, the new one.

    Returns:
        tuple[str, dict]: The changes.
    """
    if not m.get("a") or not m.get("b"):
        raise ValueError("Name both files: \"compare chapter3_old.docx with chapter3.docx\"")
    (pa, fa), (pb, fb) = _read(me, m["a"]), _read(me, m["b"])
    a, b = ([p.text.strip() for p in x if p.kind in ("body", "heading")] for x in (pa, pb))
    same = {t: i for i, t in enumerate(a)}
    left_a = [i for i, t in enumerate(a) if t not in set(b)]
    left_b = [j for j, t in enumerate(b) if t not in same]
    pairs = sorted(((difflib.SequenceMatcher(None, a[i].split(), b[j].split(), autojunk=False).ratio(), i, j) for i in left_a for j in left_b), reverse=True)
    edited, ua, ub = [], set(), set()
    for r, i, j in pairs:
        if r >= 0.4 and i not in ua and j not in ub:
            edited.append((r, i, j))
            ua.add(i)
            ub.add(j)
    gone, new = [a[i] for i in left_a if i not in ua], [b[j] for j in left_b if j not in ub]
    kept = [same[t] for t in b if t in same]
    # What must move is everything outside the longest run that kept its order.
    best: list[list[int]] = []
    for x in kept:
        prev = max((s for s in best if s[-1] < x), key=len, default=[])
        best.append([*prev, x])
    moved = [a[i] for i in kept if i not in set(max(best, key=len, default=[]))]
    num = re.compile(r"(?<![\w.])\d+(?:\.\d+)?\s*(?:%|[a-zA-Z\u00b5\u00b0]\S{0,6})?")
    figures = []
    for _, i, j in sorted(edited, key=lambda e: e[2]):
        x, y = a[i].split(), b[j].split()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
            p, q = " ".join(x[i1:i2]), " ".join(y[j1:j2])
            if op == "replace" and num.search(p) and num.search(q) and i2 - i1 <= 4 and j2 - j1 <= 4:
                figures.append((p, q, _short(" ".join(y[max(0, j1 - 4):j2 + 3]), 60)))
    wa, wb = sum(len(t.split()) for t in a), sum(len(t.split()) for t in b)
    lines = [f"{fa.name} to {fb.name}: {wa:,} to {wb:,} words. {plural(len(new), 'paragraph')} added, {len(gone)} removed, {len(edited)} rewritten, {len(moved)} moved, {len(kept) - len(moved)} untouched."]
    if figures:
        lines.append("Figures that changed (check these):")
        lines += [f"- {p} became {q}, in \"{ctx}\"" for p, q, ctx in figures[:8]]
    for head, rows in (("Added:", new), ("Removed:", gone), ("Moved:", moved)):
        if rows:
            lines += [head] + [f"- \"{_short(t)}\"" for t in rows[:4]] + ([f"- and {len(rows) - 4} more"] if len(rows) > 4 else [])
    if edited:
        lines.append("Most rewritten:")
        lines += [f"- \"{_short(a[i], 70)}\" became \"{_short(b[j], 70)}\"" for r, i, j in sorted(edited)[:3]]
    return "\n".join(lines), {"added": new, "removed": gone, "moved": moved, "rewritten": len(edited), "figures": [f[:2] for f in figures]}


from modules.metis import office_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(office_skills.SKILLS.items)

from modules.metis import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.metis import muse_skills  # noqa: E402

SKILLS.items.update(muse_skills.SKILLS.items)

from modules.metis import tutor_skills  # noqa: E402

SKILLS.items.update(tutor_skills.SKILLS.items)

from modules.metis import listen_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(listen_skills.SKILLS.items)
