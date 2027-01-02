"""
modules/athena/skills.py

Athena's deeper abilities: checking a claim against your own documents sentence by sentence, and mapping what your
library is about. Both work without a language model, and everything they say can be looked up on the named page.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Optional

import numpy as np

from core.skills import Skills, listed, plural

SKILLS = Skills("athena")
_STOP = set("""a an the and or but if of in on at to for from by with as is are was were be been being it its this that these those there here we our they their he she his her you your i
which who whom whose what when where why how not no than then so such can could may might must shall should will would do does did have has had more most less least very also into over under
between about after before during through each both all any some other only own same too s t et al fig figure table eq section page chapter using used use based results result show shown shows paper study""".split())
_NOT = re.compile(r"\b(?:not|no|never|neither|nor|without|cannot|can't|don't|doesn't|didn't|isn't|aren't|wasn't|fails? to|failed to|unable|lacks?)\b", re.I)
_OPPOSITE = [("increase", "decrease"), ("increases", "decreases"), ("increased", "decreased"), ("higher", "lower"), ("improve", "worsen"), ("improves", "degrades"), ("improves", "worsens"), ("faster", "slower"),
             ("rise", "fall"), ("rises", "falls"), ("better", "worse"), ("larger", "smaller"), ("more", "less"), ("above", "below"), ("maximum", "minimum"), ("stable", "unstable"), ("possible", "impossible")]
_VALUE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*(%|percent|°\s?[CFK]|[kMGµm]?(?:W|Pa|A|V|m|g|s|N|J|Hz|bar|K|C|L|mol|h|min)(?:[/·][\w²³^-]+)*)?(?![\w.]\d)")


def _stem(w: str) -> str:
    """Cut a word to a rough stem.

    Args:
        w (str): The word.

    Returns:
        str: The finished text.
    """
    return re.sub(r"(?:ations?|ing|edly|ed|es|ly|s)$", "", w) if len(w) > 5 else w.rstrip("s")


def _terms(text: str) -> list[str]:
    """Content words, stemmed.

    Args:
        text (str): The text.

    Returns:
        list[str]: The stems.
    """
    return [_stem(w) for w in re.findall(r"[a-z][a-z-]{2,}", text.lower()) if w not in _STOP]


def _values(text: str) -> list[tuple[float, str]]:
    """Numbers with their units.

    Args:
        text (str): The text.

    Returns:
        list[tuple[float, str]]: Value and unit; citations such as [12] and bare years are left out.
    """
    out = []
    for m in _VALUE.finditer(re.sub(r"\[[\d,\s-]+\]|\(\d{4}\)", " ", text)):
        v, u = float(m[1].replace(",", "")), (m[2] or "").replace(" ", "").replace("percent", "%")
        if u or not 1900 <= v <= 2100:
            out.append((v, u))
    return out


def judge(claim: str, sentence: str, weight: dict[str, float]) -> tuple[str, float]:
    """Whether a sentence supports a claim, contradicts it, or is only about the same thing.

    Args:
        claim (str): The statement to check.
        sentence (str): A sentence from a document.
        weight (dict[str, float]): How telling each word is.

    Returns:
        tuple[str, float]: ``supports``, ``contradicts``, ``related`` or ``other``, and how closely they match (0 to 1).
    """
    a, b = set(_terms(claim)), set(_terms(sentence))
    if not a:
        return "other", 0.0
    flip = {_stem(x): _stem(y) for p in _OPPOSITE for x, y in (p, p[::-1])}
    opposed = {w for w in a - b if w in flip and flip[w] in b}
    share = sum(weight.get(w, 3.0) for w in a if w in b or w in opposed) / sum(weight.get(w, 3.0) for w in a)
    if share < 0.55:
        return "other", share
    against = bool(opposed) != (bool(_NOT.search(claim)) != bool(_NOT.search(sentence)))
    mine, theirs = _values(claim), _values(sentence)
    if mine:
        same = [(v, w) for v, u in mine for w, x in theirs if u == x]
        if any(abs(v - w) <= 0.05 * abs(v) + 1e-9 for v, w in same):
            return ("contradicts" if against else "supports"), share
        return ("contradicts", share * 0.9) if same and share >= 0.7 and not against else ("related", share)
    if share < 0.72:
        return "related", share
    return ("contradicts" if against else "supports"), share


def _sentences(text: str) -> list[str]:
    """Split a passage into sentences.

    Args:
        text (str): The passage.

    Returns:
        list[str]: The parts.
    """
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", " ".join(text.split())) if 25 <= len(s.strip()) <= 600]


@SKILLS.add("athena_verify_claim", r"(?:check|verify|test) (?:this|the) claim (?:against|in|with|from) my (?:documents|papers|library|sources)\s*[:,]?\s*(?P<claim>.+)", r"(?:check|verify|test) (?:against|in|with) my (?:documents|papers|library|sources)\s*[:,]\s*(?P<claim>.+)",
            r"do my (?:documents|papers|sources) (?:support|back up|agree) (?:the claim )?that (?P<claim>.+)", r"what evidence do i have (?:that|for the claim that) (?P<claim>.+)")
def verify(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """Look for sentences in your documents that support or contradict a claim.

    Say, for example: "check this claim against my papers: higher platinum loading raises power
    density".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): ``claim``.

    Returns:
        tuple[str, dict]: The verdict with quotes and pages.
    """
    claim = (m.get("claim") or "").strip(" \"'")
    if len(_terms(claim)) < 2:
        raise ValueError("Which claim? Say it like \"check this claim against my papers: platinum loading above 0.4 mg/cm² doesn't raise power density\"")
    found = at.search_sources(claim, 16)
    if not found:
        raise ValueError("I found nothing about that in your library")
    docs = Counter(w for f in found for w in set(_terms(f.get("text") or "")))
    weight = {w: 1 + math.log((len(found) + 1) / (n + 0.5)) for w, n in docs.items()}
    rows: dict[str, list[dict]] = {"supports": [], "contradicts": [], "related": []}
    seen = set()
    for f in found:
        for s in _sentences(f.get("text") or ""):
            kind, share = judge(claim, s, weight)
            if kind == "other" or s in seen:
                continue
            seen.add(s)
            rows[kind].append({"text": s, "file": f.get("file_name", "?"), "page": f.get("page_number") or 0, "match": round(share, 2)})
    for v in rows.values():
        v.sort(key=lambda r: -r["match"])
    yes, no = (len({r["file"] for r in rows[k]}) for k in ("supports", "contradicts"))
    verdict = ("Your documents disagree on this" if yes and no else f"Supported by {plural(yes, 'document')}" if yes else f"Contradicted by {plural(no, 'document')}" if no
               else "I found passages on the subject, but no sentence that clearly says it is so or isn't" if rows["related"] else "Nothing in your library speaks to that claim")

    def show(kind: str, head: str, n: int) -> list[str]:
        """The best sentences of one kind.

        Args:
            kind (str): ``supports``, ``contradicts`` or ``related``.
            head (str): The heading.
            n (int): Most sentences.

        Returns:
            list[str]: Lines.
        """
        out = [f"- \"{r['text'] if len(r['text']) < 280 else r['text'][:277] + '...'}\" ({r['file']}" + (f", page {r['page']}" if r["page"] else "") + ")" for r in rows[kind][:n]]
        return [head, *out] if out else []
    lines = [verdict + ".", *show("supports", "For it:", 3), *show("contradicts", "Against it:", 3)]
    if not yes and not no:
        lines += show("related", "Closest passages:", 3)
    if yes or no:
        lines.append("I compared wording and figures, so read the passages before you rely on this.")
    return "\n".join(lines), {"verdict": verdict, **rows}


def factorise(x: np.ndarray, k: int, rounds: int = 250, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Non-negative matrix factorisation: documents as mixtures of topics, topics as mixtures of words.

    Args:
        x (np.ndarray): Documents by words.
        k (int): Topics.
        rounds (int): Iterations. Defaults to ``250``.
        seed (int): Random seed. Defaults to ``0``.

    Returns:
        tuple[np.ndarray, np.ndarray]: Documents by topics and topics by words.
    """
    rng = np.random.default_rng(seed)
    # Start from actual documents that are far apart, which finds separate topics more reliably than random numbers.
    norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    pick = [int(np.argmax(np.linalg.norm(x, axis=1)))]
    while len(pick) < k:
        pick.append(int(np.argmin((norm @ norm[pick].T).max(axis=1) + 1e-6 * rng.random(len(x)))))
    h = x[pick] + 0.01 * x.mean()
    w = np.maximum(norm @ norm[pick].T, 0.01)
    for _ in range(rounds):
        h *= (w.T @ x) / np.maximum(w.T @ w @ h, 1e-12)
        w *= (x @ h.T) / np.maximum(w @ h @ h.T, 1e-12)
    return w, h


def topics(texts: dict[str, str], k: Optional[int] = None) -> list[dict]:
    """What a set of documents is about.

    Args:
        texts (dict[str, str]): Name -> text.
        k (Optional[int]): How many topics; about the square root of the number of documents when omitted. Optional.

    Returns:
        list[dict]: ``words`` and ``documents`` of each topic, largest first.
    """
    names = list(texts)
    bags = [Counter(_terms(texts[n])) for n in names]
    df = Counter(w for b in bags for w in b)
    vocab = [w for w, n in df.most_common(4000) if n >= (2 if len(names) > 5 else 1) and n <= max(2, 0.75 * len(names))]
    if len(names) < 3 or len(vocab) < 5:
        return []
    at = {w: i for i, w in enumerate(vocab)}
    x = np.zeros((len(names), len(vocab)))
    for i, b in enumerate(bags):
        for w, n in b.items():
            if w in at:
                x[i, at[w]] = (1 + math.log(n)) * math.log((1 + len(names)) / (1 + df[w]) + 1)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    k = min(k or max(2, min(8, round(math.sqrt(len(names))) + 1)), len(names) - 1)
    w, h = factorise(x, k)
    w = w * np.linalg.norm(h, axis=1)
    full = {}
    for t in texts.values():                              # show whole words, not stems
        for word in re.findall(r"[a-z][a-z-]{2,}", t.lower()):
            full.setdefault(_stem(word), Counter())[word] += 1
    out = []
    for j in range(k):
        mine = [(float(w[i, j]), names[i]) for i in range(len(names)) if int(np.argmax(w[i])) == j]
        if mine:
            out.append({"words": [full[vocab[i]].most_common(1)[0][0] for i in np.argsort(-h[j])[:6]], "documents": [n for _, n in sorted(mine, reverse=True)]})
    return sorted(out, key=lambda t: -len(t["documents"]))


@SKILLS.add("athena_topic_map", r"(?:show|give|make) me (?:a |the )?(?:topic )?map of my (?:library|documents|papers)", r"what (?:is|are) my (?:library|documents|papers) (?:mostly |mainly )?about", r"group my (?:documents|papers|library) by (?:topic|subject|theme)")
def topic_map(at: Any, text: str, m: dict) -> tuple[str, dict]:
    """The topics of your library and which documents belong to each.

    Say, for example: "what are my papers mostly about".

    Args:
        at (Any): Athena.
        text (str): The request.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The topics of your library and which documents belong to each.
    """
    from modules.athena.library import chunks_of, documents
    texts = {}
    for d in documents(at.rag)[:300]:
        body = " ".join(c.text for c in chunks_of(at.rag, d, 60))
        if len(body) > 200:
            texts[d["file_name"]] = body
    if len(texts) < 3:
        raise ValueError("I need at least three documents with text in the library to find topics")
    rows = topics(texts)
    if not rows:
        raise ValueError("Your documents share too few words for me to group them")
    lines = [f"{plural(len(texts), 'document')} in {plural(len(rows), 'topic')}:"]
    for t in rows:
        lines.append(f"- {listed(t['words'][:4])}: {listed(t['documents'][:4])}" + (f" and {len(t['documents']) - 4} more" if len(t["documents"]) > 4 else ""))
    thin = [t["words"][0] for t in rows if len(t["documents"]) == 1]
    if thin and len(rows) > 2:
        lines.append(f"Only one source each on {listed(thin)}; worth another if you write about it.")
    return "\n".join(lines), {"topics": rows}


from modules.athena import scholar_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(scholar_skills.SKILLS.items)

from modules.athena import api_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(api_skills.SKILLS.items)

from modules.athena import teach_skills  # noqa: E402

SKILLS.items.update(teach_skills.SKILLS.items)

from modules.athena import contract_skills, zotero_skills  # noqa: E402  (these files use the frame above)

SKILLS.items.update(contract_skills.SKILLS.items)
SKILLS.items.update(zotero_skills.SKILLS.items)
