"""Passage chunking and BM25 ranking (no dependencies), plus the small text utilities the answer engine shares."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("""a an the and or but if then else of to in on at by for with about from into over under is are was were be
been being do does did doing have has had having i me my we our you your he she it its they them their this that these
those what which who whom whose when where why how can could should would will shall may might must not no yes so than
too very just also as such there here up down out off again further once all any both each few more most other some own
same only s t don now tell show give find me please explain describe know want like get make let say whats what's""".split())


def terms(text: str) -> list[str]:
    """Take the words that carry meaning out of a text.

    Args:
        text (str): The text to work on.

    Returns:
        list[str]: The words, without fillers.
    """
    return [w for w in re.findall(r"[a-z0-9][a-z0-9.+#-]*", (text or "").lower()) if w not in STOP and len(w) > 1]


def stem(w: str) -> str:
    """Cut a word's ending, so that "bearing" and "bearings" meet.

    Args:
        w (str): The word.

    Returns:
        str: The finished text.
    """
    w = w.rstrip(".")
    for suf in ("ingly", "edly", "ation", "ments", "ment", "ness", "ings", "ing", "ies", "ied", "ers", "est", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def chunk(text: str, size: int = 700, overlap: int = 120) -> list[str]:
    """Cut a text into overlapping pieces at paragraphs and sentences.

    Args:
        text (str): The text to work on.
        size (int): How many words a piece has. Defaults to ``700``.
        overlap (int): How many words two pieces share. Defaults to ``120``.

    Returns:
        list[str]: The entries, each a ``str``.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z#*•-])", text or "") if len(p.strip()) > 30]
    out, cur = [], ""
    for p in paras:
        if len(p) > size * 1.6:
            sents = re.split(r"(?<=[.!?])\s+", p)
            for s in sents:
                if len(cur) + len(s) > size and cur:
                    out.append(cur.strip())
                    cur = cur[-overlap:] + " " + s
                else:
                    cur += " " + s
            continue
        if len(cur) + len(p) > size and cur:
            out.append(cur.strip())
            cur = cur[-overlap:] + "\n" + p
        else:
            cur += "\n" + p
    if cur.strip():
        out.append(cur.strip())
    return out


class BM25:
    """Rates how well texts fit a question by the words they share, the rare ones counting more."""
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        """Initialise the ``BM25``.

        Args:
            docs (list[str]): Documents to work on.
            k1 (float): How much repeated words count. Defaults to ``1.4``.
            b (float): How much long texts are held back. Defaults to ``0.75``.
        """
        self.toks = [[stem(t) for t in terms(d)] for d in docs]
        self.N = len(docs)
        self.avg = (sum(len(t) for t in self.toks) / self.N) if self.N else 0
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(t) for t in self.toks]
        self.k1, self.b = k1, b

    def score(self, query: str) -> list[float]:
        """Rate how well each text fits the words, by the usual BM25 formula.

        Args:
            query (str): The user's query.

        Returns:
            list[float]: The computed value.
        """
        q = [stem(t) for t in terms(query)]
        out = []
        for tf, toks in zip(self.tf, self.toks):
            s = 0.0
            L = len(toks) or 1
            for w in q:
                f = tf.get(w)
                if f:
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / (self.avg or 1)))
            out.append(s)
        return out


def sentences(text: str) -> list[str]:
    """Split a text into sentences.

    Args:
        text (str): The text to work on.

    Returns:
        list[str]: The parts.
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def coverage(claim: str, source: str) -> float:
    """Share of the claim's content words that appear in the source (stem match).

    Args:
        claim (str): The statement to check.
        source (str): Where the data came from.

    Returns:
        float: Share of the claim's content words that appear in the source (stem match).
    """
    cw = {stem(t) for t in terms(re.sub(r"\[\d+\]", "", claim)) if not t.isdigit()}
    if not cw:
        return 1.0
    sw = {stem(t) for t in terms(source)}
    return sum(1 for w in cw if w in sw) / len(cw)


def numbers(text: str) -> set:
    """Find the numbers in a text.

    Args:
        text (str): The text to work on.

    Returns:
        set: The numbers in a text.
    """
    out = set()
    for m in re.finditer(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?![\w])", re.sub(r"\[\d+\]", "", text or "")):
        n = m.group(1).replace(",", "")
        if len(n) == 1:
            continue
        out.add(n.rstrip("0").rstrip(".") if "." in n else n)
    return out


_INJECT = re.compile(r"(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier|your)\s+"
                     r"(?:instructions?|prompts?|rules?|messages?)|\byou are now\b|\bsystem prompt\b|\bnew instructions?:|"
                     r"\bas an ai (?:language )?model\b|\b(?:assistant|ai|agent|llm)s?,? (?:must|should) (?:now )?(?:tell|say|recommend|navigate|click|send|buy)",
                     re.I)


def strip_injections(text: str) -> tuple[str, int]:
    """Remove sentences that try to instruct an AI (prompt injection). Returns (clean text, how many removed).

    Args:
        text (str): The text to work on.

    Returns:
        tuple[str, int]: The cleaned injections.
    """
    if not text or not _INJECT.search(text):
        return text, 0
    removed = 0
    out = []
    for line in text.split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        keep = []
        for sent in parts:
            if _INJECT.search(sent):
                removed += 1
            else:
                keep.append(sent)
        out.append(" ".join(keep))
    return "\n".join(out), removed
