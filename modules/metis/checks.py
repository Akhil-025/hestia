"""Metis' deterministic checks: technical and academic writing (units, acronyms, figure/table/equation and citation
references, numbers, style), British/American spelling, and word-level diffs of an edit. No language model: the same
text always gives the same report, and the automatic fixes only touch what a rule is sure about.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Issue:
    """Issue record."""
    kind: str
    line: int
    excerpt: str
    message: str
    fix: Optional[str] = None


def _line_of(text: str, pos: int) -> int:
    """The line number of a position.

    Args:
        text (str): The text to work on.
        pos (int): The place in the text.

    Returns:
        int: The line number of a position.
    """
    return text.count("\n", 0, pos) + 1


def _excerpt(text: str, a: int, b: int, pad: int = 25) -> str:
    """A short piece around a finding.

    Args:
        text (str): The text to work on.
        a (int): Where the part begins.
        b (int): Where the part ends.
        pad (int): How many characters to show around it. Defaults to ``25``.

    Returns:
        str: A short piece around a finding.
    """
    s, e = max(0, a - pad), min(len(text), b + pad)
    return ("…" if s else "") + text[s:e].replace("\n", " ") + ("…" if e < len(text) else "")


# ------------------------------------------------------------------ units
UNITS = ["mm", "cm", "km", "µm", "um", "nm", "m", "kg", "g", "mg", "t", "N", "kN", "MN", "Pa", "kPa", "MPa", "GPa",
         "bar", "mbar", "W", "kW", "MW", "Wh", "kWh", "MWh", "V", "kV", "mV", "A", "mA", "Ah", "mAh", "Hz", "kHz",
         "MHz", "rpm", "J", "kJ", "MJ", "K", "s", "ms", "min", "h", "L", "mL", "N·m", "Nm", "°C", "dB", "lx", "Ω",
         "mol", "cd", "Gy", "Sv"]
_UNIT_ALT = "|".join(sorted((re.escape(u) for u in UNITS), key=len, reverse=True))
_NUM = r"(?<![\w.])(\d+(?:[.,]\d+)?)"
# one-letter symbols that are also labels ("Figure 2A", "4K", "3t") are left out of the spacing rule
_SPACED_UNITS = [u for u in UNITS if u not in ("A", "K", "t", "g", "L", "V", "N", "W", "h", "s", "m")]
_NO_SPACE = re.compile(_NUM + "(" + "|".join(sorted((re.escape(u) for u in _SPACED_UNITS), key=len, reverse=True))
                       + r")(?![\w/²³])")
# wrong-case or informal unit spellings right after a number -> the SI symbol
_UNIT_FIXES = {
    "KN": "kN", "Kn": "kN", "kn": "kN", "MPA": "MPa", "Mpa": "MPa", "mpa": "MPa", "GPA": "GPa", "Gpa": "GPa",
    "gpa": "GPa", "KPA": "kPa", "Kpa": "kPa", "kpa": "kPa", "KPa": "kPa", "KW": "kW", "Kw": "kW", "kw": "kW",
    "KWH": "kWh", "Kwh": "kWh", "kwh": "kWh", "KWh": "kWh", "KG": "kg", "Kg": "kg", "kgs": "kg", "Kgs": "kg",
    "MM": "mm", "CM": "cm", "KM": "km", "Km": "km", "kms": "km", "hz": "Hz", "HZ": "Hz", "KHZ": "kHz", "khz": "kHz",
    "Khz": "kHz", "sec": "s", "secs": "s", "hrs": "h", "hr": "h", "ltr": "L", "ltrs": "L", "lts": "L", "mins": "min",
    "degC": "°C", "deg C": "°C", "oC": "°C", "deg. C": "°C", "N-m": "N·m", "Nm": "N·m", "N.m": "N·m",
    "KJ": "kJ", "Kj": "kJ", "kj": "kJ", "KV": "kV", "Kv": "kV", "kv": "kV", "mw": "mW",
}
_UNIT_FIX_RE = re.compile(_NUM + r"(\s*)(" + "|".join(sorted((re.escape(k) for k in _UNIT_FIXES), key=len, reverse=True))
                          + r")(?![\w])")
_IMPERIAL = re.compile(r"\b\d+(?:\.\d+)?\s*(?:psi|ksi|lbf|lbs?|in(?:ch(?:es)?)?\b|\"|ft|feet|°F|degF|mph|gal|oz|BTU)\b", re.I)
_SI = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MPa|GPa|kPa|Pa|N|kN|mm|cm|kg|°C|km/h|m/s|L)\b")


def fix_units(text: str) -> tuple[str, int]:
    """Number+unit spacing ('5kN' -> '5 kN', except %, °, ′) and wrong-case symbols ('10 Mpa' -> '10 MPa').

    Args:
        text (str): The text to work on.

    Returns:
        tuple[str, int]: In this order: ``out`` and ``n``.
    """
    n = 0

    def case(m):
        """Correct a symbol.

        Args:
            m: What was found in the text.

        Returns:
            The value of ``f'{m.group(1)} {_UNIT_FIXES[m.group(3)]}'``.
        """
        nonlocal n
        n += 1
        return f"{m.group(1)} {_UNIT_FIXES[m.group(3)]}"
    out = _UNIT_FIX_RE.sub(case, text)

    def space(m):
        """Put a space before a unit.

        Args:
            m: What was found in the text.

        Returns:
            The value of ``f'{m.group(1)} {m.group(2)}'``.
        """
        nonlocal n
        n += 1
        return f"{m.group(1)} {m.group(2)}"
    out = _NO_SPACE.sub(space, out)
    return out, n


def unit_issues(text: str) -> list[Issue]:
    """Find missing spaces and wrong symbols in units, and figures with too many digits.

    Args:
        text (str): The text to work on.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    out = []
    for m in _UNIT_FIX_RE.finditer(text):
        sym = m.group(3)
        out.append(Issue("units", _line_of(text, m.start()), _excerpt(text, m.start(), m.end()),
                         f"'{m.group(1)}{m.group(2)}{sym}': the SI symbol is {_UNIT_FIXES[sym]}",
                         f"{m.group(1)} {_UNIT_FIXES[sym]}"))
    for m in _NO_SPACE.finditer(text):
        out.append(Issue("units", _line_of(text, m.start()), _excerpt(text, m.start(), m.end()),
                         f"'{m.group(0)}': put a space between a number and its unit", f"{m.group(1)} {m.group(2)}"))
    imp, si = _IMPERIAL.findall(text), _SI.findall(text)
    if imp and si:
        out.append(Issue("units", _line_of(text, text.find(imp[0])), imp[0],
                         f"mixes SI ({len(si)} values) with imperial units ({len(imp)}: {', '.join(imp[:3])}); "
                         "give SI with the imperial value in brackets, or convert"))
    commas = re.findall(r"(?<![\d,])\d+,\d{1,2}(?!\d)\s*(?:" + _UNIT_ALT + r")\b", text)
    if commas and re.search(r"\d\.\d", text):
        out.append(Issue("numbers", _line_of(text, text.find(commas[0])), commas[0],
                         "decimal commas and decimal points are both used"))
    for m in re.finditer(r"(?<![\w.])(\d{1,6}\.\d{4,})\s*(" + _UNIT_ALT + r")\b", text):
        digits = len(re.sub(r"[^\d]", "", m.group(1)).lstrip("0"))
        if digits >= 6:
            out.append(Issue("numbers", _line_of(text, m.start()), m.group(0),
                             f"{digits} significant figures in '{m.group(0)}' is more precision than a measurement "
                             "usually has; round to 3-4"))
    return out


# ------------------------------------------------------------------ acronyms
_COMMON_ACRONYMS = {"US", "USA", "UK", "EU", "UN", "PDF", "USB", "CPU", "GPU", "RAM", "ROM", "OK", "TV", "PC", "ID",
                    "AM", "PM", "IST", "UTC", "GMT", "SI", "ISO", "IEEE", "ASTM", "ASME", "IS", "BIS", "DIN", "EN",
                    "PhD", "MSc", "BSc", "BTech", "MTech", "NASA", "DOI", "URL", "HTML", "IT", "AI", "API", "LED",
                    "FAQ", "CEO", "GDP", "GPS", "DIY", "ETA", "TBD", "QR", "SMS", "UPI", "INR", "USD", "EUR", "RS",
                    # ordinary words written in capitals
                    "NOTE", "NB", "WARNING", "CAUTION", "IMPORTANT", "TODO", "FIXME", "NEW", "FREE", "END", "THE",
                    "AND", "NOT", "ALL", "NO", "YES", "TIP", "REWRITE", "DRAFT", "FINAL"}
_ROMAN = re.compile(r"^(?=[MDCLXVI])M*(C[MD]|D?C{0,3})(X[CL]|L?X{0,3})(I[XV]|V?I{0,3})$")
_ACR = re.compile(r"(?<![\w-])([A-Z][A-Z0-9]{1,7})s?(?![\w-])")


def acronym_issues(text: str) -> list[Issue]:
    """Find acronyms that aren't explained, or explained and never used.

    Args:
        text (str): The text to work on.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    out: list[Issue] = []
    first_use: dict[str, int] = {}
    uses: Counter = Counter()
    for line_start, line in _lines(text):
        if line.strip() and line.strip().upper() == line.strip() and len(line.strip()) > 3:
            continue                                         # an ALL-CAPS heading
        for m in _ACR.finditer(line):
            a = m.group(1)
            if a in _COMMON_ACRONYMS or a in _UNIT_FIXES or _ROMAN.match(a) or a.isdigit() or \
                    not re.search(r"[A-Z].*[A-Z]|[A-Z]\d", a):
                continue
            if re.fullmatch(r"[A-Z][a-z]?\d+", a) or re.fullmatch(r"(?:[A-Z][a-z]?\d*){2,}", a) and any(c.isdigit() for c in a):
                continue                                     # chemical formulae: H2, CO2, Fe2O3
            pos = line_start + m.start()
            uses[a] += 1
            first_use.setdefault(a, pos)
    defs: dict[str, list[int]] = defaultdict(list)
    for m in re.finditer(r"\(([A-Z][A-Z0-9]{1,7})s?\)", text):
        defs[m.group(1)].append(m.start())
    for m in re.finditer(r"\b([A-Z][A-Z0-9]{1,7})\s+\((?:[a-z][\w-]*\s+){1,8}[\w-]+\)", text):
        defs[m.group(1)].append(m.start())
    for a, pos in sorted(first_use.items(), key=lambda kv: kv[1]):
        d = defs.get(a)
        if not d:
            if uses[a] >= 1:
                out.append(Issue("acronyms", _line_of(text, pos), _excerpt(text, pos, pos + len(a)),
                                 f"{a} is never spelled out; define it at first use, e.g. 'proton exchange membrane "
                                 f"fuel cell ({a})'" if a == "PEMFC" else f"{a} is never spelled out; define it at first use"))
            continue
        if min(d) > pos + 2:
            lu, ld = _line_of(text, pos), _line_of(text, min(d))
            where = f"on line {lu}, before it's defined" if lu == ld else f"on line {lu}, before it's defined on line {ld}"
            out.append(Issue("acronyms", lu, _excerpt(text, pos, pos + len(a)),
                             f"{a} is used {where}; define it at its first use"))
        if len(d) > 1:
            out.append(Issue("acronyms", _line_of(text, d[1]), _excerpt(text, d[1], d[1] + len(a) + 2),
                             f"{a} is defined {len(d)} times; once is enough"))
    for a, d in defs.items():
        if uses[a] <= 1 and a not in _COMMON_ACRONYMS:
            out.append(Issue("acronyms", _line_of(text, d[0]), _excerpt(text, d[0], d[0] + len(a) + 2),
                             f"{a} is defined but never used again; spell it out and drop the acronym"))
    return out


def _lines(text: str):
    """Go through a text line by line with the position of each.

    Args:
        text (str): The text to work on.

    Yields:
        Each item in turn.
    """
    pos = 0
    for line in text.split("\n"):
        yield pos, line
        pos += len(line) + 1


# ------------------------------------------------------------------ figures, tables, equations, citations
_CAPTION = re.compile(r"^\s*(Fig(?:ure)?\.?|Table|Eq(?:uation)?\.?)\s*(\d+)(?:[.:]|\s+[-–—]|\s{2,}|\s*$)", re.I | re.M)
_REF = re.compile(r"\b(Fig(?:ure)?s?\.?|Tables?|Eq(?:uation)?s?\.?)\s*\(?(\d+)\)?", re.I)


def _kind(word: str) -> str:
    """Name what a reference points to: figure, table or equation.

    Args:
        word (str): The word to work on.

    Returns:
        str: What a reference points to.
    """
    w = word.lower()
    return "figure" if w.startswith("fig") else "table" if w.startswith("tab") else "equation"


def reference_issues(text: str) -> list[Issue]:
    """Find figures and tables that are never mentioned, and mentions of ones that don't exist.

    Args:
        text (str): The text to work on.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    out: list[Issue] = []
    caps: dict[str, list[tuple[int, int]]] = defaultdict(list)
    cap_spans = []
    for m in _CAPTION.finditer(text):
        caps[_kind(m.group(1))].append((int(m.group(2)), m.start()))
        cap_spans.append((m.start(), m.end()))
    refs: dict[str, dict[int, int]] = defaultdict(dict)
    styles: dict[str, Counter] = defaultdict(Counter)
    for m in _REF.finditer(text):
        if any(a <= m.start() < b for a, b in cap_spans):
            continue
        k = _kind(m.group(1))
        refs[k].setdefault(int(m.group(2)), m.start())
        if k == "figure":
            styles[k]["Fig." if m.group(1).lower().startswith("fig.") or m.group(1).lower() == "fig" else "Figure"] += 1
    for k in ("figure", "table", "equation"):
        nums = [n for n, _ in caps.get(k, [])]
        if nums:
            for n, pos in refs.get(k, {}).items():
                if n not in nums:
                    out.append(Issue("references", _line_of(text, pos), _excerpt(text, pos, pos + 10),
                                     f"{k.title()} {n} is referred to but there's no {k} {n} caption"))
            for n, pos in caps[k]:
                if n not in refs.get(k, {}):
                    out.append(Issue("references", _line_of(text, pos), _excerpt(text, pos, pos + 12),
                                     f"{k.title()} {n} is never referred to in the text"))
            expect = list(range(1, max(nums) + 1))
            if sorted(nums) != expect or nums != sorted(nums):
                out.append(Issue("references", _line_of(text, caps[k][0][1]), ", ".join(map(str, nums)),
                                 f"{k} numbering is {'out of order' if nums != sorted(nums) else 'missing numbers'}: "
                                 f"{', '.join(map(str, nums))}"))
            first_ref = sorted(refs.get(k, {}).items(), key=lambda kv: kv[1])
            order = [n for n, _ in first_ref if n in nums]
            if order != sorted(order):
                out.append(Issue("references", _line_of(text, first_ref[0][1]), ", ".join(map(str, order)),
                                 f"{k}s are first referred to in the order {', '.join(map(str, order))}; number them "
                                 "in the order they're first mentioned"))
    if len(styles["figure"]) > 1:
        out.append(Issue("style", 1, dict(styles["figure"]).__repr__(),
                         "'Fig.' and 'Figure' are both used in the text; pick one (many journals: 'Fig.' mid-sentence, "
                         "'Figure' at the start of a sentence)"))
    return out


_CITE_NUM = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")
_CITE_AY = re.compile(r"\(([A-Z][A-Za-z'\-]+(?: et al\.?| and [A-Z][A-Za-z'\-]+)?),?\s+(\d{4}[a-z]?)\)|"
                      r"\b([A-Z][A-Za-z'\-]+(?: et al\.?)?)\s+\((\d{4}[a-z]?)\)")


def _expand(spec: str) -> list[int]:
    """Write out ``3-5, 8`` as single numbers.

    Args:
        spec (str): What the part should look like.

    Returns:
        list[int]: The entries, each a ``int``.
    """
    out = []
    for part in re.split(r"\s*,\s*", spec):
        if re.search(r"[-–]", part):
            a, b = [int(x) for x in re.split(r"\s*[-–]\s*", part)[:2]]
            out.extend(range(a, b + 1) if b >= a and b - a < 50 else [a, b])
        elif part.strip().isdigit():
            out.append(int(part))
    return out


def citation_issues(text: str) -> list[Issue]:
    """Find citations without an entry, and entries that are never cited.

    Args:
        text (str): The text to work on.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    out: list[Issue] = []
    refsec = re.search(r"^\s*#*\s*(?:references|bibliography|works cited)\s*:?\s*$", text, re.I | re.M)
    body = text[:refsec.start()] if refsec else text
    order: list[int] = []
    first_pos = {}
    for m in _CITE_NUM.finditer(body):
        for n in _expand(m.group(1)):
            if n not in first_pos:
                first_pos[n] = m.start()
                order.append(n)
    ay = _CITE_AY.findall(body)
    if order and ay:
        out.append(Issue("citations", 1, f"[{order[0]}] and ({(ay[0][0] or ay[0][2])}, {ay[0][1] or ay[0][3]})",
                         "numbered [n] and author-year citations are mixed; use one style"))
    if order and order != sorted(order) and order[:len(order)] != list(range(1, len(order) + 1)):
        bad = next(i for i in range(len(order)) if order[i] != sorted(order)[i])
        out.append(Issue("citations", _line_of(text, first_pos[order[bad]]), f"[{order[bad]}]",
                         f"numbered citations should first appear in order 1, 2, 3…; [{order[bad]}] appears before "
                         f"[{sorted(order)[bad]}] (fine for alphabetical styles, not for IEEE/Vancouver)"))
    if refsec:
        listed = [int(x) for x in re.findall(r"^\s*\[?(\d{1,3})[\].)]\s+\S", text[refsec.end():], re.M)]
        if listed:
            missing = sorted(set(order) - set(listed))
            unused = sorted(set(listed) - set(order))
            if missing:
                out.append(Issue("citations", _line_of(text, refsec.start()), ", ".join(map(str, missing)),
                                 f"cited but not in the reference list: {', '.join(f'[{n}]' for n in missing)}"))
            if unused:
                out.append(Issue("citations", _line_of(text, refsec.start()), ", ".join(map(str, unused)),
                                 f"in the reference list but never cited: {', '.join(f'[{n}]' for n in unused)}"))
    return out


# ------------------------------------------------------------------ style
_WEAK = ["very", "really", "quite", "basically", "actually", "obviously", "clearly", "a lot of", "lots of",
         "huge", "tremendous", "extremely", "totally", "kind of", "sort of", "nowadays", "in order to",
         "due to the fact that", "it is important to note that", "needless to say", "etc."]
_CONTRACTION = re.compile(r"\b(?:don't|doesn't|didn't|can't|couldn't|won't|wouldn't|isn't|aren't|wasn't|weren't|"
                          r"it's|that's|there's|we're|they're|we've|you're|let's|shouldn't|hasn't|haven't)\b", re.I)
_PASSIVE = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+(?:\w+ly\s+)?(?:\w+ed|built|done|made|seen|shown|"
                      r"taken|given|found|known|chosen|kept|held|set|put|cut|run|drawn|written|driven|grown|thrown|"
                      r"broken|spoken|worn|sent|spent|lost|left|met|paid|said|sold|told|thought|brought|bought|caught|"
                      r"taught|fed|led|read|meant)\b", re.I)


_NO_BREAK = re.compile(r"(?:\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Tab|No|Nos|vs|approx|e\.g|i\.e|et al|cf|resp|Dr|Prof|Mr|"
                       r"Mrs|Ms|St|Vol|pp|ed|eds|Ch|Inc|Ltd|Co)|\b[A-Z])\.$")


def split_sentences(text: str) -> list[tuple[int, str]]:
    """Split a text into sentences with their positions.

    Args:
        text (str): The text to work on.

    Returns:
        list[tuple[int, str]]: The parts.
    """
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n", text):
        if text[m.start():m.end()].strip() == "" and "\n" not in text[m.start():m.end()] and \
                _NO_BREAK.search(text[max(0, m.start() - 12):m.start()]):
            continue
        seg = text[start:m.start()].strip()
        if seg:
            out.append((start, seg))
        start = m.end()
    if text[start:].strip():
        out.append((start, text[start:].strip()))
    return out


def style_issues(text: str, formal: bool = True) -> list[Issue]:
    """Find long sentences, doubled words and too casual wording.

    Args:
        text (str): The text to work on.
        formal (bool): Whether to also mark short forms such as "don't". Defaults to ``True``.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    out: list[Issue] = []
    sents = split_sentences(text)
    long = [(p, s) for p, s in sents if len(s.split()) > 35]
    for p, s in long[:5]:
        out.append(Issue("style", _line_of(text, p), s[:90] + "…", f"long sentence ({len(s.split())} words); split it"))
    if len(long) > 5:
        out.append(Issue("style", _line_of(text, long[5][0]), "", f"…and {len(long) - 5} more sentences over 35 words"))
    for m in re.finditer(r"\b(\w+)\s+\1\b", text, re.I):
        if m.group(1).lower() not in ("that", "had", "is", "bye", "ha", "no"):
            out.append(Issue("style", _line_of(text, m.start()), _excerpt(text, m.start(), m.end()),
                             f"repeated word '{m.group(1)}'", m.group(1)))
    for p, s in sents:
        heading = re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z][^.]{0,60}$", s) and len(s.split()) <= 8
        if re.match(r"\d", s) and not re.match(r"\d{4}\b", s) and not heading:
            out.append(Issue("style", _line_of(text, p), s[:60], "a sentence shouldn't start with a numeral; spell it "
                                                                 "out or reword"))
    weak = Counter()
    for w in _WEAK:
        weak[w] = len(re.findall(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I))
    weak = {w: n for w, n in weak.items() if n}
    if weak:
        top = ", ".join(f"'{w}' ×{n}" for w, n in sorted(weak.items(), key=lambda kv: -kv[1])[:6])
        out.append(Issue("style", 1, top, f"vague or padded wording: {top}; cut or make it specific"))
    if formal:
        cons = _CONTRACTION.findall(text)
        if cons:
            out.append(Issue("style", _line_of(text, text.find(cons[0])), ", ".join(sorted(set(c.lower() for c in cons))[:6]),
                             f"{len(cons)} contraction(s) ({', '.join(sorted(set(c.lower() for c in cons))[:4])}) in "
                             "formal writing; write them out"))
    if sents:
        passive = sum(1 for _, s in sents if _PASSIVE.search(s))
        share = passive / len(sents)
        if share > 0.5 and len(sents) >= 6:
            out.append(Issue("style", 1, f"{passive}/{len(sents)} sentences",
                             f"{share:.0%} of sentences are passive; fine for methods, but active voice reads more "
                             "directly elsewhere"))
    for m in re.finditer(r"[^\S\n]{2,}(?=\S)", text):
        if m.start() > 0 and text[m.start() - 1] not in "\n":
            out.append(Issue("style", _line_of(text, m.start()), _excerpt(text, m.start(), m.end()), "double space", " "))
            break
    return out


# ------------------------------------------------------------------ British / American spelling
_PAIRS_RAW = """colour color|favour favor|favourite favorite|behaviour behavior|labour labor|honour honor|humour humor|
neighbour neighbor|rumour rumor|vapour vapor|harbour harbor|flavour flavor|odour odor|armour armor|endeavour endeavor|
centre center|centimetre centimeter|millimetre millimeter|kilometre kilometer|micrometre micrometer|nanometre nanometer|
litre liter|millilitre milliliter|fibre fiber|theatre theater|calibre caliber|aluminium aluminum|analyse analyze|
paralyse paralyze|catalyse catalyze|modelling modeling|modelled modeled|travelling traveling|travelled traveled|
traveller traveler|labelled labeled|labelling labeling|cancelled canceled|cancelling canceling|fuelled fueled|
fuelling fueling|signalling signaling|levelled leveled|levelling leveling|channelled channeled|tunnelling tunneling|
counselling counseling|grey gray|defence defense|offence offense|catalogue catalog|manoeuvre maneuver|mould mold|
plough plow|jewellery jewelry|enrolment enrollment|fulfil fulfill|skilful skillful|wilful willful|instalment installment|
ageing aging|sceptical skeptical|cheque check|draught draft|programme program|tyre tire|kerb curb|storey story|
oestrogen estrogen|anaemia anemia|haemoglobin hemoglobin|paediatric pediatric|orthopaedic orthopedic|
manoeuvring maneuvering|artefact artifact|judgement judgment|acknowledgement acknowledgment|towards toward|whilst while|
amongst among"""
_IZE = ("organ real recogn optim minim maxim util character normal standard summar emphas priorit synthes stabil "
        "visual categor final initial custom special general apolog critic memor author material polar vapor ion "
        "pressur crystall hypothes parameter discret linear random symbol energ harmon mobil neutral fertil steril "
        "subsid computer digit capital central local global legal modern").split()
# ambiguous ones aren't converted automatically: they change meaning (cheque/check, tyre/tire, storey/story,
# programme/program, kerb/curb, draught/draft, towards, whilst, amongst) or UK keeps both (judgement)
_AMBIGUOUS = {"cheque", "programme", "tyre", "kerb", "storey", "draught", "judgement", "acknowledgement", "towards",
              "whilst", "amongst"}


def _pairs() -> dict[str, str]:
    """Build the list of British and American spellings with their endings.

    Returns:
        dict[str, str]: The list of British and American spellings with their endings.
    """
    uk_us = {}
    for item in _PAIRS_RAW.replace("\n", "").split("|"):
        uk, us = item.split()
        if uk in _AMBIGUOUS:
            continue
        uk_us[uk] = us
        if uk.endswith("our"):
            for s in ("s", "ed", "ing", "ful", "able", "ite", "ites", "less"):
                uk_us[uk + s] = us + s
        elif uk.endswith("yse"):
            stem_uk, stem_us = uk[:-1], us[:-1]
            for s in ("es", "ed", "ing", "er", "ers"):
                uk_us[stem_uk + s] = stem_us + s
        elif uk.endswith("re") and uk not in ("centre",):
            uk_us[uk + "s"] = us + "s"
        elif uk == "centre":
            for s in ("s", "d"):
                uk_us["centre" + s] = "center" + s
            uk_us["centred"], uk_us["centring"] = "centered", "centering"
        elif uk.endswith("ogue"):
            uk_us[uk + "s"] = us + "s"
        elif uk in ("defence", "offence"):
            uk_us[uk + "s"] = us + "s"
        else:
            uk_us.setdefault(uk + "s", us + "s")
    for stem in _IZE:
        for su_uk, su_us in (("ise", "ize"), ("ises", "izes"), ("ised", "ized"), ("ising", "izing"), ("isation", "ization"),
                             ("isations", "izations"), ("iser", "izer"), ("isers", "izers")):
            uk_us[stem + su_uk] = stem + su_us
    return uk_us


UK_US = _pairs()
US_UK = {v: k for k, v in UK_US.items()}
# 'practise' (verb) / 'licence' (noun) differ only by part of speech in British English, so they're never converted.


def _match_case(src: str, word: str) -> str:
    """Give a word the capitals of another.

    Args:
        src (str): Source path or text.
        word (str): The word to work on.

    Returns:
        str: A word the capitals of another.
    """
    if src.isupper():
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def convert_spelling(text: str, to: str = "uk") -> tuple[str, list[tuple[str, str]]]:
    """Change British spelling to American or the other way round.

    Args:
        text (str): The text to work on.
        to (str): The kind of English, ``british`` or ``american``. Defaults to ``'uk'``.

    Returns:
        tuple[str, list[tuple[str, str]]]: In this order: ``out`` and ``changes``.
    """
    table = US_UK if to == "uk" else UK_US
    changes: list[tuple[str, str]] = []
    keys = sorted(table, key=len, reverse=True)
    rx = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, keys)) + r")(?![\w-])", re.I)

    def sub(m):
        """Replace one word and note it.

        Args:
            m: What was found in the text.

        Returns:
            The word to put there.
        """
        word = m.group(0)
        target = table.get(word.lower())
        if target is None:
            return word
        new = _match_case(word, target)
        changes.append((word, new))
        return new
    # protect URLs, code and file names
    protected = []

    def hold(m):
        """Set code and names aside, so that they stay as they are.

        Args:
            m: What was found in the text.

        Returns:
            The text to put there.
        """
        protected.append(m.group(0))
        return f"\x00{len(protected) - 1}\x00"
    held = re.sub(r"https?://\S+|`[^`]*`|\b[\w-]+\.(?:py|txt|md|docx|pdf|csv)\b", hold, text)
    out = rx.sub(sub, held)
    out = re.sub(r"\x00(\d+)\x00", lambda m: protected[int(m.group(1))], out)
    return out, changes


def spelling_mix(text: str) -> dict:
    """How many British and American spellings the text uses (words that differ only by variety).

    Args:
        text (str): The text to work on.

    Returns:
        dict: A dictionary with ``uk``, ``us``, ``uk_n`` and ``us_n``.
    """
    uk = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text) if w.lower() in UK_US)
    us = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text) if w.lower() in US_UK)
    return {"uk": dict(uk), "us": dict(us), "uk_n": sum(uk.values()), "us_n": sum(us.values())}


def spelling_issues(text: str) -> list[Issue]:
    """Say which spelling is in the minority when both are mixed.

    Args:
        text (str): The text to work on.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    mix = spelling_mix(text)
    if mix["uk_n"] and mix["us_n"]:
        minority = "us" if mix["us_n"] < mix["uk_n"] else "uk"
        words = ", ".join(list(mix[minority])[:5])
        return [Issue("spelling", 1, words,
                      f"British ({mix['uk_n']}) and American ({mix['us_n']}) spellings are mixed; the "
                      f"{'American' if minority == 'us' else 'British'} ones: {words}. Say \"convert this to "
                      f"{'British' if minority == 'us' else 'American'} English\" to make it consistent.")]
    return []


# ------------------------------------------------------------------ the whole report
ORDER = ["units", "numbers", "acronyms", "references", "citations", "spelling", "style"]
TITLES = {"units": "Units", "numbers": "Numbers", "acronyms": "Acronyms", "references": "Figures, tables, equations",
          "citations": "Citations", "spelling": "Spelling variety", "style": "Style"}


def technical_check(text: str, formal: bool = True) -> list[Issue]:
    """Run all checks for technical writing.

    Args:
        text (str): The text to work on.
        formal (bool): Whether to also mark short forms such as "don't". Defaults to ``True``.

    Returns:
        list[Issue]: The entries, each a ``Issue``.
    """
    issues = (unit_issues(text) + acronym_issues(text) + reference_issues(text) + citation_issues(text)
              + spelling_issues(text) + style_issues(text, formal))
    return sorted(issues, key=lambda i: (ORDER.index(i.kind), i.line))


def format_report(issues: list[Issue], limit_per_kind: int = 8) -> str:
    """Write what is wrong with a technical text.

    Args:
        issues (list[Issue]): What was found.
        limit_per_kind (int): How many of each kind to show. Defaults to ``8``.

    Returns:
        str: The formatted report.
    """
    if not issues:
        return "No technical-writing problems found: units, acronyms, references, citations and style all look consistent."
    by = defaultdict(list)
    for i in issues:
        by[i.kind].append(i)
    out = [f"{len(issues)} thing(s) to look at:"]
    for k in ORDER:
        if k not in by:
            continue
        out.append(f"\n{TITLES[k]} ({len(by[k])}):")
        for i in by[k][:limit_per_kind]:
            loc = f"line {i.line}: " if i.line > 1 or k != "style" else ""
            out.append(f"- {loc}{i.message}" + (f"  [{i.excerpt}]" if i.excerpt and i.kind in ('units', 'acronyms', 'references') else ""))
        if len(by[k]) > limit_per_kind:
            out.append(f"- …and {len(by[k]) - limit_per_kind} more")
    fixable = sum(1 for i in issues if i.kind == "units" and i.fix)
    if fixable:
        out.append(f"\n{fixable} unit fix(es) can be applied automatically: say \"fix the units\".")
    return "\n".join(out)


# ------------------------------------------------------------------ what an edit changed
def word_diff(before: str, after: str, limit: int = 40) -> list[dict]:
    """The real word-level changes from *before* to *after* (not the model's description of them).

    Args:
        before (str): The text before the correction.
        after (str): The corrected text.
        limit (int): Maximum number of items to return. Defaults to ``40``.

    Returns:
        list[dict]: The real word-level changes from *before* to *after* (not the model's
            description of them).
    """
    a, b = re.findall(r"\S+|\n", before), re.findall(r"\S+|\n", after)
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        old, new = " ".join(a[i1:i2]).replace(" \n ", "¶"), " ".join(b[j1:j2]).replace(" \n ", "¶")
        out.append({"op": op, "old": old, "new": new})
        if len(out) >= limit:
            break
    return out


def format_diff(changes: list[dict], limit: int = 12) -> str:
    """Write which words were changed.

    Args:
        changes (list[dict]): The changes that were made.
        limit (int): Maximum number of items to return. Defaults to ``12``.

    Returns:
        str: The formatted diff.
    """
    parts = []
    for c in changes[:limit]:
        if c["op"] == "replace":
            parts.append(f"“{c['old']}” → “{c['new']}”")
        elif c["op"] == "delete":
            parts.append(f"removed “{c['old']}”")
        else:
            parts.append(f"added “{c['new']}”")
    more = f" (+{len(changes) - limit} more)" if len(changes) > limit else ""
    return "; ".join(parts) + more
