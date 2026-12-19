"""
Citation checking shared by every module that writes cited answers (Hephaestus' navigator, Athena).

``verify(text, sources)`` looks at each sentence that cites [n]: the sentence's content words must mostly appear in
the cited source(s), and every number in it must appear in one of them. Sentences that fail are marked
"⚠(...)", references to sources that don't exist are removed, and a stats dict says how many claims were checked,
supported and flagged. Pure functions, no dependencies.
"""
from __future__ import annotations

import re
from typing import Mapping

from modules.hephaestus.nav.rank import coverage, numbers, terms

_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9•*\-\"'(])")


def verify(text: str, sources: Mapping[int, str], min_coverage: float = 0.4) -> tuple[str, dict]:
    """Verify.

    Args:
        text (str): The text to work on.
        sources (Mapping[int, str]): The sources.
        min_coverage (float): Minimum coverage. Defaults to ``0.4``.

    Returns:
        tuple[str, dict]: The result of verify.
    """
    stats = dict(cited=0, supported=0, flagged=0, bad_refs=0, uncited=0)
    out_lines = []
    for line in (text or "").split("\n"):
        if not line.strip():
            out_lines.append(line)
            continue
        new = []
        for sent in _SPLIT.split(line):
            refs = [int(x) for x in re.findall(r"\[(\d+)\]", sent)]
            bad = [r for r in refs if r not in sources]
            if bad:
                stats["bad_refs"] += len(bad)
                for r in bad:
                    sent = sent.replace(f"[{r}]", "")
                refs = [r for r in refs if r in sources]
            if not refs:
                if len(terms(sent)) >= 6 and not sent.rstrip().endswith(":") and not sent.lstrip().startswith(("From the", "From your")):
                    stats["uncited"] += 1
                new.append(sent)
                continue
            stats["cited"] += 1
            src = " ".join(sources[r] for r in refs)
            cov = coverage(sent, src)
            missing = [x for x in numbers(sent) if x not in numbers(src)]
            if cov >= min_coverage and not missing:
                stats["supported"] += 1
                new.append(sent)
            else:
                stats["flagged"] += 1
                why = f"number {missing[0]} not in the cited source" if missing else "not clearly in the cited source"
                new.append(sent.rstrip() + f" ⚠({why})")
        out_lines.append(" ".join(new))
    return "\n".join(out_lines).strip(), stats


def note(stats: dict) -> str:
    """A one-line footnote for the reply, or ''.

    Args:
        stats (dict): The stats.

    Returns:
        str: The result of note.
    """
    if stats.get("flagged"):
        return f"(⚠ {stats['flagged']} statement(s) didn't match their cited source - check those.)"
    return ""
