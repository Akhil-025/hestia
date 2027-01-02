"""
core/mcp/proof.py

Checks a text that a language model wrote: every sum, every conversion of units, and every number that it backs with a receipt. A receipt is
the short mark, such as ``H-7K2Q``, that stands on each answer of Hestia. The model can't invent one, because Hestia knows which she gave.
"""
from __future__ import annotations

import re
from typing import Optional

from core import units
from core.aide import wrong_sums

MARK = re.compile(r"\bH-[2-9A-Z]{4}\b")
_NUM = r"[-−]?\d[\d,]*(?:\.\d+)?(?:e[-+]?\d+)?"
_UNIT = r"(?:°[CFK]|[A-Za-zµμΩ%²³·/^]{1,12})"
_SAME = re.compile(rf"(?<![\w.])(?P<a>{_NUM} ?{_UNIT})\s*(?:=|≈|equals|is equal to)\s*(?P<b>{_NUM}) ?(?P<u>{_UNIT})(?![\w])")


def _value(text: str) -> float:
    """A number as a value.

    Args:
        text (str): Such as "2,828.3".

    Returns:
        float: The value.
    """
    return float(text.replace(",", "").replace("−", "-"))


def _near(a: float, b: float, said: str) -> bool:
    """Whether a number in a text is a fair rounding of another.

    Args:
        a (float): What the text says.
        b (float): What is right.
        said (str): How it was written, which shows how exact it claims to be.

    Returns:
        bool: True within half a step of its last digit, or half a percent.
    """
    places = len(said.partition(".")[2])
    return abs(a - b) <= max(abs(b) * 0.005, 0.5 * 10 ** -places if places else 0.5 if abs(b) >= 10 else 0) + 1e-12


def conversions(text: str) -> list[tuple[str, str]]:
    """The conversions in a text that are wrong.

    Args:
        text (str): The text.

    Returns:
        list[tuple[str, str]]: The conversion as it stands, and the right one. Units that Hestia doesn't know aren't judged.
    """
    out = []
    for m in _SAME.finditer(text):
        try:
            right = units.convert(f"{m['a']} to {m['u']}")
        except ValueError:
            continue
        got = re.search(rf"=\s*({_NUM})", right or "")
        if got and not _near(_value(m["b"]), _value(got[1]), m["b"]) and abs(_value(m["b"]) - _value(got[1])) > 0.01 * abs(_value(got[1])):
            out.append((m[0], str(right)))
    return out


def check(text: str, receipts: dict[str, str]) -> dict:
    """Look a text over.

    Args:
        text (str): What a model wrote.
        receipts (dict[str, str]): The answers that Hestia gave to this app, by their mark.

    Returns:
        dict: ``ok``; ``wrong``, each with ``said`` and ``right``; ``backed``, the number of statements that agree with their receipt; and
            ``unbacked``, sentences with a number that rest on nothing.
    """
    wrong = [{"said": s, "right": r} for s, r in [*wrong_sums(text), *conversions(text)]]
    backed, unbacked = 0, []
    for raw in re.split(r"(?<=[.!?])\s+(?!\[?\(?H-)|\n+", text):
        sentence = raw.strip()
        marks = MARK.findall(sentence)
        bare = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s+", "", MARK.sub("", sentence))
        said = re.findall(rf"(?<![\w.\-]){_NUM}", bare)
        if marks:
            if lost := [m for m in marks if m not in receipts]:
                wrong.append({"said": sentence[:200], "right": f"There is no receipt {', '.join(lost)}"})
                continue
            have = [(_value(n), n) for m in marks for n in re.findall(_NUM, receipts[m])]
            odd = [n for n in said if not any(_near(_value(n), v, n) for v, _ in have)]
            if odd:
                wrong.append({"said": sentence[:200], "right": f"{', '.join(odd)} isn't in {', '.join(marks)}. It says: {' | '.join(receipts[m][:300] for m in marks)}"})
            else:
                backed += 1
        elif [n for n in said if not re.fullmatch(r"(?:19|20)\d\d|[0-9]", n)] and not re.search(r"[=≈]", sentence):
            unbacked.append(sentence[:200])
    return {"ok": not wrong, "wrong": wrong[:20], "backed": backed, "unbacked": unbacked[:20]}


def summary(found: dict) -> Optional[str]:
    """The result in words.

    Args:
        found (dict): From ``check``.

    Returns:
        Optional[str]: A few lines.
    """
    out = ["Nothing wrong found." if found["ok"] else "Wrong:"]
    out += [f"- \"{w['said']}\": {w['right']}" for w in found["wrong"]]
    if found["backed"]:
        out.append(f"{found['backed']} statement{'s agree' if found['backed'] != 1 else ' agrees'} with the receipts.")
    if found["unbacked"]:
        out += ["These numbers rest on nothing that I know. Look them up, or say that they are estimates:", *(f"- {u}" for u in found["unbacked"])]
    return "\n".join(out)
