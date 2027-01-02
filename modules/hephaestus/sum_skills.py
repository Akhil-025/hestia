"""
modules/hephaestus/sum_skills.py

Plain sums, spoken or typed: "add 55 plus 60", "what is 15 percent of 2400". They are calculated, never guessed by a language model.
"""
from __future__ import annotations

import ast
import operator
import re
from typing import Any, Optional

from core.skills import Skills
from core.slot_extract import words_to_number

SKILLS = Skills("hephaestus")
_DO = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}
_N = r"(?:\d[\d,]*(?:\.\d+)?|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|crore|million)(?:[ -](?:and |one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|crore|million)+)*)"
_OP = r"(?: ?[-+*/×÷^] ?| (?:plus|and|minus|less|times|x|into|multiplied by|divided by|by|over) )"
_ASK = r"(?:(?:what(?:'s| is)|how much is|calculate|compute|work out|find|solve) )?"


def _number(text: str) -> float:
    """A number in digits or words.

    Args:
        text (str): Such as "2,400" or "twenty five".

    Returns:
        float: The number.

    Raises:
        ValueError: When it is none.
    """
    t = text.strip().replace(",", "")
    got = float(t) if re.fullmatch(r"\d+(?:\.\d+)?", t) else words_to_number(t.replace("-", " "))
    if got is None:
        raise ValueError(f"I don't know the number \"{text}\"")
    return float(got)


def _value(node: ast.AST) -> float:
    """Work out a sum that holds nothing but numbers and the four operations.

    Args:
        node (ast.AST): The sum.

    Returns:
        float: Its value.

    Raises:
        ValueError: When it holds something else, or a division by zero.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _DO:
        return _DO[type(node.op)](_value(node.operand))                                    # type: ignore[operator]
    if isinstance(node, ast.BinOp) and type(node.op) in _DO:
        try:
            return _DO[type(node.op)](_value(node.left), _value(node.right))               # type: ignore[operator]
        except ZeroDivisionError as exc:
            raise ValueError("Nothing can be divided by zero") from exc
    raise ValueError("I can add, subtract, multiply and divide here")


def _shown(x: float) -> str:
    """A result as people write it.

    Args:
        x (float): The number.

    Returns:
        str: Without needless decimals.
    """
    return f"{x:,.0f}" if abs(x - round(x)) < 1e-9 and abs(x) < 1e15 else f"{x:,.4f}".rstrip("0").rstrip(".") if abs(x) >= 0.001 else f"{x:.4g}"


@SKILLS.add("hephaestus_sum", rf"{_ASK}(?P<p>{_N}) ?(?:%|percent|per cent) (?:of|off) (?:rs\.? ?|₹ ?)?(?P<of>{_N})", rf"(?P<verb>add|subtract|multiply|divide) (?P<a>{_N}) (?P<j>and|plus|from|by|with|to|into|minus) (?P<b>{_N})", rf"{_ASK}(?P<sum>\(?{_N}\)?(?:{_OP}\(?{_N}\)?)+) ?=?",
            check=lambda m: not m.get("sum") or _plain(m["sum"]) is not None)
def add_up(he: Any, text: str, m: dict) -> tuple[str, dict]:
    """A plain sum or a percentage.

    Say, for example: "what is 15 percent of 2400".

    Args:
        he (Any): Hephaestus.
        text (str): The request.
        m (dict): ``p`` and ``of`` for a percentage, ``verb``, ``a`` and ``b``, or ``sum``.

    Returns:
        tuple[str, dict]: The result.
    """
    if m.get("p"):
        p, of = _number(m["p"]), _number(m["of"])
        off = re.search(r"(?:%|percent|per cent) off\b", text, re.I) is not None
        got = of * (100 - p) / 100 if off else of * p / 100
        return f"{_shown(p)}% {'off' if off else 'of'} {_shown(of)} is {_shown(got)}.", {"value": got}
    if m.get("verb"):
        a, b, verb, j = _number(m["a"]), _number(m["b"]), m["verb"].lower(), m["j"].lower()
        if verb == "subtract" and j == "from":
            a, b = b, a
        if verb == "divide" and j == "into":
            a, b = b, a
        shown = f"{a!r} {({'add': '+', 'subtract': '-', 'multiply': '*', 'divide': '/'})[verb]} {b!r}"
    else:
        shown = _plain(m["sum"]) or ""
    got = _value(ast.parse(shown, mode="eval").body)
    return f"{_shown(got)}.", {"value": got}


def _plain(said: str) -> Optional[str]:
    """A spoken sum as signs and digits.

    Args:
        said (str): Such as "twelve times 3 minus 1".

    Returns:
        Optional[str]: Such as "12.0 * 3.0 - 1.0"; None for something that only looks like a sum, such as a date or "5 by 7".
    """
    if re.fullmatch(r"\d{1,4}[-/]\d{1,2}(?:[-/]\d{1,4})?", said.strip()) or re.fullmatch(rf"{_N} (?:by|and|over) {_N}", said.strip(), re.I) or "^" in said:
        return None
    t = said.lower()
    for words, sign in ((r"multiplied by|times|into|x|×", "*"), (r"divided by|over|by|÷", "/"), (r"plus|and", "+"), (r"minus|less", "-")):
        t = re.sub(rf"(?<=[\w)]) ?(?:{words}) ?(?=[\w(])" if words[-1] in "×÷" else rf" (?:{words}) ", f" {sign} ", t)
    parts = re.split(r"(\s*[-+*/()]\s*)", t)
    try:
        shown = "".join(p if not p.strip() or re.fullmatch(r"\s*[-+*/()]\s*", p) else repr(_number(p)) for p in parts)
        ast.parse(shown, mode="eval")
    except (ValueError, SyntaxError):
        return None
    return shown
