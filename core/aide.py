"""
core/aide.py

Hestia's part when a language model on the internet answers. Alone, such a model knows nothing of today, guesses numbers and can't look
anything up. So she works before, during and after it:

    before    says what day it is, how this kind of question is best answered, and looks up what is newer than the model
    during    lets the model ask for her own abilities: sums, steam tables, fatigue life, unit checks, prices, papers, web search
    after     works out every sum in the answer again, has mistakes corrected, and makes it fit to be read aloud

Nothing about you takes part. Only the abilities in ``TOOLS`` can be asked for; they calculate or look up public facts and change
nothing. Each of their results is checked by ``core/cloud_gate.py`` line by line, and the whole text once more before it leaves.
"""
from __future__ import annotations

import ast
import contextvars
import logging
import operator
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Optional

from core import cloud_gate, free_models
from core.redact import redact
from core.untrusted import fence

logger = logging.getLogger(__name__)

#: Runs one ability: its intent and the request -> the answer. Set by main; without it the model answers from what it knows.
run: Optional[Callable[[str, str], str]] = None
#: Searches the web: a question and "d", "w", "m", "y" or "" -> results with ``title``, ``url``, ``snippet`` and ``date``. Set by main.
web: Optional[Callable[[str, str], list]] = None

#: What the model may ask for, with an example that shows the wording. All of them only calculate or read public facts.
TOOLS: dict[str, str] = {
    "hephaestus_sum": "what is 15 percent of 2400",
    "hephaestus_math": "integrate x^2 from 0 to 3",
    "hephaestus_check_units": "check the units of F = m*a with F in N, m in kg and a in m/s^2",
    "hephaestus_sensitivity": "sensitivity of F*L^3/(3*E*I) at F=100, L=2, E=2e11, I=1e-6",
    "hephaestus_optimise": "minimise x^2+y^2 subject to x+y>=1 for x 0 to 5, y 0 to 5",
    "hephaestus_fluid_state": "enthalpy of steam at 200 C and 10 bar",
    "hephaestus_cycle": "rankine cycle 80 bar 500 C condenser 0.1 bar",
    "hephaestus_moist_air": "moist air 30 C 60%",
    "hephaestus_heat_exchanger": "heat exchanger hot water 80 to 50 C 1 kg/s cold water 20 C 1.5 kg/s U 800",
    "hephaestus_fatigue_life": "fatigue life for stress 0, 180, -60, 220, 0 MPa in steel",
    "hephaestus_gear_train": "gear train for ratio 12.5",
    "hephaestus_linkage": "four bar ground 100 crank 30 coupler 90 rocker 70",
    "hephaestus_battery_pack": "battery pack for 48 V 20 Ah 40 A",
    "hephaestus_circuit": "solve the circuit: V1 a 0 12; R1 a b 1k; R2 b 0 2k",
    "hephaestus_resistor": "colour code of 4.7k",
    "hephaestus_substance": "properties of the compound methanol",
    "hephaestus_package_version": "latest version of numpy",
    "hephaestus_still_supported": "is python 3.10 still supported",
    "athena_find_papers": "find scientific papers on membrane degradation since 2022",
    "athena_wikipedia": "wikipedia Stirling engine",
    "pluto_share_price": "what is the stock price of TCS today",
    "pluto_gold_rate": "gold price today",
    "pluto_crypto_price": "price of bitcoin",
    "pluto_fund_nav": "nav of parag parikh flexi cap",
    "pluto_company": "tell me about the company Apple",
    "pluto_country_figures": "inflation in India",
    "prometheus_headlines": "what is the news about solid state batteries",
    "charon_country": "facts about Bhutan",
    "demeter_convert": "how many grams is 2 cups of flour",
    "demeter_food_safety": "is chicken left out for 3 hours safe",
    "metis_define_word": "define torque",
}
#: What she works out herself. Everything else was written by others, so it is marked as such for the model.
_OWN = {i.partition("_")[2].replace("_", " ") for i in TOOLS if i.startswith("hephaestus_")} - {"substance", "package version", "still supported"} | {"unit conversion"}
_MOST, _WAIT = 3, 9.0                                                      # requests in one answer; seconds for all of them together
_ASKS = re.compile(r"^[\s>*`-]*HESTIA\s*:\s*(?P<r>.+?)[\s`*]*$", re.M)
_NEW = re.compile(r"\b(?:today|now|currently?|latest|newest|recent(?:ly)?|this (?:week|month|year)|still|so far|as of|upcoming|release date|(?:who|what) is the (?:\w+ ){0,4}(?:president|prime minister|minister|ceo|chairman|governor|captain|champion|king|queen|head|record|price|rate|population)|who won|20[2-9]\d)\b", re.I)
#: How a kind of question is best answered: what it looks like, and what to ask for.
_KINDS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(?:python|javascript|java|c\+\+|code|function|script|regex|sql|api|algorithm|bug|compile\w*|numpy|pandas|git)\b", re.I),
     "It is about software. Give code that runs as it is, for the current stable version, and name the one pitfall that matters most."),
    (re.compile(r"\b(?:stress|strain|torque|load|beam|shaft|bearing|gear|weld|bolt|fatigue|heat|thermal|enthalpy|entropy|flow|pressure|pump|turbine|engine|fuel cell|battery|motor|voltage|current|circuit|material|steel|alumini?um|alloy|stiffness|vibration|force|velocity|acceleration|efficiency|fem|fea|cfd|machin\w*|cad)\b", re.I),
     "It is about engineering; the reader is an engineer. Name the assumptions, give the formula before the numbers, use SI units, and say where the formula stops being valid."),
    (re.compile(r"\b(?:compare|versus|vs\.?|better|difference between|which (?:is|one)|pros and cons)\b", re.I),
     "It is a comparison. Name what decides it, compare by that, and say which one is right for whom."),
    (re.compile(r"^(?:how (?:do|can|to|should)|steps|what is the best way)\b", re.I),
     "It asks how to do something. Give the steps in order, and name a danger before the step where it arises."),
)


@dataclass
class Aided:
    """An answer and what Hestia did for it."""

    text: str
    who: str
    helped: list[str] = field(default_factory=list)                         # such as "steam tables", "web search"
    facts: str = ""


class NoAnswer(ValueError):
    """No model on the internet answered. ``facts`` holds what Hestia had found, for the model on this computer."""

    def __init__(self, why: str, facts: str = "") -> None:
        """Keep both.

        Args:
            why (str): The reason.
            facts (str): What was found. Defaults to ``''``.
        """
        super().__init__(why)
        self.facts = facts


# ---------------------------------------------------------------- before
def kind(question: str) -> str:
    """How this kind of question is best answered.

    Args:
        question (str): The question.

    Returns:
        str: One or two sentences, or "".
    """
    return next((how for rx, how in _KINDS if rx.search(question)), "")


def harmless(text: str) -> str:
    """The sentences of a result that may leave this computer.

    Args:
        text (str): What an ability answered.

    Returns:
        str: Without anything that is yours or speaks to you, such as "You have version 2 here".
    """
    out = []
    for line in redact(text).splitlines():
        keep = [s for s in re.split(r"(?<=[.!?]) +", line) if not re.search(r"\b(?:you(?:'re|r|rs)? (?:have|own|saved|told|live|are)|your|here)\b|[\\/](?:home|users)[\\/]", s, re.I) and not cloud_gate.holds(s)]
        if keep:
            out.append(" ".join(keep))
    return "\n".join(out).strip()


def _search(question: str, since: str = "") -> str:
    """What the web says now.

    Args:
        question (str): What to look for.
        since (str): ``d``, ``w``, ``m``, ``y`` or "". Defaults to ``''``.

    Returns:
        str: Up to five results with their sites, or "".
    """
    if web is None or cloud_gate.holds(question):
        return ""
    rows = []
    for r in (web(question[:200], since) or [])[:5]:
        site = re.sub(r"^https?://(?:www\.)?([^/]+).*$", r"\1", str(r.get("url") or ""))
        line = harmless(" ".join(f"{r.get('title') or ''}: {r.get('snippet') or ''}".split())[:420])
        row = f"- {line} ({site}{', ' + str(r['date'])[:10] if r.get('date') else ''})"
        if line and site and not cloud_gate.holds(row):
            rows.append(row)
    return "\n".join(rows)


def _one(request: str) -> tuple[str, str]:
    """Carry out one request of the model, when it is for something in ``TOOLS``.

    Args:
        request (str): Such as "enthalpy of steam at 200 C and 10 bar".

    Returns:
        tuple[str, str]: What helped, and the result; the result is "" when there is none.
    """
    from core import units
    from core.skills import classify
    r = " ".join(request.split())[:300].strip(" .\"'")
    if not r or cloud_gate.holds(r):                                       # it can only be yours by chance, but then it isn't looked up either
        return "", ""
    if m := re.match(r"(?:search(?: the web)?|look up|google)(?: for)?\s*:?\s+(.+)", r, re.I):
        return "web search", _search(m[1])
    if got := units.convert(r):
        return "unit conversion", str(got)
    intent = classify(r)
    if intent in TOOLS and run is not None:
        out = harmless(str(run(intent, r) or ""))
        if out and not re.match(r"(?:I (?:can't|cannot|couldn't|could not|don't|need|find no)|None of|No \w+ (?:found|answers?))", out):
            return intent.partition("_")[2].replace("_", " "), out
        return "", ""
    return "web search", _search(r)


def fetch(requests: list[str]) -> list[tuple[str, str, str]]:
    """Carry out several requests side by side, and go on without those that take too long.

    Args:
        requests (list[str]): What the model asked for.

    Returns:
        list[tuple[str, str, str]]: The request, what helped, and the result.
    """
    todo = list(dict.fromkeys(requests))[:_MOST]
    pool = ThreadPoolExecutor(max_workers=_MOST, thread_name_prefix="aide")
    jobs = [(r, pool.submit(contextvars.copy_context().run, _one, r)) for r in todo]
    wait([j for _, j in jobs], timeout=_WAIT)
    pool.shutdown(wait=False, cancel_futures=True)
    out = []
    for r, j in jobs:
        try:
            how, got = j.result(timeout=0)
        except Exception as exc:                                           # also a timeout: an answer without this fact is better than none
            logger.info("Nothing found for %r (%s).", r[:80], type(exc).__name__)
            how, got = "", ""
        out.append((r, how, got))
    return out


def _menu(question: str) -> str:
    """What the model can ask for, as part of its task: the abilities that suit the question, because every word counts against the free limit.

    Args:
        question (str): The question.

    Returns:
        str: The rules and one example for each ability; "" when there is nothing to offer.
    """
    if run is None and web is None:
        return ""
    how = kind(question)
    always = ("hephaestus_sum", "hephaestus_math", "athena_wikipedia")
    software = ("hephaestus_package_version", "hephaestus_still_supported")
    def suits(intent: str) -> bool:
        """Whether an ability can help with this question.

        Args:
            intent (str): The ability.

        Returns:
            bool: True if so.
        """
        if intent in always or not how or "engineering" not in how and "software" not in how:
            return intent in always or not intent.startswith("hephaestus_") or intent == "hephaestus_substance"
        if "software" in how:
            return intent in software
        return intent.startswith("hephaestus_") and intent not in software or intent == "athena_find_papers"
    lines = [f"- {e}" for i, e in TOOLS.items() if suits(i) and not cloud_gate.holds(e)] if run is not None else []           # an example may hold your town
    return ("\n\nI can calculate and look things up for you, and my results are exact. When your answer depends on a calculation, a property of a substance, a price, or anything newer than your "
            f"training, don't guess: reply ONLY with up to {_MOST} lines that begin with \"HESTIA:\", and you get the results before you answer. Word them like these:\n"
            + "\n".join([*lines, *(["- search the web for the newest sodium-ion battery factories"] if web is not None else []), "- convert 5 bar to psi"])
            + "\nWhen you need nothing of this, answer at once.")


# ---------------------------------------------------------------- after
_NUM = r"[-−]?\d[\d,]*(?:\.\d+)?(?:\s?(?:e|[×x*·]\s?10\^?)\s?[-−]?\{?\d+\}?)?"
_SUM = re.compile(rf"(?<![\w.^/*×÷+(=·-])(?P<sum>{_NUM}(?:\s*[×x*·/÷+−-]\s*{_NUM})+)\s*(?:=|≈)\s*(?P<got>{_NUM})(?!\s*(?:\d|\.\d|[\^/*×÷·]|[+−-]\s*\d|x\s*\d|%))")
_DO = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _value(node: ast.AST) -> float:
    """Work out a sum of plain numbers.

    Args:
        node (ast.AST): The sum.

    Returns:
        float: Its value.

    Raises:
        ValueError: When it holds something else.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_value(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _DO:
        return _DO[type(node.op)](_value(node.left), _value(node.right))
    raise ValueError("not a sum")


def _plain_number(text: str) -> str:
    """A number as Python reads it.

    Args:
        text (str): Such as "2,400" or "2 × 10^5".

    Returns:
        str: Such as "2400" or "2e5".
    """
    return re.sub(r"\s?(?:e|[×x*·]\s?10\^?)\s?(-?)\{?(\d+)\}?$", r"e\1\2", text.replace(",", "").replace("−", "-").strip()) if re.search(r"e|10\^", text) else text.replace(",", "").replace("−", "-").strip()


def wrong_sums(text: str) -> list[tuple[str, str]]:
    """The sums in a text that don't come out.

    Args:
        text (str): The answer of a model.

    Returns:
        list[tuple[str, str]]: The sum as it stands, and the right result. Sums with units between the numbers aren't judged, because there
            a factor may be hidden in the units.
    """
    out = []
    for m in _SUM.finditer(text):
        try:
            said = re.sub(_NUM, lambda n: _plain_number(n[0]), m["sum"])
            said = re.sub(r"[×x·]", "*", said).replace("÷", "/").replace("−", "-")
            right, got = _value(ast.parse(said.strip(), mode="eval").body), float(_plain_number(m["got"]))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            continue
        digits = len(re.sub(r"\D", "", re.split(r"e|[×x*·]", m["got"])[0]).lstrip("0")) or 1
        room = max(abs(right) * 0.01, 0.6 * 10 ** (len(str(int(abs(right) or 1))) - digits) if digits < 3 else 0)     # "about 20" for 19.6 is fine
        if abs(right - got) > room + 1e-12:
            out.append((m[0].strip(), f"{right:.6g}"))
    return out


def plain(text: str) -> str:
    """An answer without formula marks and headings, so that it can be read and spoken.

    Args:
        text (str): As the model wrote it.

    Returns:
        str: The same words.
    """
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(parts), 2):                                      # code stays as it is
        t = re.sub(r"\$\$(.+?)\$\$", r"\1", parts[i], flags=re.S)
        t = re.sub(r"\$([^$\n]*[\\^_=][^$\n]*|[A-Za-z])\$", r"\1", t)          # a formula; "$5 and $7" are prices
        t = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", t)
        t = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", t)
        t = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", t)
        for a, b in (("\\times", "×"), ("\\cdot", "·"), ("\\approx", "≈"), ("\\leq", "≤"), ("\\geq", "≥"), ("\\le", "≤"), ("\\ge", "≥"), ("\\pm", "±"), ("\\pi", "π"), ("\\sigma", "σ"), ("\\tau", "τ"), ("\\eta", "η"), ("\\rho", "ρ"), ("\\mu", "μ"), ("\\Delta", "Δ"), ("\\alpha", "α"), ("\\circ", "°"), ("\\,", " "), ("\\;", " ")):
            t = re.sub(re.escape(a) + (r"(?![A-Za-z])" if a[-1].isalpha() else ""), b, t)
        t = re.sub(r"\\[\[\]()]", "", t)
        t = re.sub(r"^#{1,6} +", "", t, flags=re.M).replace("**", "")
        parts[i] = t
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def _whole(text: str) -> str:
    """An answer without a last sentence that was cut off.

    Args:
        text (str): The answer.

    Returns:
        str: Up to the last finished sentence; unchanged when it ends well or is short.
    """
    t = text.rstrip()
    if len(t) < 400 or re.search(r"[.!?:;)\]}\"'”`।*|]$", t):
        return t
    cut = max(t.rfind(". "), t.rfind(".\n"), t.rfind("! "), t.rfind("? "), t.rfind("।"))
    return t[:cut + 1] if cut > len(t) * 0.6 else t


# ---------------------------------------------------------------- the last exchange, for "and why is that?"
_last: dict[str, Any] = {}
_lock = threading.Lock()


def follows(question: str, turn: int, asker: str = "") -> bool:
    """Whether a question leans on the answer that a model on the internet gave just before, and on nothing else.

    Args:
        question (str): Such as "and for aluminium?".
        turn (int): The number of this request.
        asker (str): Who asks. Defaults to ``''``.

    Returns:
        bool: True only directly after that answer, within ten minutes, for a short question that says nothing about you.
    """
    with _lock:
        have = dict(_last)
    return bool(have) and have["turn"] == turn - 1 and have["asker"] == asker and time.monotonic() - have["at"] < 600 and not cloud_gate.stays(question, after=True)


def forget() -> None:
    """Drop the last exchange."""
    with _lock:
        _last.clear()


# ---------------------------------------------------------------- all together
def answer(question: str, *, only: str = "", agreed: bool = False, style: str = "", rules: str = "", most: int = 900, timeout: float = 20.0, follow: bool = False, turn: int = 0, asker: str = "") -> Aided:
    """Have a model on the internet answer, with everything Hestia can add.

    Args:
        question (str): Your question.
        only (str): One service, when you named it. Defaults to ``''``.
        agreed (bool): You saw the question and said yes although it holds something of yours. Then nothing is looked up, because you agreed
            to one receiver only. Defaults to ``False``.
        style (str): How long and in what form. Defaults to ``''``.
        rules (str): What you taught Hestia about good answers, one rule a line; rules that tell something about you stay out. Defaults to ``''``.
        most (int): Tokens of the answer. Defaults to ``900``.
        timeout (float): Seconds for each service. Defaults to ``20.0``.
        follow (bool): Whether it leans on the last answer, which is then sent again. Defaults to ``False``.
        turn (int): The number of this request. Defaults to ``0``.
        asker (str): Who asks. Defaults to ``''``.

    Returns:
        Aided: The answer, who gave it, and what Hestia did.

    Raises:
        free_models.Private: When it holds something of yours and you didn't agree.
        NoAnswer: When none answers.
    """
    if not agreed and (what := cloud_gate.holds(question)):
        raise free_models.Private(f"I didn't send that, because it holds {what}")
    helped: list[str] = []
    found: list[str] = []
    talk = ""
    if follow:
        with _lock:
            talk = f"\n\nJust before, I asked: {_last.get('question', '')}\nYou answered: {_last.get('text', '')[:1500]}"
    if not agreed and _NEW.search(question) and not follow:
        now = fetch([f"search the web for {question}"])[0]
        if now[2]:
            helped.append(now[1])
            found.append(fence(now[2], "a web search made just now", 2600))
    good = [r for r in rules.splitlines() if r.strip() and not cloud_gate.about_you(r)]
    task = "\n".join(x for x in (f"Today is {datetime.now():%A, %d %B %Y}.", kind(question), style or "Answer in plain text without tables and without LaTeX, in the language of the question.",
                                  "Say so when you aren't sure. Never invent a source or a number.", *(["Rules for good answers:", *good] if good else [])) if x)

    def prompt(last: bool) -> str:
        """The whole text for the model.

        Args:
            last (bool): Whether it has to answer now.

        Returns:
            str: The task, what was found, and the question.
        """
        have = "\n\nI looked this up or worked it out just now. It is newer and more exact than your memory, so use it where it bears on the question:\n" + "\n".join(found) if found else ""
        return task + talk + have + ("" if last or agreed else _menu(question)) + ("\n\nAnswer now; don't ask for anything else." if last and found else "") + f"\n\nQuestion: {question}"

    def ask(text: str, service: str = only) -> tuple[str, str]:
        """Send it.

        Args:
            text (str): The prompt.
            service (str): One service, or "". Defaults to ``only``.

        Returns:
            tuple[str, str]: The answer and who gave it.
        """
        return free_models.ask(text, only=service, most=most, timeout=timeout, agreed=agreed)

    try:
        out, who = ask(prompt(False))
        if not agreed and (wishes := [m["r"] for m in _ASKS.finditer(out)]):
            for request, how, got in fetch(wishes):
                if cloud_gate.holds(f"{request} {got}"):
                    continue
                if got:
                    helped.append(how)
                found.append(f"{request}:\n{got[:2600] if how in _OWN else fence(got, how, 2600)}" if got else f"{request}: nothing found. Answer without it and say what is uncertain.")
            out, who = ask(prompt(True))
            out = _ASKS.sub("", out).strip()                                # it asks again although it may not
            if not out:
                raise ValueError("the model gave no answer")
        if bad := wrong_sums(out):
            helped.append("checked sums")
            slips = "; ".join(f"\"{s}\" should be {r}" for s, r in bad[:5])
            try:
                again = ask(prompt(True) + f"\n\nYour draft:\n{out}\n\nThese results in it are wrong: {slips}. Write the whole answer again with them and everything that follows from them corrected. Don't mention the correction.")[0]
                out = again if again and not _ASKS.search(again) and len(wrong_sums(again)) < len(bad) else out
            except ValueError as exc:
                logger.info("The sums couldn't be corrected by the model (%s).", exc)
            if left := wrong_sums(out):
                out += "\n(I worked this out again: " + "; ".join(f"{s} should be {r}" for s, r in left[:3]) + ".)"
    except free_models.Private:
        raise
    except ValueError as exc:
        raise NoAnswer(str(exc), "\n".join(found)) from exc
    out = plain(_whole(out))
    if "web search" in helped:
        sites = list(dict.fromkeys(re.findall(r"\(([\w-]+(?:\.[\w-]+)+)(?:, [^)]*)?\)$", "\n".join(found), re.M)))[:3]
        out += f"\nLooked up at: {', '.join(sites)}." if sites else ""
    with _lock:
        _last.clear()
        if not agreed:
            _last.update(question=question, text=out, turn=turn, asker=asker, at=time.monotonic())
    return Aided(out, who, list(dict.fromkeys(helped)), "\n".join(found))
