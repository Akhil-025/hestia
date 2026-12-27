"""
The calculator framework: a calculator declares its parameters (dimension + the words people use for them), and
``solve`` works out from plain English which number is which.

    "cantilever 2 m long, 5 kN at the tip, 50x100 mm steel"
      -> length = 2 m (dimension L, 'long' follows it), load = 5 kN (only force), section 50x100 mm, material S235

Numbers are matched to parameters by the words just before or after them; a number with a unit no word claims goes
to the first required parameter of that dimension. A missing required value produces a question that names exactly
what is missing, with an example. Parameters can also arrive as NLU entities ({"length": "2 m"}).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from . import materials as mats
from .units import Quantity, find_dims, find_quantities, fmt, parse_quantity


class MissingInput(Exception):
    """Raised by a calculator that needs one of several alternative inputs."""


@dataclass
class Param:
    """Param record."""
    name: str
    dims: tuple
    words: str = ""                 # regex alternatives, e.g. r"length|long|span"
    required: bool = False
    default: Any = None
    label: str = ""                 # what to call it when asking
    percent: bool = False           # bare 20 means 20%
    positional: bool = False        # may take an unlabelled number of its dimension


@dataclass
class Calc:
    """Calc record."""
    name: str
    title: str
    domain: str                     # mech | fluids | mfg
    keys: list                      # regexes that identify the calculator
    params: list
    fn: Callable[["Ctx"], dict]
    example: str = ""
    weight: float = 1.0


@dataclass
class Ctx:
    """Ctx record."""
    text: str
    p: dict
    material: Optional[mats.Material]
    dims: list                      # [([vals], start, end, imperial)]
    imperial: bool
    found: dict = field(default_factory=dict)

    def has(self, *names) -> bool:
        """Return whether there is so.

        Args:
            *names: The names to try, in this order.

        Returns:
            bool: True if there is so, otherwise False.
        """
        return all(self.p.get(n) is not None for n in names)

    def word(self, rx: str) -> bool:
        """Whether a pattern occurs in the request.

        Args:
            rx (str): The pattern to look for.

        Returns:
            bool: True if a pattern occurs in the request, otherwise False.
        """
        return re.search(rx, self.text, re.I) is not None

    def f(self, value, dim, n=4) -> str:
        """Write a value with its unit, in your system.

        Args:
            value: The value to work on.
            dim: What the unit measures, such as ``length``.
            n (int): How many digits count. Defaults to ``4``.

        Returns:
            str: A value with its unit.
        """
        return fmt(value, dim, self.imperial, n)


REGISTRY: list[Calc] = []


def register(calc: Calc) -> Calc:
    """Add a calculation to the list that requests are matched with.

    Args:
        calc (Calc): The calculation to add.

    Returns:
        Calc: The ``Calc``.
    """
    REGISTRY.append(calc)
    return calc


def detect(text: str, domain: Optional[str] = None) -> Optional[Calc]:
    """Find the calculation that a request fits best.

    Args:
        text (str): The text to work on.
        domain (Optional[str]): The field, such as ``fluids``; None looks in all.

    Returns:
        Optional[Calc]: The calculation that a request fits best.
    """
    t = text or ""
    best, best_score = None, 0.0
    for c in REGISTRY:
        hits = sum(1 for k in c.keys if re.search(k, t, re.I))
        if not hits:
            continue
        score = hits * c.weight + (0.5 if domain and c.domain == domain else 0)
        if score > best_score:
            best, best_score = c, score
    return best


def _material_spans(text: str) -> list[tuple[int, int]]:
    """Mark where materials are named, so that "6061" isn't read as a number.

    Args:
        text (str): The text to work on.

    Returns:
        list[tuple[int, int]]: The entries, each a ``tuple``.
    """
    spans = []
    low = text.lower()
    for name in mats._BY_NAME:
        if any(ch.isdigit() for ch in name):
            for m in re.finditer(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])", low):
                spans.append((m.start(), m.end()))
    # thread sizes, fits, grades: M10, H7/g6, 8.8, 10.9 grade, N7, IT7
    for m in re.finditer(r"\b(?:M\d+(?:\.\d+)?(?:\s?[x×]\s?\d+(?:\.\d+)?)?|[A-Za-z]{1,2}\d{1,2}/[a-z]{1,2}\d{1,2}|"
                         r"(?:class|grade|property class)\s*\d+(?:\.\d+)?|\d{1,2}\.\d(?=\s*(?:grade|bolt|class|screw))|"
                         r"IT\d{1,2}|N\d{1,2}\b|#\d+-\d+|\d+/\d+-\d+)", text):
        spans.append((m.start(), m.end()))
    return spans


def extract(params: list[Param], text: str, entities: Optional[dict] = None) -> tuple[dict, dict]:
    """(values by param name in SI, raw Quantity by name).

    Args:
        params (list[Param]): The details to send along.
        text (str): The text to work on.
        entities (Optional[dict]): Entities the NLU extracted for this request. Optional.

    Returns:
        tuple[dict, dict]: The parsed value.
    """
    entities = entities or {}
    vals: dict[str, Any] = {}
    found: dict[str, Quantity] = {}
    by_name = {p.name: p for p in params}
    for k, v in entities.items():
        p = by_name.get(k)
        if p is None or v in (None, ""):
            continue
        q = parse_quantity(v)
        if q is None:
            continue
        if q.dim == "1" and p.dims[0] != "1":
            from .units import _SI_DISPLAY
            unit = {"L": "mm", "F": "N", "P": "MPa", "E": "N·m", "Fl": "N/m", "temp": "C"}.get(p.dims[0], "")
            q = parse_quantity(v, unit) or q
        if q.dim in p.dims or (q.dim == "temp" and "dT" in p.dims):
            vals[k] = q.delta if (q.dim == "temp" and "dT" in p.dims) else q.value
            found[k] = q
    skip = _material_spans(text)
    dim_spans = [(s, e) for _, s, e, _ in find_dims(text)]
    qs = [q for q in find_quantities(text)
          if not any(s <= q.start < e for s, e in skip + dim_spans)]
    taken = set(vals)
    used: set[int] = set()
    for i, q in enumerate(qs):
        prev_end = qs[i - 1].end if i else 0
        next_start = qs[i + 1].start if i + 1 < len(qs) else len(text)
        before = text[max(prev_end, q.start - 40):q.start].lower()
        after = text[q.end:min(next_start, q.end + 28)].lower()
        best, best_score = None, 0.0
        for p in params:
            if p.name in taken or not p.words:
                continue
            ok_dim = q.dim in p.dims or (q.dim == "temp" and "dT" in p.dims) or \
                (q.dim == "1" and (p.dims[0] == "1" or p.percent))
            # a unitless number may still fill a dimensioned parameter if its word is right there ("length 2000")
            loose = q.dim == "1" and p.dims[0] not in ("1",)
            if not ok_dim and not loose:
                continue
            score = 0.0
            mb = list(re.finditer(rf"(?:{p.words})", before, re.I))
            if mb:
                score = 2.0 + mb[-1].end() / 100.0        # nearer the number scores higher
            elif re.match(rf"\s*(?:{p.words})", after, re.I):
                score = 1.5
            elif re.match(rf"\s*[\w-]+\s+(?:{p.words})", after, re.I):
                score = 1.0             # one word in between: "20 mm face width", "8 active coils"
            if loose and score < 2.0:
                continue
            if score > best_score:
                best, best_score = p, score
        if best is not None:
            vals[best.name] = _value(best, q)
            found[best.name] = q
            taken.add(best.name)
            used.add(i)
    def fits(p, q):
        """Whether a quantity can be the value of a detail.

        Args:
            p: The input that the formula needs.
            q: The search query.

        Returns:
            The value of ``q.dim in p.dims or (q.dim == 'temp' and 'dT' in p.dims)``.
        """
        return q.dim in p.dims or (q.dim == "temp" and "dT" in p.dims)

    for i, q in enumerate(qs):      # positional pass: unit-bearing numbers no word claimed
        if i in used or q.dim == "1" and not any(p.positional and p.dims[0] == "1" for p in params):
            continue
        for p in params:
            if p.name in taken:
                continue
            # unambiguous: the only parameter of this calculator that takes this dimension
            only = q.dim != "1" and sum(1 for o in params if fits(o, q)) == 1
            if fits(p, q) and (p.required or p.positional or only):
                vals[p.name] = _value(p, q)
                found[p.name] = q
                taken.add(p.name)
                break
    for p in params:
        if p.name not in vals and p.default is not None:
            vals[p.name] = p.default
    return vals, found


def _value(p: Param, q: Quantity):
    """The value of a quantity in basic units; for a difference in temperature the difference.

    Args:
        p (Param): The input that the formula needs.
        q (Quantity): The search query.

    Returns:
        The value of a quantity in basic units; for a difference in temperature the difference.
    """
    if q.dim == "temp":
        return q.delta if "dT" in p.dims else q.value
    if q.dim == "1" and p.dims[0] != "1" and not p.percent:
        # unitless but labelled: assume the engineer's default unit for that dimension
        default = {"L": 1e-3, "F": 1.0, "P": 1e6, "E": 1.0, "Fl": 1.0, "Vel": 1.0, "rpm": 2 * 3.141592653589793 / 60,
                   "W": 1.0, "M": 1.0, "A": 1e-6, "L4": 1e-12, "D": 1.0, "ang": 3.141592653589793 / 180}
        return q.number * default.get(p.dims[0], 1.0)
    if p.percent and q.dim == "1":
        return q.value if q.unit else (q.number / 100 if q.number > 1 else q.number)
    return q.value


@dataclass
class Outcome:
    """Outcome record."""
    text: str
    data: dict
    calc: Optional[str] = None
    missing: Optional[list] = None
    clarify: bool = False


_PENDING: dict[str, Any] = {}


def solve(text: str, entities: Optional[dict] = None, domain: Optional[str] = None, calc: Optional[Calc] = None,
          pending: Optional[dict] = None) -> Optional[Outcome]:
    """Run the calculator *text* asks for. None when no calculator matches. *pending* (a dict owned by the caller)
    remembers a calculation that was missing inputs, so "the load is 5 kN" can finish it.

    Args:
        text (str): The text.
        entities (Optional[dict]): Entities the NLU extracted for this request. Optional.
        domain (Optional[str]): The field, such as ``fluids``; None looks in all.
        calc (Optional[Calc]): The calculation to use; found from the words when left out.
        pending (Optional[dict]): *pending* (a dict owned by the caller) remembers a calculation that was
            missing inputs, so "the load is 5 kN" can finish it. Optional.

    Returns:
        Optional[Outcome]: The ``Outcome``. None if ``calc is None``.

    Raises:
        MissingInput: If ``missing``.
    """
    entities = entities or {}
    if calc is None:
        name = entities.get("calc") or entities.get("calculation")
        calc = next((c for c in REGISTRY if name and c.name == str(name)), None) or detect(text, domain)
    prior_text = ""
    if calc is None and pending and time.time() - pending.get("t", 0) < 600:
        calc = next((c for c in REGISTRY if c.name == pending["calc"]), None)
        prior_text = pending.get("text", "")
    if calc is None:
        return None
    full = (prior_text + " ; " + text) if prior_text else text
    vals, found = extract(calc.params, full, entities)
    material = mats.find(entities.get("material") or "") or mats.find(full)
    imperial = any(q.imperial for q in found.values()) or any(d[3] for d in find_dims(full))
    ctx = Ctx(full, vals, material, find_dims(full), imperial, found)
    missing = [p for p in calc.params if p.required and vals.get(p.name) is None]
    try:
        if missing:
            raise MissingInput(", ".join(p.label or p.name for p in missing))
        res = calc.fn(ctx)
    except MissingInput as exc:
        if pending is not None:
            pending.update({"calc": calc.name, "text": full, "t": time.time()})
        return Outcome(f"For {calc.title} I still need: {exc}." + (f" For example: \"{calc.example}\"." if calc.example else ""),
                       {"calc": calc.name, "missing": str(exc)}, calc.name, [str(exc)], True)
    except ZeroDivisionError:
        return Outcome(f"Those values make {calc.title} divide by zero; check them.", {"calc": calc.name}, calc.name)
    except ValueError as exc:
        return Outcome(f"{calc.title}: {exc}.", {"calc": calc.name, "error": str(exc)}, calc.name)
    if pending is not None:
        pending.clear()
    data = dict(res.get("data", {}))
    data["calc"] = calc.name
    data["inputs"] = {k: v for k, v in vals.items() if isinstance(v, (int, float))}
    if material:
        data["material"] = material.name
    return Outcome(res["text"], data, calc.name)


def need_material_or(ctx: Ctx, value_name: str, attr: str, label: str):
    """The value the user gave, else the material's property, else ask.

    Args:
        ctx (Ctx): Conversation context (recent turns, user details and similar).
        value_name (str): What is missing, in words.
        attr (str): Attribute name.
        label (str): Label text.

    Returns:
        The value the user gave, else the material's property, else ask.

    Raises:
        MissingInput: When nothing above fits.
    """
    v = ctx.p.get(value_name)
    if v is not None:
        return v
    if ctx.material is not None and getattr(ctx.material, attr) is not None:
        return getattr(ctx.material, attr)
    raise MissingInput(f"{label} (or name the material, e.g. 'steel', '6061 aluminium')")
