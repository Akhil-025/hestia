"""
modules/pluto/rules.py

The dated Indian tax and scheme figures that Pluto's calculators use, kept in config/india_rules.yaml so that a change in the
law is a data edit, not a code change. This module:

  * holds the built-in DEFAULTS (identical to the YAML shipped in the repo; a test checks they agree),
  * loads the YAML (path from the HESTIA_INDIA_RULES environment variable, else config/india_rules.yaml),
  * validates each section and falls back to the default for any section that is missing or invalid, logging a warning,
  * knows when the figures are due for review, so replies can say so (``stale_note``).

The calculators read ``RULES`` once when they are imported, so a change to the file takes effect on the next start.
"""
from __future__ import annotations

import copy
import functools
import math
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

from .logging_config import get_logger

logger = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "config" / "india_rules.yaml"
ENV_VAR = "HESTIA_INDIA_RULES"

_CII = {2001: 100, 2002: 105, 2003: 109, 2004: 113, 2005: 117, 2006: 122, 2007: 129, 2008: 137, 2009: 148, 2010: 167,
        2011: 184, 2012: 200, 2013: 220, 2014: 240, 2015: 254, 2016: 264, 2017: 272, 2018: 280, 2019: 289, 2020: 301,
        2021: 317, 2022: 331, 2023: 348, 2024: 363, 2025: 376, 2026: 384}

DEFAULTS: dict[str, Any] = {
    "meta": {"financial_year": "2026-27", "as_of": date(2026, 12, 15), "review_by": date(2027, 4, 1)},
    "income_tax": {
        "cess": 0.04,
        "new_regime": {"standard_deduction": 75000, "rebate_limit": 1200000, "rebate_max": 60000,
                       "slabs": [[400000, 0.0], [800000, 0.05], [1200000, 0.10], [1600000, 0.15], [2000000, 0.20],
                                 [2400000, 0.25], [None, 0.30]]},
        "old_regime": {"standard_deduction": 50000, "rebate_limit": 500000, "rebate_max": 12500,
                       "slabs": [[250000, 0.0], [500000, 0.05], [1000000, 0.20], [None, 0.30]]},
        "surcharge": {"bands": [[5000000, 0.10], [10000000, 0.15], [20000000, 0.25], [50000000, 0.37]],
                      "new_regime_cap": 0.25},
    },
    "capital_gains": {
        "equity": {"long_term_months": 12, "stcg_rate": 0.20, "ltcg_rate": 0.125, "ltcg_exemption": 125000},
        "other": {"long_term_months": 24, "ltcg_rate": 0.125},
        "indexation_cutoff": date(2024, 7, 23),
        "indexation_rate": 0.20,
        "debt_fund_cutoff": date(2023, 4, 1),
        "cii": dict(_CII),
    },
    "reinvestment": {"house_cap": 100000000, "bonds_cap": 5000000, "bonds_months": 6, "bonds_lockin_years": 5,
                     "buy_before_years": 1, "buy_after_years": 2, "construct_years": 3},
    "losses": {"carry_forward_years": 8},
    "deductions": {"limit_80c": 150000, "limit_nps_1b": 50000,
                   "hra": {"metro_pct": 50, "non_metro_pct": 40, "rent_less_pct_of_basic": 10}},
    "schemes": {"ppf": {"annual_cap": 150000, "default_rate": 7.1},
                "epf": {"default_rate": 8.25, "eps_rate": 0.0833, "eps_wage_cap": 15000},
                "gratuity": {"exempt_limit": 2000000},
                "professional_tax_default": 2500},
    "advance_tax": {"minimum": 10000, "instalments": [[6, 15, 0.15], [9, 15, 0.45], [12, 15, 0.75], [3, 15, 1.0]]},
}


# --------------------------------------------------------------------------- validation

def _num(v: Any, lo: float = 0.0, hi: float = 1e12) -> bool:
    """Whether a value is a number within limits.

    Args:
        v (Any): The value.
        lo (float): The least allowed value. Defaults to ``0.0``.
        hi (float): The greatest allowed value. Defaults to ``1000000000000.0``.

    Returns:
        bool: True if a value is a number within limits, otherwise False.
    """
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi


def _slabs_ok(v: Any) -> bool:
    """Whether tax slabs are complete and in order.

    Args:
        v (Any): The value.

    Returns:
        bool: True if tax slabs are complete and in order, otherwise False.
    """
    if not isinstance(v, list) or not 2 <= len(v) <= 12:
        return False
    last = 0.0
    for k, row in enumerate(v):
        if not (isinstance(row, (list, tuple)) and len(row) == 2 and _num(row[1], 0, 1)):
            return False
        upper = row[0]
        if k == len(v) - 1:
            if upper is not None:
                return False
        else:
            if not _num(upper, 1) or upper <= last:
                return False
            last = upper
    return True


def _regime_ok(r: Any) -> bool:
    """Whether a tax regime is complete.

    Args:
        r (Any): The tax regime.

    Returns:
        bool: True if a tax regime is complete, otherwise False.
    """
    return (isinstance(r, dict) and _num(r.get("standard_deduction")) and _num(r.get("rebate_limit"))
            and _num(r.get("rebate_max")) and _slabs_ok(r.get("slabs")))


def _income_tax_ok(s: Any) -> bool:
    """Whether the income tax part of the rules is complete.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the income tax part of the rules is complete, otherwise False.
    """
    if not (isinstance(s, dict) and _num(s.get("cess"), 0, 0.2) and _regime_ok(s.get("new_regime"))
            and _regime_ok(s.get("old_regime"))):
        return False
    sc = s.get("surcharge")
    if not (isinstance(sc, dict) and _num(sc.get("new_regime_cap"), 0, 1)):
        return False
    bands = sc.get("bands")
    if not (isinstance(bands, list) and 1 <= len(bands) <= 8):
        return False
    last = 0
    for row in bands:
        if not (isinstance(row, (list, tuple)) and len(row) == 2 and _num(row[0], 1) and row[0] > last and _num(row[1], 0, 1)):
            return False
        last = row[0]
    return True


def _capital_gains_ok(s: Any) -> bool:
    """Whether the capital gains part of the rules is complete.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the capital gains part of the rules is complete, otherwise False.
    """
    if not isinstance(s, dict):
        return False
    eq, ot, cii = s.get("equity"), s.get("other"), s.get("cii")
    if not (isinstance(eq, dict) and _num(eq.get("long_term_months"), 0, 600) and _num(eq.get("stcg_rate"), 0, 1)
            and _num(eq.get("ltcg_rate"), 0, 1) and _num(eq.get("ltcg_exemption"))):
        return False
    if not (isinstance(ot, dict) and _num(ot.get("long_term_months"), 0, 600) and _num(ot.get("ltcg_rate"), 0, 1)):
        return False
    if not (isinstance(s.get("indexation_cutoff"), date) and isinstance(s.get("debt_fund_cutoff"), date)
            and _num(s.get("indexation_rate"), 0, 1)):
        return False
    if not (isinstance(cii, dict) and len(cii) >= 2):
        return False
    prev = 0
    for y in sorted(cii):
        if not (isinstance(y, int) and 1990 <= y <= 2100 and _num(cii[y], 1, 100000) and cii[y] > prev):
            return False
        prev = cii[y]
    return True


def _deductions_ok(s: Any) -> bool:
    """Whether the deductions part of the rules is complete.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the deductions part of the rules is complete, otherwise False.
    """
    h = s.get("hra") if isinstance(s, dict) else None
    return (isinstance(s, dict) and _num(s.get("limit_80c")) and _num(s.get("limit_nps_1b")) and isinstance(h, dict)
            and _num(h.get("metro_pct"), 0, 100) and _num(h.get("non_metro_pct"), 0, 100)
            and _num(h.get("rent_less_pct_of_basic"), 0, 100))


def _schemes_ok(s: Any) -> bool:
    """Whether the part on savings schemes is complete.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the part on savings schemes is complete, otherwise False.
    """
    if not isinstance(s, dict):
        return False
    p, e, g = s.get("ppf"), s.get("epf"), s.get("gratuity")
    return (isinstance(p, dict) and _num(p.get("annual_cap")) and _num(p.get("default_rate"), 0, 60)
            and isinstance(e, dict) and _num(e.get("default_rate"), 0, 60) and _num(e.get("eps_rate"), 0, 1)
            and _num(e.get("eps_wage_cap")) and isinstance(g, dict) and _num(g.get("exempt_limit"))
            and _num(s.get("professional_tax_default")))


def _advance_tax_ok(s: Any) -> bool:
    """Answer requests such as "when is my advance tax due, estimated tax 2 lakh".

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True for yes, False for no.
    """
    if not (isinstance(s, dict) and _num(s.get("minimum"))):
        return False
    rows = s.get("instalments")
    if not (isinstance(rows, list) and len(rows) == 4):
        return False
    last = 0.0
    for r in rows:
        if not (isinstance(r, (list, tuple)) and len(r) == 3 and _num(r[0], 1, 12) and _num(r[1], 1, 28)
                and _num(r[2], 0, 1) and r[2] > last):
            return False
        last = r[2]
    return last == 1.0


def _reinvestment_ok(s: Any) -> bool:
    """Whether the part on reinvested gains is complete.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the part on reinvested gains is complete, otherwise False.
    """
    if not isinstance(s, dict):
        return False
    return (_num(s.get("house_cap"), 1) and _num(s.get("bonds_cap"), 1) and _num(s.get("bonds_months"), 1, 60)
            and _num(s.get("bonds_lockin_years"), 0, 30) and _num(s.get("buy_before_years"), 0, 10)
            and _num(s.get("buy_after_years"), 0, 10) and _num(s.get("construct_years"), 0, 10))


def _losses_ok(s: Any) -> bool:
    """Whether the part on losses is complete.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the part on losses is complete, otherwise False.
    """
    return isinstance(s, dict) and _num(s.get("carry_forward_years"), 1, 30)


def _meta_ok(s: Any) -> bool:
    """Whether the rules say for which year they are and when to review them.

    Args:
        s (Any): This part of the rules.

    Returns:
        bool: True if the rules say for which year they are and when to review them, otherwise
            False.
    """
    return (isinstance(s, dict) and isinstance(s.get("financial_year"), str)
            and isinstance(s.get("as_of"), date) and isinstance(s.get("review_by"), date))


_VALIDATORS = {"meta": _meta_ok, "income_tax": _income_tax_ok, "capital_gains": _capital_gains_ok,
               "deductions": _deductions_ok, "schemes": _schemes_ok, "advance_tax": _advance_tax_ok,
               "reinvestment": _reinvestment_ok, "losses": _losses_ok}


# --------------------------------------------------------------------------- loading

def resolve_path(path: Optional[os.PathLike] = None) -> Path:
    """The file with the tax rules.

    Args:
        path (Optional[os.PathLike]): Filesystem path to work on. Optional.

    Returns:
        Path: The file with the tax rules.
    """
    return Path(path) if path else Path(os.environ.get(ENV_VAR) or DEFAULT_PATH)


def load_rules(path: Optional[os.PathLike] = None) -> tuple[dict, list[str]]:
    """Return (rules, problems). Problems lists every section that was missing or invalid and fell back to its default.

    Args:
        path (Optional[os.PathLike]): Filesystem path to work on. Optional.

    Returns:
        tuple[dict, list[str]]: In this order: ``rules`` and ``problems``.

    Raises:
        ValueError: If ``not isinstance(raw, dict)``.
    """
    rules = copy.deepcopy(DEFAULTS)
    problems: list[str] = []
    p = resolve_path(path)
    if not p.exists():
        return rules, [f"{p} not found; using built-in defaults"]
    try:
        import yaml
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("top level is not a mapping")
    except Exception as exc:
        return rules, [f"{p} could not be read ({exc}); using built-in defaults"]
    for name, check in _VALIDATORS.items():
        section = raw.get(name)
        if section is None:
            problems.append(f"section '{name}' missing; using the built-in default")
        elif not check(section):
            problems.append(f"section '{name}' is invalid; using the built-in default")
        else:
            rules[name] = section
    return rules, problems


def _load_at_import() -> dict:
    """Read the tax rules at the start, and warn about mistakes in them.

    Returns:
        dict: The tax rules at the start.
    """
    rules, problems = load_rules()
    for msg in problems:
        logger.warning("india_rules: %s", msg)
    return rules


RULES: dict = _load_at_import()


# --------------------------------------------------------------------------- helpers

def slabs(rows: list) -> tuple[tuple[float, float], ...]:
    """[[upper, rate], ..., [None, rate]] -> ((upper, rate), ..., (inf, rate)).

    Args:
        rows (list): Database rows.

    Returns:
        tuple[tuple[float, float], ...]: The values, in a fixed order: ``tuple[float, float]``.
    """
    return tuple((math.inf if u is None else float(u), float(r)) for u, r in rows)


def pct(rate: float) -> str:
    """0.125 -> '12.5%', 0.2 -> '20%'.

    Args:
        rate (float): Rate (as a fraction unless noted).

    Returns:
        str: The text.
    """
    return f"{rate * 100:g}%"


def stale_note(today: date, rules: Optional[dict] = None) -> Optional[str]:
    """A sentence to add to tax replies once the figures are due for review, else None.

    Args:
        today (date): Today's date (injectable for tests).
        rules (Optional[dict]): Rules to apply. Optional.

    Returns:
        Optional[str]: A sentence to add to tax replies once the figures are due for review, else
            None.
    """
    meta = (rules or RULES)["meta"]
    if today >= meta["review_by"]:
        return (f"Note: these tax figures are for FY {meta['financial_year']} and were due for review on "
                f"{meta['review_by'].strftime('%d %b %Y')}, so they may be out of date; check the current rules.")
    return None


def status(today: date, rules: Optional[dict] = None) -> dict:
    """Say for which year the rules are and whether they should be reviewed.

    Args:
        today (date): Today's date (injectable for tests).
        rules (Optional[dict]): Rules to apply. Optional.

    Returns:
        dict: A dictionary with ``financial_year``, ``as_of``, ``review_by``, ``days_to_review``,
            ``stale`` and ``source``.
    """
    meta = (rules or RULES)["meta"]
    return {"financial_year": meta["financial_year"], "as_of": meta["as_of"].isoformat(),
            "review_by": meta["review_by"].isoformat(), "days_to_review": (meta["review_by"] - today).days,
            "stale": today >= meta["review_by"], "source": str(resolve_path())}


def dated_reply(method):
    """Decorator for a manager method whose answer rests on the figures in this file (tax slabs, rates, limits, dates).

    Once ``meta.review_by`` has passed, the reply gets ``stale_note`` appended so nobody files a return on last year's
    numbers without being told. Follow-up questions (confidence 0.5 or below) are left alone, and the decorator can never
    break the reply it wraps: any error inside it is logged and the original reply is returned.

    Args:
        method: The name of the method.

    Returns:
        What came out of it.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        """Add a note to the answer when the tax rules are due for review.

        Args:
            *args: Extra positional arguments, passed through.
            **kwargs: Extra keyword arguments, passed through.

        Returns:
            What the wrapped function gives.
        """
        reply = method(self, *args, **kwargs)
        try:
            if isinstance(reply, dict) and isinstance(reply.get("response"), str) and float(reply.get("confidence", 0)) > 0.5:
                today_fn = getattr(self, "_today", None)
                note = stale_note(today_fn() if callable(today_fn) else date.today())
                if note and note not in reply["response"]:
                    reply = {**reply, "response": reply["response"].rstrip() + "\n\n" + note}
        except Exception:
            logger.debug("dated_reply: could not add the review note", exc_info=True)
        return reply
    return wrapper


# --------------------------------------------------------------------------- command line

def _plain(v: Any) -> Any:
    """Turn dates into text, so that rules can be compared.

    Args:
        v (Any): The value.

    Returns:
        Any: The simple value.
    """
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, date):
        return v.isoformat()
    return v


def diff_from_defaults(rules: dict) -> list[str]:
    """Dotted paths whose value differs from the built-in DEFAULTS (what an edit of the YAML actually changed).

    Args:
        rules (dict): Rules to apply.

    Returns:
        list[str]: Dotted paths whose value differs from the built-in DEFAULTS (what an edit of the
            YAML actually changed).
    """
    out: list[str] = []

    def walk(a: Any, b: Any, path: str) -> None:
        """Go through both sets of rules and note the differences.

        Args:
            a (Any): The first set of rules.
            b (Any): The second set of rules.
            path (str): Filesystem path to work on.
        """
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b), key=str):
                walk(a.get(k), b.get(k), f"{path}.{k}" if path else str(k))
        elif _plain(a) != _plain(b):
            out.append(f"{path}: {_plain(b)!r} -> {_plain(a)!r}")
    walk(rules, DEFAULTS, "")
    return out


def main(argv: Optional[list] = None) -> int:
    """python -m modules.pluto.rules [check|show|diff] [--file PATH]

    Args:
        argv (Optional[list]): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The exit code: 0 when all went well.
    """
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="python -m modules.pluto.rules", description="Check Pluto's dated tax figures.")
    ap.add_argument("command", nargs="?", default="check", choices=("check", "show", "diff"))
    ap.add_argument("--file", default=None, help=f"rules file (default: ${ENV_VAR} or config/india_rules.yaml)")
    a = ap.parse_args(argv)
    rules, problems = load_rules(a.file)
    if a.command == "show":
        print(json.dumps(_plain(rules), indent=1, ensure_ascii=False))
        return 0
    if a.command == "diff":
        rows = diff_from_defaults(rules)
        print("\n".join(rows) if rows else "the file matches the built-in defaults")
        return 0
    s = status(date.today(), rules)
    print(f"{resolve_path(a.file)}: FY {s['financial_year']}, review due {s['review_by']} "
          f"({'OVERDUE' if s['stale'] else str(s['days_to_review']) + ' days left'})")
    for p in problems:
        print("problem:", p)
    if not problems:
        print("every section is valid")
    return 1 if (problems or s["stale"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
