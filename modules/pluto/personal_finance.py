"""

modules/pluto/personal_finance.py
Personal finance manager with improved error handling, caching, and LLM client.

"""


from __future__ import annotations

from core.money import money as _money

import json
import logging
import math
import re
from datetime import date, timedelta
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Dict, Union

import requests

from .config import PlutoConfig
from .db import PlutoDB, DatabaseManager
from .llm_client import LLMClient, OutputFormat
from .retry import retry
from .throttle import MONITOR
from .logging_config import get_logger
from .metrics import MetricsCollector
from .planning import MAX_AMOUNT, parse_amount
from core.free_apis import (
    FreeAPIError,
    convert_currency as _fa_convert_currency,
    fx_rate as _fa_fx_rate,
    sec_company_facts as _fa_sec_company_facts,
    sec_company_search as _fa_sec_company_search,
    fred_series_latest as _fa_fred_series_latest,
)

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CRYPTO_SLUG_MAP: dict[str, str] = {
    "bitcoin": "bitcoin", "btc": "bitcoin", "ethereum": "ethereum",
    "eth": "ethereum", "solana": "solana", "sol": "solana",
    "dogecoin": "dogecoin", "doge": "dogecoin", "bnb": "binancecoin",
    "usdt": "tether",
}

_CRYPTO_KEYWORDS: frozenset[str] = frozenset(
    {"bitcoin", "btc", "eth", "ethereum", "crypto", "solana", "sol",
     "usdt", "bnb", "doge", "dogecoin"}
)
_MUTUAL_FUND_KEYWORDS: frozenset[str] = frozenset(
    {"mutual fund", "sip", "nifty", "sensex", "index fund", "elss", "debt fund"}
)

_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Food":          ["groceries", "food", "restaurant", "lunch", "dinner", "breakfast", "coffee", "cafe", "eat", "swiggy", "zomato", "snack", "chai", "tea", "biryani", "milk", "vegetables", "fruit"],
    "Transport":     ["uber", "ola", "auto", "bus", "train", "metro", "petrol", "diesel", "fuel", "cab", "taxi", "flight", "parking"],
    "Shopping":      ["clothes", "amazon", "flipkart", "shirt", "shoes", "mall", "myntra"],
    "Health":        ["medicine", "doctor", "gym", "pharmacy", "hospital", "medical", "clinic"],
    "Entertainment": ["movie", "netflix", "spotify", "game", "concert", "theatre", "cinema"],
    "Bills":         ["electricity", "rent", "wifi", "internet", "phone", "recharge", "water bill", "gas bill", "emi"],
    "Education":     ["book", "course", "tuition", "college", "fees", "class"],
}

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_CATEGORIZE_PROMPT = """\
You are a finance assistant.
Categorize this expense: "{description}" (amount: {amount})

Respond with ONLY valid JSON:
{{"category": "one of: Food, Transport, Shopping, Health, Entertainment, Bills, Education, Other"}}

JSON only. No explanation."""

_ADVICE_PROMPT = """\
You are Pluto, a personal finance guru.
Here is the user's spending by category:
{breakdown}

Total spent: {total}

Pre-computed figures (use these exactly, do not do your own arithmetic):
{facts}

Give specific, actionable advice on:
1. Which category to cut first and how
2. The weekly budget target above
3. One habit change that will have the biggest impact

Mention ONLY the categories listed above; do not invent others (no Netflix,
Transportation, etc.). Keep it under 120 words. Be direct and practical."""

_REPORT_PROMPT = """\
You are Pluto, a personal finance guru.
Spending breakdown:
{breakdown}

Total: {total}
Number of transactions: {count}

Write a spending report with:
- WHERE the money is going (biggest categories)
- WHAT to cut and by how much
- HOW to track it going forward

Under 200 words. Practical and specific."""

# ---------------------------------------------------------------------------
# Domain Models
# ---------------------------------------------------------------------------

_ASSET_LEAD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:i\s+)?(?:track|watch|follow|monitor|add|log|record|bought|buy|invested|invest)\b\s*)+"
    r"(?:(?:an?|my|the|new)\s+)*(?:investments?\b|holdings?\b)?\s*(?:in|of|on|for|called|named)?\s*[:\-]?\s*", re.I)
_ASSET_TAIL_RE = re.compile(
    r"(?:'s|\u2019s)?\s+(?:live\s+|current\s+)?(?:share\s+|stock\s+|market\s+)?price\s*$|\s+(?:shares?|stocks?|units?|coins?)\s*$", re.I)
_BOUGHT_RE = re.compile(
    r"\b(?P<q>\d[\d,]*(?:\.\d+)?)\s+(?:shares?\s+of\s+|units?\s+of\s+|stocks?\s+of\s+)?(?P<n>[A-Za-z][\w&. '-]*?)"
    r"(?:\s+(?:shares?|units?|stocks?|coins?))?(?:\s+(?:at|@|for)\s+(?:rs\.?\s*|inr\s*|\u20b9\s*|\$\s*)?(?P<p>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s+(?:each|per\s+\w+|rupees?|rs))?)?\s*[.!]*\s*$", re.I)


def _clean_asset_name(text: str) -> str:
    """The asset itself, without the request around it: "track bitcoin's price" -> "bitcoin".

    Args:
        text (str): A name, or the whole request.

    Returns:
        str: The name; may be empty.
    """
    name = _ASSET_LEAD_RE.sub("", (text or "").strip(" .!?"), count=1)
    name = re.sub(r"^(?:the\s+)?(?:live\s+|current\s+)?(?:share\s+|stock\s+)?price\s+of\s+", "", name, flags=re.I)
    name = _ASSET_TAIL_RE.sub("", name.strip())
    return re.sub(r"(?:'s|\u2019s)$", "", name.strip()).strip(" .,:;")


def _parse_investment_text(raw: str) -> dict:
    """Name, quantity and buy price from a sentence like "bought 10 TCS at 3800".

    Args:
        raw (str): The user's words.

    Returns:
        dict: ``name`` (may be empty), ``quantity`` and ``price`` (None when not stated).
    """
    m = _BOUGHT_RE.search(raw or "")
    if m:
        price = m.group("p")
        return {"name": _clean_asset_name(m.group("n")), "quantity": float(m.group("q").replace(",", "")),
                "price": float(price.replace(",", "")) if price else None}
    return {"name": _clean_asset_name(raw), "quantity": None, "price": None}


@dataclass(frozen=True)
class LivePriceResult:
    """Live price result record."""
    price: Optional[float]
    error: str = ""

    @property
    def available(self) -> bool:
        """Whether a price was found.

        Returns:
            bool: True if a price was found, otherwise False.
        """
        return self.price is not None


class PlutoError(Exception):
    """Base exception for Pluto failures."""


class LivePriceFetchError(PlutoError):
    """Raised when a live price cannot be retrieved."""


class LivePriceUnknown(LivePriceFetchError):
    """The price source has no such name (HTTP 404). Asking again can't help."""


class LivePriceThrottled(LivePriceFetchError):
    """The price source answered HTTP 429. Not retried."""


# ---------------------------------------------------------------------------
# Module-level response helpers
# These are the canonical implementations. `engine.py` imports `_err`
# directly (it needs to build error responses before a PersonalFinanceManager
# instance exists), so it must be a plain module-level function rather than
# only living as a method on the class below.
# ---------------------------------------------------------------------------

def _ok(response: str, data: Optional[dict] = None, confidence: float = 0.9) -> dict:
    """Build a normal answer.

    Args:
        response (str): Response to inspect.
        data (Optional[dict]): Input data. Optional.
        confidence (float): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def _friendly_price_error(error: str) -> str:
    """A short, speakable reason for a failed price lookup. The full error (URLs, proxy and socket details) is
    already in the log; reading it aloud in voice mode helps nobody.

    Args:
        error (str): What went wrong.

    Returns:
        str: A short, speakable reason for a failed price lookup.
    """
    text = str(error or "")
    low = text.lower()
    if "429" in low or "throttl" in low or "rate limit" in low:
        return "the price service is rate-limiting requests; try again in a minute"
    if any(k in low for k in ("connection", "timed out", "timeout", "proxy", "resolve", "unreachable", "ssl")):
        return "the price service couldn't be reached"
    if "not found" in low or "no price" in low or "unknown" in low:
        return "no price found for that name"
    return text if len(text) <= 80 else "the price lookup failed"


def _err(response: str) -> dict:
    """Build an answer for something that didn't work.

    Args:
        response (str): Response to inspect.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": {}, "confidence": 0.0}


# ---------------------------------------------------------------------------
# Manager Class
# ---------------------------------------------------------------------------

class PersonalFinanceManager:
    """Personal finance manager."""
    def __init__(
        self,
        config: PlutoConfig,
        db_manager: Optional[DatabaseManager] = None,
        llm_client: Optional[LLMClient] = None,
        metrics: Optional[MetricsCollector] = None,
    ):
        """Initialise the ``PersonalFinanceManager``.

        Args:
            config (PlutoConfig): Configuration mapping.
            db_manager (Optional[DatabaseManager]): The money database. Optional.
            llm_client (Optional[LLMClient]): The language model. Optional.
            metrics (Optional[MetricsCollector]): Counts and times the calls. Optional.
        """
        self.config = config
        self.db_manager = db_manager or DatabaseManager(config)
        self.llm_client = llm_client or LLMClient(config)
        self.metrics = metrics or MetricsCollector()

        # Local SQLite. A relative config.db_path (the default is
        # "data/pluto/pluto.db") is anchored to the Hestia project root
        # rather than Path.resolve()'s implicit cwd — otherwise where the
        # expenses land depends on whether the process was launched via
        # `python main.py`, `python web_ui.py`, or the Telegram bot
        # subprocess, each of which may have a different working directory.
        if config.db_path.is_absolute():
            resolved_path = config.db_path
        else:
            project_root = Path(__file__).resolve().parents[2]
            resolved_path = (project_root / config.db_path).resolve()
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = PlutoDB(str(resolved_path))
        self._repair_investment_names()

        logger.info("PersonalFinanceManager ready (db=%s)", resolved_path)

    def _repair_investment_names(self) -> None:
        """Older versions could save a whole sentence as the holding ("bought 10 shares of tcs at 3800"), which has no price and
        counts as nothing. Read the name, number and price out of it.
        """
        try:
            for row in self.db.get_investments():
                if not re.match(r"\s*(?:i\s+)?(?:bought|buy|invested)\b", str(row["name"]), re.I):
                    continue
                got = _parse_investment_text(str(row["name"]))
                if got["name"] and got["name"].lower() != str(row["name"]).lower():
                    self.db.rename_investment(row["id"], got["name"].upper() if len(got["name"]) <= 5 else got["name"], got["quantity"], got["price"])
                    logger.info("Repaired the holding %r: it is now %r.", row["name"], got["name"])
        except Exception:
            logger.warning("Old holdings could not be checked.", exc_info=True)

    def get_context(self) -> dict:
        """Tell the other modules what you spent and on what.

        Returns:
            dict: A dictionary with ``pluto_total_spent``, ``pluto_top_category`` and
                ``pluto_categories``.
        """
        try:
            totals = self.db.get_totals_by_category()
            grand = self.db.get_grand_total()
            return {
                "pluto_total_spent": grand,
                "pluto_top_category": totals[0]["category"] if totals else None,
                "pluto_categories": [t["category"] for t in totals],
            }
        except Exception as e:
            logger.error("get_context failed: %s", e)
            return {}

    def log_expense(self, entities: dict) -> dict:
        """Save an expense and guess its category.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_amount = entities.get("amount")
        import re
        raw = str(entities.get("raw_query") or "")
        if (entities.get("invalid_expense") or str(entities.get("currency") or "INR").upper() != "INR"
                or re.search(r"[$€£]|\b(?:usd|eur|gbp|bucks)\b", raw + " " + str(raw_amount), re.I)):
            return self._ok("Please state the expense in INR with an unambiguous amount.", confidence=0.5)
        for token in re.findall(r"\d[\d,]*,\d[\d,]*", raw + " " + str(raw_amount)):
            if not re.fullmatch(r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})", token):
                return self._ok("Please repeat the amount without commas.", confidence=0.5)
        description: str = (
            entities.get("description") or entities.get("category") or entities.get("raw_query") or "expense"
        ).strip()
        # Sanitize input for prompt injection prevention
        description = self._sanitize_input(description)

        if raw_amount is None:
            return self._ok("How much was it, and what was it for?", confidence=0.5)

        # parse_amount accepts "₹1,500", "5k", "2 lakh" and rejects zero,
        # negatives, nan/inf and absurd values. float(nan) used to pass the
        # `<= 0` check below and be saved as an expense of "nan".
        amount = parse_amount(raw_amount)
        if amount is None:
            try:
                plain = float(str(raw_amount).replace(",", "").strip())
            except (ValueError, TypeError):
                plain = None
            if plain is not None and math.isfinite(plain):
                if plain <= 0:
                    return self._ok("The amount should be greater than zero.", confidence=0.4)
                if plain > MAX_AMOUNT:
                    return self._ok("That's more than I can log as a single expense. "
                                    "Could you check the amount?", confidence=0.4)
            return self._ok("I didn't catch the amount — could you repeat it?", confidence=0.4)

        category = self._infer_category(description, amount)

        try:
            self.db.log_expense(amount, description, category)
            self.metrics.record_expense()
        except Exception as e:
            logger.error("DB log_expense failed: %s", e)
            return self._err("I couldn't save that expense — please try again.")

        logger.info("Expense logged: %.2f | %s | %s", amount, description, category)
        return self._ok(
            f"Logged {self._fmt(amount)} for {description} under {category}.",
            data={"amount": amount, "description": description, "category": category},
            confidence=0.95,
        )

    def budget_summary(self) -> dict:
        """Say how much was spent on what.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            totals = self.db.get_totals_by_category()
            grand = self.db.get_grand_total()
        except Exception as e:
            logger.error("budget_summary: DB read failed: %s", e)
            return self._err("I couldn't retrieve your spending data right now.")

        if not totals:
            return self._ok("No expenses logged yet. Start by telling me what you spent.", confidence=0.9)

        breakdown = self._breakdown_text(totals, grand)
        facts = self._advice_facts(totals, grand)
        try:
            advice = self.llm_client.generate(
                _ADVICE_PROMPT.format(breakdown=breakdown, total=self._fmt(grand), facts=facts),
                output_format=OutputFormat.TEXT,
            ).strip()
        except Exception as e:
            logger.error("budget_summary: LLM advice call failed: %s", e)
            advice = "Unable to generate advice at this time."

        response = (
            f"Budget Summary\n\n"
            f"SPENDING BY CATEGORY\n{breakdown}\n\n"
            f"TOTAL: {self._fmt(grand)}\n\n"
            f"ADVICE\n{advice}"
        )
        return self._ok(response, data={"totals": totals, "grand_total": grand}, confidence=0.95)

    def track_investment(self, entities: dict) -> dict:
        """Save a purchase, and compare it with today's price.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        spoken = _parse_investment_text(str(entities.get("raw_query") or ""))
        name = str(entities.get("type") or entities.get("name") or entities.get("investment") or entities.get("asset")
                   or entities.get("ticker") or entities.get("symbol") or "").strip()
        name = self._sanitize_input(_clean_asset_name(name) or spoken["name"])

        if not name:
            return self._ok("What investment should I track? Tell me the name and how much you hold.", confidence=0.5)

        asset_type = self._classify_asset(name)

        try:
            quantity = float(entities.get("quantity") or spoken["quantity"] or 0.0)
            buy_price = float(entities.get("buy_price") or entities.get("price") or spoken["price"] or 0.0)
        except (ValueError, TypeError):
            return self._ok("I couldn't parse the quantity or price — please try again.", confidence=0.4)
        # nan/inf parse as floats; a negative holding or price is never right.
        if not all(math.isfinite(v) and 0 <= v <= MAX_AMOUNT for v in (quantity, buy_price)):
            return self._ok("The quantity and price need to be positive numbers — please try again.",
                            confidence=0.4)

        try:
            self.db.log_investment(name, asset_type, quantity, buy_price)
        except Exception as e:
            logger.error("track_investment: DB write failed: %s", e)
            return self._err("I couldn't save that investment — please try again.")

        # Live price lookups hit third-party APIs (CoinGecko / Yahoo Finance)
        # that can rate-limit, block, or time out. That must not blow up the
        # whole response — the investment is already saved to the DB above,
        # so we degrade to "live price unavailable" instead of discarding a
        # successful save behind a generic error message.
        try:
            live = self._fetch_live_price(name, asset_type)
        except PlutoError as e:
            logger.warning("track_investment: live price fetch failed for %r: %s", name, e)
            live = LivePriceResult(price=None, error=str(e))

        lines = self._build_investment_lines(name, asset_type, quantity, buy_price, live)

        # Record investment value if live price available
        if live.available and quantity:
            self.metrics.record_investment_value(live.price * quantity)

        return self._ok(
            "\n".join(lines),
            data={"name": name, "type": asset_type, "quantity": quantity, "buy_price": buy_price, "live_price": live.price},
            confidence=0.9,
        )

    @staticmethod
    def _spending_period(text: str, today: date) -> Optional[tuple[date, date, str]]:
        """The period a question about spending names.

        Args:
            text (str): The request.
            today (date): The day that counts as today.

        Returns:
            Optional[tuple[date, date, str]]: First day, the day after the last, and its name; None when it names none.
        """
        t, month = text.lower(), today.replace(day=1)
        last_month = (month - timedelta(days=1)).replace(day=1)
        week = today - timedelta(days=today.weekday())
        for words, a, b, name in (("last month", last_month, month, "last month"), ("this month", month, today + timedelta(days=1), "this month"), ("last week", week - timedelta(days=7), week, "last week"),
                                  ("this week", week, today + timedelta(days=1), "this week"), ("yesterday", today - timedelta(days=1), today, "yesterday"), ("today", today, today + timedelta(days=1), "today"),
                                  ("this year", today.replace(month=1, day=1), today + timedelta(days=1), "this year"), ("last year", date(today.year - 1, 1, 1), date(today.year, 1, 1), "last year")):
            if words in t:
                return a, b, name
        return None

    def spending_answer(self, entities: dict) -> dict:
        """Answer "how much did I spend (on food) (this month)", or give the whole report.

        Args:
            entities (dict): ``category``, ``period`` and ``raw_query``. All optional.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(entities.get("raw_query") or "")
        span = self._spending_period(f"{entities.get('period') or entities.get('timeframe') or ''} {raw}", date.today())
        what = re.sub(r"^(?:the|my) ", "", str(entities.get("category") or "").strip(), flags=re.I)
        if not span and not what:
            return self.spending_report()
        start, end, name = span or (date(2000, 1, 1), date.today() + timedelta(days=1), "in all")
        try:
            rows = self.db.get_expenses_between(start.isoformat(), end.isoformat())
        except Exception as e:
            logger.error("spending_answer: DB read failed: %s", e)
            return self._err("I couldn't retrieve your spending data right now.")
        if what:
            rows = [r for r in rows if what.lower() in f"{r.get('category', '')} {r.get('description', '')}".lower() or str(r.get("category", "")).lower() in what.lower().split()]
        total = sum(float(r["amount"]) for r in rows)
        if not rows:
            return self._ok(f"You logged no spending{f' on {what}' if what else ''}{'' if name == 'in all' else ' ' + name}.", data={"total": 0, "period": name}, confidence=0.93)
        text = f"You spent {self._fmt(total)}{f' on {what}' if what else ''} {name}, in {len(rows)} {'entry' if len(rows) == 1 else 'entries'}"
        if what:
            text += ": " + ", ".join(f"{r['description']} {self._fmt(float(r['amount']))}" for r in sorted(rows, key=lambda r: -float(r["amount"]))[:5]) + "."
        else:
            by: dict[str, float] = {}
            for r in rows:
                by[r["category"]] = by.get(r["category"], 0.0) + float(r["amount"])
            text += ":\n" + "\n".join(f"- {c}: {self._fmt(v)} ({v / total:.0%})" for c, v in sorted(by.items(), key=lambda x: -x[1])) + "\nSay \"show me my spending report\" for advice on it."
        return self._ok(text, data={"total": total, "period": name, "entries": len(rows)}, confidence=0.95)

    def spending_report(self) -> dict:
        """Say how you spent your money, with the latest expenses.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            totals = self.db.get_totals_by_category()
            grand = self.db.get_grand_total()
            expenses = self.db.get_expenses(limit=self.config.max_expense_report_rows)
        except Exception as e:
            logger.error("spending_report: DB read failed: %s", e)
            return self._err("I couldn't retrieve your spending data right now.")

        if not totals:
            return self._ok("No expenses logged yet. Start tracking by telling me what you spend.", confidence=0.9)

        breakdown = self._breakdown_text(totals, grand)
        count = max(len(expenses), sum(int((t.get("count") if isinstance(t, dict) else 0) or 0) for t in (totals.values() if isinstance(totals, dict) else totals)))
        try:
            report = self.llm_client.generate(
                _REPORT_PROMPT.format(breakdown=breakdown, total=self._fmt(grand), count=count),
                output_format=OutputFormat.TEXT,
            ).strip()
        except Exception as e:
            logger.error("spending_report: LLM call failed: %s", e)
            report = "Unable to generate analysis at this time."

        response = (
            f"Spending Report\n\n"
            f"BREAKDOWN\n{breakdown}\n\n"
            f"TOTAL: {self._fmt(grand)} across {count} transaction(s)\n\n"
            f"ANALYSIS\n{report}"
        )
        return self._ok(
            response,
            data={"totals": totals, "grand_total": grand, "transaction_count": count},
            confidence=0.95,
        )

    def convert_currency(self, entities: dict) -> dict:
        """Convert an amount between currencies via Frankfurter (ECB rates,
        free, no key, no rate limit). New intent: `convert_currency`.

        Expected entities: amount, from_currency (or 'from'), to_currency
        (or 'to'); to_currency defaults to the module's configured
        currency symbol's ISO code when not supplied and inferable.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        amount = parse_amount(entities.get("amount"))
        if amount is None:
            return self._ok("How much, and in which currency?", confidence=0.5)

        from_ccy = (entities.get("from_currency") or entities.get("from") or "").strip()
        to_ccy = (entities.get("to_currency") or entities.get("to") or "INR").strip()
        if not from_ccy:
            return self._ok(
                "Which currency are you converting from (e.g. USD, EUR)?", confidence=0.5
            )

        try:
            converted = _fa_convert_currency(amount, from_ccy, to_ccy)
            rate = _fa_fx_rate(from_ccy, to_ccy)
        except FreeAPIError as e:
            logger.warning("convert_currency: Frankfurter lookup failed: %s", e)
            return self._err(
                f"I couldn't fetch a live rate for {from_ccy.upper()}→{to_ccy.upper()} right now."
            )

        return self._ok(
            f"{amount:,.2f} {from_ccy.upper()} = {converted:,.2f} {to_ccy.upper()} "
            f"(rate: 1 {from_ccy.upper()} = {rate:.4f} {to_ccy.upper()})",
            data={"amount": amount, "from": from_ccy.upper(), "to": to_ccy.upper(),
                  "converted": converted, "rate": rate},
            confidence=0.95,
        )

    def company_lookup(self, entities: dict) -> dict:
        """Lightweight macro/company context using two free, keyless-ish
        sources: SEC EDGAR (company lookup, always free) and FRED
        (macro series, needs an optional FRED_API_KEY — degrades to
        "unavailable" rather than erroring when absent).

        New intent: `company_lookup`. Deliberately named apart from
        modules/pluto/market_intelligence.py's `MarketIntelligenceManager`
        (a separate Postgres/Redis/XGBoost quant pipeline via
        `analyze_asset`) — this is a much lighter, free-data-only path for
        "what does the public record say about X" questions.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        company = str(entities.get("company") or entities.get("name") or "").strip()
        if not company:
            raw = str(entities.get("raw_query") or "")
            named = re.search(r"\b(?:for|of|on|about) (?:the )?(?:a )?(?:company )?(?:named |called )?(.+?)(?: in the sec| on edgar)?[?.! ]*$", raw, re.I)
            company = (named[1] if named else re.sub(r"\b(?:look up|search|find|show|get|sec|edgar|filings?|company|the|me)\b", " ", raw, flags=re.I)).strip()
        lines: list[str] = []

        if company:
            try:
                matches = _fa_sec_company_search(company)
            except FreeAPIError as e:
                logger.warning("market_intelligence: SEC search failed: %s", e)
                return _ok("I can't reach the register of US companies (SEC EDGAR) right now, so I can't say whether it holds that name.", confidence=0.6)
            if matches:
                top = matches[0]
                lines.append(
                    f"SEC EDGAR: {top.get('title')} (ticker {top.get('ticker')}, CIK {top.get('cik_str')})"
                )
            else:
                lines.append(f"No SEC EDGAR match found for {company!r} (SEC only covers US-listed filers).")

        cpi = _fa_fred_series_latest("CPIAUCSL")
        if cpi is not None:
            lines.append(f"US CPI (FRED, latest): {cpi:.2f}")
        else:
            lines.append("Macro data (FRED) unavailable — set FRED_API_KEY in .env for CPI/rate context.")

        if not lines:
            return self._ok("Tell me a company name or ticker and I'll pull what public data I can.", confidence=0.5)

        return self._ok("\n".join(lines), data={"company": company}, confidence=0.8)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _sanitize_input(self, text: str) -> str:
        """Sanitize user input to prevent prompt injection and control characters.

        Args:
            text (str): The text to work on.

        Returns:
            str: The cleaned input.
        """
        # Remove non-printable characters except newline and tab
        text = ''.join(ch for ch in text if 32 <= ord(ch) <= 126 or ch in '\n\r\t')
        # Limit length
        return text[:500].strip()

    def _infer_category(self, description: str, amount: float) -> str:
        """Guess an expense's category from its words, and ask the language model when they say
        nothing.

        Args:
            description (str): What the money was spent on.
            amount (float): Amount of money.

        Returns:
            str: An expense's category from its words.
        """
        lower = description.lower()
        for category, keywords in _CATEGORY_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                return category
        try:
            raw = self.llm_client.generate(
                _CATEGORIZE_PROMPT.format(description=description, amount=amount),
                output_format=OutputFormat.JSON,
            )
            category = raw.get("category", "Other")
            if not isinstance(category, str) or not category.strip():
                return "Other"
            return category.strip()
        except Exception as e:
            logger.warning("_infer_category failed for %r: %s; defaulting to Other.", description, e)
            return "Other"

    def _fmt(self, amount: float) -> str:
        """Write an amount in your currency.

        Args:
            amount (float): Amount of money.

        Returns:
            str: The formatted text.
        """
        return _money(amount, self.config.currency, 2)

    def _advice_facts(self, totals: list[dict], grand: float) -> str:
        """Deterministic targets. Weekly figures assume the logged total spans
        about a month (4.33 weeks); a 20% cut is suggested on the top category.

        Args:
            totals (list[dict]): The sums.
            grand (float): The sum of all.

        Returns:
            str: Deterministic targets.
        """
        top = max(totals, key=lambda t: t["total"])
        weeks = 30 / 7
        lines = [f"- Biggest category: {top['category']} ({self._fmt(top['total'])}, "
                 f"{(top['total'] / grand * 100 if grand else 0):.0f}% of spending)",
                 f"- Suggested 20% cut on {top['category']}: save about {self._fmt(top['total'] * 0.2)} in total",
                 f"- Weekly target after the cut (whole budget): "
                 f"{self._fmt((grand - top['total'] * 0.2) / weeks)} per week"]
        for t in totals:
            cut = 0.8 if t is top else 1.0
            lines.append(f"- Weekly target for {t['category']}: {self._fmt(t['total'] * cut / weeks)}")
        return "\n".join(lines)

    def _breakdown_text(self, totals: list[dict], grand: float) -> str:
        """Write the spending by category as lines.

        Args:
            totals (list[dict]): The sums.
            grand (float): The sum of all.

        Returns:
            str: The spending by category as lines.
        """
        lines: list[str] = []
        for t in totals:
            pct = (t["total"] / grand * 100) if grand else 0.0
            lines.append(f"  {t['category']:15} {self._fmt(t['total']):>12}  ({pct:.1f}%,  {t['count']} transaction(s))")
        return "\n".join(lines)

    @retry(max_retries=3, exceptions=(LivePriceFetchError,), delay=0.5,
           give_up_on=(LivePriceThrottled, LivePriceUnknown),
           on_retry=lambda n, exc, wait: MONITOR.record_retry("live_price"))
    def _fetch_live_price(self, name: str, asset_type: str) -> LivePriceResult:
        """Fetch live price with retries.

        Args:
            name (str): Name to use.
            asset_type (str): The kind of investment: share, fund or cryptocurrency.

        Returns:
            LivePriceResult: The ``LivePriceResult``.
        """
        if asset_type == "crypto":
            return self._fetch_crypto_price(name)
        if asset_type == "mutual_fund":                            # Yahoo doesn't know Indian funds by name
            from .fund_statement import latest_value
            try:
                return LivePriceResult(price=latest_value(name))
            except (ValueError, KeyError, TypeError) as exc:
                raise LivePriceFetchError(f"No value for the fund: {exc}") from exc
        else:
            return self._fetch_yahoo_price(name)

    def _fetch_crypto_price(self, name: str) -> LivePriceResult:
        """Fetch the price of a cryptocurrency.

        Args:
            name (str): Name to use.

        Returns:
            LivePriceResult: The price of a cryptocurrency.

        Raises:
            LivePriceFetchError: If ``slug not in data``.
            LivePriceThrottled: If ``MONITOR.note_http('coingecko', getattr(response, 'status_code', Non...``.
        """
        slug = _CRYPTO_SLUG_MAP.get(name.lower(), name.lower().replace(" ", "-"))
        url = f"https://api.coingecko.com/api/v3/simple/price?ids={slug}&vs_currencies=inr"
        try:
            response = requests.get(url, timeout=10)
            if MONITOR.note_http("coingecko", getattr(response, "status_code", None),
                                 getattr(response, "headers", None)):
                raise LivePriceThrottled("CoinGecko is rate-limiting requests (HTTP 429).")
            response.raise_for_status()
            data = response.json()
        except LivePriceFetchError:
            raise
        except Exception as e:
            MONITOR.record_error("coingecko", str(e))
            raise LivePriceFetchError(f"CoinGecko request failed: {e}") from e
        MONITOR.record_success("coingecko")
        if slug not in data:
            raise LivePriceFetchError(f"Slug {slug!r} not found.")
        price = float(data[slug]["inr"])
        return LivePriceResult(price=price)

    def _fetch_yahoo_price(self, name: str) -> LivePriceResult:
        """Fetch the price of a share.

        Args:
            name (str): Name to use.

        Returns:
            LivePriceResult: The price of a share.

        Raises:
            LivePriceFetchError: If ``price is None``.
            LivePriceThrottled: If ``MONITOR.note_http('yahoo_quote', getattr(response, 'status_code', N...``.
        """
        from .market_data import normalise_ticker
        ticker = normalise_ticker(name)
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?interval=1d&range=1d"
        headers = {"User-Agent": "Mozilla/5.0"}
        try:
            response = requests.get(url, headers=headers, timeout=10)
            if MONITOR.note_http("yahoo_quote", getattr(response, "status_code", None),
                                 getattr(response, "headers", None)):
                raise LivePriceThrottled("Yahoo Finance is rate-limiting requests (HTTP 429).")
            response.raise_for_status()
            payload = response.json()
        except LivePriceFetchError:
            raise
        except Exception as e:
            MONITOR.record_error("yahoo_quote", str(e))
            raise LivePriceFetchError(f"Yahoo Finance request failed: {e}") from e
        MONITOR.record_success("yahoo_quote")
        result = payload.get("chart", {}).get("result") or []
        if not result:
            raise LivePriceFetchError(f"No chart data for {ticker!r}.")
        price = result[0].get("meta", {}).get("regularMarketPrice")
        if price is None:
            raise LivePriceFetchError(f"Price missing for {ticker!r}.")
        return LivePriceResult(price=float(price))

    @staticmethod
    def _classify_asset(name: str) -> str:
        """Sort an investment into share, fund or cryptocurrency by its name.

        Args:
            name (str): Name to use.

        Returns:
            str: The group it belongs to.
        """
        lower = name.lower()
        if any(k in lower for k in _CRYPTO_KEYWORDS):
            return "crypto"
        if any(k in lower for k in _MUTUAL_FUND_KEYWORDS):
            return "mutual_fund"
        return "stock"

    def _build_investment_lines(self, name: str, asset_type: str, quantity: float, buy_price: float, live: LivePriceResult) -> list[str]:
        """Write a purchase with its present value.

        Args:
            name (str): Name to use.
            asset_type (str): The kind of investment: share, fund or cryptocurrency.
            quantity (float): How many pieces.
            buy_price (float): What was paid for one piece.
            live (LivePriceResult): What the price search found.

        Returns:
            list[str]: A purchase with its present value.
        """
        c = self.config.currency
        lines = [f"Investment tracked: {name} ({asset_type})"]
        if quantity:
            lines.append(f"  Quantity  : {quantity:g}")
        if buy_price:
            lines.append(f"  Buy price : {_money(buy_price, c, 2)}")
        if live.available:
            assert live.price is not None
            lines.append(f"  Live price: {_money(live.price, c, 2)}")
            if quantity:
                value = live.price * quantity
                lines.append(f"  Value now : {_money(value, c, 2)}")
            if buy_price and quantity:
                pnl = (live.price - buy_price) * quantity
                sign = "+" if pnl >= 0 else ""
                lines.append(f"  P&L       : {sign}{_money(pnl, c, 2)}")
        else:
            lines.append(f"  Live price: unavailable ({_friendly_price_error(live.error)})")
        return lines

    # ------------------------------------------------------------------
    # Response Helpers
    # ------------------------------------------------------------------

    _ok = staticmethod(_ok)
    _err = staticmethod(_err)
