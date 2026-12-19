"""

modules/pluto/personal_finance.py
Personal finance manager with improved error handling, caching, and LLM client.

"""


from __future__ import annotations

import json
import logging
import math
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
    "Food":          ["groceries", "food", "restaurant", "lunch", "dinner", "breakfast", "coffee", "cafe", "eat", "swiggy", "zomato", "snack"],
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

@dataclass(frozen=True)
class LivePriceResult:
    """Live price result record."""
    price: Optional[float]
    error: str = ""

    @property
    def available(self) -> bool:
        """The available.

        Returns:
            bool: True if so, otherwise False.
        """
        return self.price is not None


class PlutoError(Exception):
    """Base exception for Pluto failures."""


class LivePriceFetchError(PlutoError):
    """Raised when a live price cannot be retrieved."""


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
    """Return the ok.

    Args:
        response (str): Response to inspect.
        data (Optional[dict]): Input data. Optional.
        confidence (float): The confidence. Defaults to ``0.9``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


def _friendly_price_error(error: str) -> str:
    """A short, speakable reason for a failed price lookup. The full error (URLs, proxy and socket details) is
    already in the log; reading it aloud in voice mode helps nobody.

    Args:
        error (str): The error.

    Returns:
        str: The friendly price error.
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
    """Return the err.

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
            db_manager (Optional[DatabaseManager]): The db manager. Optional.
            llm_client (Optional[LLMClient]): The llm client. Optional.
            metrics (Optional[MetricsCollector]): The metrics. Optional.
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

        logger.info("PersonalFinanceManager ready (db=%s)", resolved_path)

    def get_context(self) -> dict:
        """Return the context.

        Returns:
            dict: The context.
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
        """Log expense.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw_amount = entities.get("amount")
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
        """Return the budget summary.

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
        """Track investment.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        name: str = (
            entities.get("type") or entities.get("name") or entities.get("raw_query") or ""
        ).strip()
        name = self._sanitize_input(name)

        if not name:
            return self._ok("What investment should I track? Tell me the name and how much you hold.", confidence=0.5)

        asset_type = self._classify_asset(name)

        try:
            quantity = float(entities.get("quantity", 0.0))
            buy_price = float(entities.get("buy_price") or entities.get("price") or 0.0)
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

    def spending_report(self) -> dict:
        """Return the spending report.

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
        try:
            report = self.llm_client.generate(
                _REPORT_PROMPT.format(breakdown=breakdown, total=self._fmt(grand), count=len(expenses)),
                output_format=OutputFormat.TEXT,
            ).strip()
        except Exception as e:
            logger.error("spending_report: LLM call failed: %s", e)
            report = "Unable to generate analysis at this time."

        response = (
            f"Spending Report\n\n"
            f"BREAKDOWN\n{breakdown}\n\n"
            f"TOTAL: {self._fmt(grand)} across {len(expenses)} transaction(s)\n\n"
            f"ANALYSIS\n{report}"
        )
        return self._ok(
            response,
            data={"totals": totals, "grand_total": grand, "transaction_count": len(expenses)},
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
        company = (entities.get("company") or entities.get("name") or entities.get("raw_query") or "").strip()
        lines: list[str] = []

        if company:
            try:
                matches = _fa_sec_company_search(company)
            except FreeAPIError as e:
                logger.warning("market_intelligence: SEC search failed: %s", e)
                matches = []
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
        """Infer category.

        Args:
            description (str): The description.
            amount (float): Amount of money.

        Returns:
            str: The result of infer category.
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
        """Format the value as text.

        Args:
            amount (float): Amount of money.

        Returns:
            str: The formatted text.
        """
        return f"{self.config.currency}{amount:,.2f}"

    def _advice_facts(self, totals: list[dict], grand: float) -> str:
        """Deterministic targets. Weekly figures assume the logged total spans
        about a month (4.33 weeks); a 20% cut is suggested on the top category.

        Args:
            totals (list[dict]): The totals.
            grand (float): The grand.

        Returns:
            str: The advice facts.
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
        """Return the breakdown text.

        Args:
            totals (list[dict]): The totals.
            grand (float): The grand.

        Returns:
            str: The breakdown text.
        """
        lines: list[str] = []
        for t in totals:
            pct = (t["total"] / grand * 100) if grand else 0.0
            lines.append(f"  {t['category']:15} {self._fmt(t['total']):>12}  ({pct:.1f}%,  {t['count']} transaction(s))")
        return "\n".join(lines)

    @retry(max_retries=3, exceptions=(LivePriceFetchError,), delay=0.5,
           give_up_on=(LivePriceThrottled,),
           on_retry=lambda n, exc, wait: MONITOR.record_retry("live_price"))
    def _fetch_live_price(self, name: str, asset_type: str) -> LivePriceResult:
        """Fetch live price with retries.

        Args:
            name (str): Name to use.
            asset_type (str): The asset type.

        Returns:
            LivePriceResult: The live price.
        """
        if asset_type == "crypto":
            return self._fetch_crypto_price(name)
        else:
            return self._fetch_yahoo_price(name)

    def _fetch_crypto_price(self, name: str) -> LivePriceResult:
        """Fetch crypto price.

        Args:
            name (str): Name to use.

        Returns:
            LivePriceResult: The crypto price.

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
        """Fetch yahoo price.

        Args:
            name (str): Name to use.

        Returns:
            LivePriceResult: The yahoo price.

        Raises:
            LivePriceFetchError: If ``price is None``.
            LivePriceThrottled: If ``MONITOR.note_http('yahoo_quote', getattr(response, 'status_code', N...``.
        """
        import re
        ticker = name.upper()
        ticker = re.sub(r'\b(INDUSTRIES|LIMITED|LTD|INC|CORP)\b', '', ticker, flags=re.I)
        ticker = re.sub(r'\s+', '', ticker)
        ticker = ticker.strip('.-_')
        if not any(ch in ticker for ch in (".", "^")):
            ticker = ticker + ".NS"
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
        """Classify asset.

        Args:
            name (str): Name to use.

        Returns:
            str: The result of classify asset.
        """
        lower = name.lower()
        if any(k in lower for k in _CRYPTO_KEYWORDS):
            return "crypto"
        if any(k in lower for k in _MUTUAL_FUND_KEYWORDS):
            return "mutual_fund"
        return "stock"

    def _build_investment_lines(self, name: str, asset_type: str, quantity: float, buy_price: float, live: LivePriceResult) -> list[str]:
        """Build investment lines.

        Args:
            name (str): Name to use.
            asset_type (str): The asset type.
            quantity (float): Quantity.
            buy_price (float): The buy price.
            live (LivePriceResult): The live.

        Returns:
            list[str]: The investment lines.
        """
        c = self.config.currency
        lines = [f"Investment tracked: {name} ({asset_type})"]
        if quantity:
            lines.append(f"  Quantity  : {quantity:g}")
        if buy_price:
            lines.append(f"  Buy price : {c}{buy_price:,.2f}")
        if live.available:
            assert live.price is not None
            lines.append(f"  Live price: {c}{live.price:,.2f}")
            if quantity:
                value = live.price * quantity
                lines.append(f"  Value now : {c}{value:,.2f}")
            if buy_price and quantity:
                pnl = (live.price - buy_price) * quantity
                sign = "+" if pnl >= 0 else ""
                lines.append(f"  P&L       : {sign}{c}{pnl:,.2f}")
        else:
            lines.append(f"  Live price: unavailable ({_friendly_price_error(live.error)})")
        return lines

    # ------------------------------------------------------------------
    # Response Helpers
    # ------------------------------------------------------------------

    _ok = staticmethod(_ok)
    _err = staticmethod(_err)