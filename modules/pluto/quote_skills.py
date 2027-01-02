"""
modules/pluto/quote_skills.py

What a share or the market stands at now. A look ahead is another ability; "price" alone never means a forecast.
"""
from __future__ import annotations

import re
from typing import Any

from core.skills import Skills

SKILLS = Skills("pluto")
_WHEN = r"(?: (?:today|now|right now|currently|at the moment))?"
_OTHER = re.compile(r"\b(?:gold|silver|bitcoin|btc|ethereum|crypto|petrol|diesel|fuel|forecast|predict\w*|will|next|tomorrow|target|alert|history|yesterday|last|my|average|moving|chart)\b", re.I)


@SKILLS.add("pluto_share_price", rf"(?:what(?:'s| is)|tell me|show me|check|get)?(?: me)? ?(?:the )?(?:current |live |latest )?(?:stock|share|market) (?:price|value|rate) (?:of|for) (?P<s>[\w&.^ -]{{2,40}}?){_WHEN}", rf"(?:what(?:'s| is) )?(?:the )?(?P<s2>[\w&.^-]+(?: [\w&.^-]+){{0,3}}?)(?:'s)? (?:stock|share) (?:price|value|rate){_WHEN}",
            rf"how much is (?:a |one )?(?P<s3>[\w&.^ -]{{2,40}}?) (?:share|stock){_WHEN}", rf"how(?:'s| is| are) (?:the )?(?P<m>(?:stock |share |indian )?markets?|nifty|sensex)(?: doing| looking)?{_WHEN}", rf"(?:what(?:'s| is) )?(?:the )?(?P<m2>nifty|sensex)(?: at)?{_WHEN}",
            check=lambda m: not _OTHER.search(" ".join(m.get(k) or "" for k in ("s", "s2", "s3"))))
def share_price(pl: Any, text: str, m: dict) -> tuple[str, dict]:
    """The price of a share now, or the Nifty and the Sensex.

    Say, for example: "what is the stock price of TCS today".

    Args:
        pl (Any): Pluto.
        text (str): The request.
        m (dict): ``s`` is the company, ``m`` the market.

    Returns:
        tuple[str, dict]: The price, and the change since the last close when that is known.

    Raises:
        ValueError: When no price can be had.
    """
    from modules.pluto.market_data import MarketDataError, fetch_price_history, normalise_ticker
    name = (m.get("s") or m.get("s2") or m.get("s3") or "").strip()
    wanted = [(name, normalise_ticker(name))] if name else [("Nifty 50", "^NSEI"), ("Sensex", "^BSESN")]
    out, data = [], []
    for title, ticker in wanted:
        try:
            closes = [c for c in fetch_price_history(ticker, "5d").closes if c]
        except MarketDataError as exc:
            if len(wanted) == 1:
                raise ValueError(f"I couldn't get a price for {title} ({ticker}). Check the name, or give its ticker, such as TCS or AAPL") from exc
            continue
        if not closes:
            continue
        change = (closes[-1] / closes[-2] - 1) * 100 if len(closes) > 1 else None
        unit = "" if ticker.startswith("^") else "₹" if ticker.endswith((".NS", ".BO")) else "$"
        shown = title.upper() if len(title) <= 5 else title.title()
        out.append(f"{shown}: {unit}{closes[-1]:,.2f}" + (f", {'up' if change >= 0 else 'down'} {abs(change):.2f}% on the day before" if change is not None else "") + ".")
        data.append({"name": title, "ticker": ticker, "price": closes[-1], "change": change})
    if not out:
        raise ValueError("The market service isn't answering now")
    return "\n".join(out) + "\nFrom Yahoo Finance; it can be some minutes old.", {"quotes": data}
