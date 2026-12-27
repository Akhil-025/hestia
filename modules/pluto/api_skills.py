"""
modules/pluto/api_skills.py

Money questions that public figures answer: fund values, gold, crypto, companies, bank branches, market prices of crops and the
economy of a country. Only the name of the thing is sent, never what you own.
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from typing import Any, Optional

from core import api_hub as hub
from core.free_apis import FreeAPIError, fx_rate
from core.skills import Skills, listed

SKILLS = Skills("pluto")


def _rupees(x: float, places: int = 0) -> str:
    """An amount in rupees, grouped the Indian way.

    Args:
        x (float): The amount.
        places (int): Decimals. Defaults to ``0``.

    Returns:
        str: Such as "₹1,23,456".
    """
    whole, _, rest = f"{abs(x):.{places}f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    head = re.sub(r"(?<=\d)(?=(?:\d\d)+$)", ",", head)
    return ("-" if x < 0 else "") + "₹" + (head + "," if head else "") + tail + ("." + rest if rest else "")


def pick_fund(rows: list[dict], want: str) -> Optional[dict]:
    """The scheme you most likely mean: the direct growth plan, unless you say otherwise.

    Args:
        rows (list[dict]): ``schemeCode`` and ``schemeName``.
        want (str): What you said.

    Returns:
        Optional[dict]: The scheme.
    """
    low = want.lower()

    def worth(r: dict) -> float:
        """How well a scheme fits.

        Args:
            r (dict): The scheme.

        Returns:
            float: Higher is better.
        """
        n = r["schemeName"].lower()
        plan = ("regular" in n) == ("regular" in low)
        payout = bool(re.search(r"idcw|dividend|payout|bonus", n)) == bool(re.search(r"idcw|dividend|payout", low))
        return 2 * plan + 2 * payout + ("direct" in n) + SequenceMatcher(None, low, n).ratio() - 0.002 * len(n)
    return max(rows, key=worth, default=None)


@SKILLS.add("pluto_fund_nav", r"(?:what(?:'s| is) )?(?:the )?(?:current |latest |today'?s )?nav (?:of|for) (?P<f>.+)", r"how (?:has|did|is) (?:the )?(?P<f2>.+? fund(?: .*)?) (?:done|do|perform(?:ed|ing)?|doing)(?: (?:lately|so far|over the years))?", r"(?P<f3>.+? fund) (?:nav|returns)")
def fund_nav(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """Today's value of a mutual fund and what it returned over 1, 3 and 5 years.

    Say, for example: "nav of parag parikh flexi cap".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``f`` is the fund.

    Returns:
        tuple[str, dict]: Today's value of a mutual fund and what it returned over 1, 3 and 5 years.

    Raises:
        ValueError: When there is no such fund.
    """
    want = re.sub(r"\b(?:mutual|the|my)\b|\bfund$", " ", m.get("f") or m.get("f2") or m.get("f3") or "", flags=re.I)
    want = " ".join(want.split())
    if not want:
        raise ValueError("Which fund? For example \"nav of parag parikh flexi cap\"")
    rows = hub.get("mfapi", "https://api.mfapi.in/mf/search", {"q": re.sub(r"\b(?:direct|regular|growth|plan)\b", " ", want, flags=re.I).strip()}, ttl=86400) or []
    fund = pick_fund(rows, want)
    if not fund:
        raise ValueError(f"I found no Indian fund called {want}")
    doc = hub.get("mfapi", f"https://api.mfapi.in/mf/{int(fund['schemeCode'])}", ttl=7200) or {}
    past = [(datetime.strptime(x["date"], "%d-%m-%Y").date(), float(x["nav"])) for x in doc.get("data") or [] if float(x["nav"]) > 0]
    if not past:
        raise ValueError(f"There is no value for {fund['schemeName']}")
    day, now = past[0]
    lines, data = [f"{fund['schemeName']}: {_rupees(now, 2)} on {day:%d %b %Y}."], {"scheme": fund["schemeCode"], "nav": now, "date": day.isoformat()}
    back = []
    for years in (1, 3, 5):
        then = next(((d, v) for d, v in past if d <= day - timedelta(days=round(365.25 * years))), None)
        if then and (day - timedelta(days=round(365.25 * years)) - then[0]).days <= 10:
            r = 100 * ((now / then[1]) ** (1 / years) - 1)
            back.append(f"{r:+.1f}% {'in a year' if years == 1 else f'a year over {years} years'}")
            data[f"return_{years}y"] = round(r, 2)
    if back:
        lines.append(f"It made {listed(back)}. What it did before says little about what it will do.")
    if (date.today() - day).days > 7:
        lines.append("That value is old; the scheme may be closed.")
    return " ".join(lines), data


@SKILLS.add("pluto_gold_rate", r"(?:what(?:'s| is) )?(?:the )?(?:current |today'?s |latest )?(?P<m>gold|silver) (?:price|rate)(?: (?:today|now|right now|per gram|in india|in rupees))*", r"(?:what(?:'s| is) )?(?:the )?(?:current )?(?:price|rate) of (?P<m2>gold|silver)(?: (?:today|now|right now|per gram|in india|in rupees))*", r"how much (?:is|does) (?P<m3>gold|silver)(?: cost)?(?: (?:today|now|right now|per gram|in india))*")
def gold(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """The world price of gold or silver in rupees, and what a jeweller adds.

    Say, for example: "gold price today".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``m`` is the metal.

    Returns:
        tuple[str, dict]: The price.

    Raises:
        ValueError: When the exchange rate is missing.
    """
    metal = (m.get("m") or m.get("m2") or m.get("m3") or ("silver" if "silver" in text.lower() else "gold")).lower()
    d = hub.get("goldapi", f"https://api.gold-api.com/price/{'XAU' if metal == 'gold' else 'XAG'}", ttl=300)
    try:
        rate = fx_rate("USD", "INR")
    except FreeAPIError as exc:
        raise ValueError("I have the price in dollars but can't reach the exchange rate") from exc
    gram = float(d["price"]) * rate / 31.1034768
    data = {"metal": metal, "inr_per_gram": round(gram, 2), "usd_per_ounce": d["price"]}
    if metal == "silver":
        return f"Silver is about {_rupees(gram * 1000)} a kilogram ({_rupees(gram, 2)} a gram) on the world market, ${d['price']:,.2f} an ounce. Shops in India add import duty, 3% GST and their margin.", data
    return f"Gold is about {_rupees(gram * 10)} for 10 grams of 24 carat, {_rupees(gram * 10 * 22 / 24)} for 22 carat, on the world market (${d['price']:,.0f} an ounce). The price in Indian shops is higher: import duty, 3% GST and making charges come on top.", data


_COINS = {"btc": "bitcoin", "eth": "ethereum", "ether": "ethereum", "sol": "solana", "xrp": "ripple", "ada": "cardano", "doge": "dogecoin", "bnb": "binancecoin", "dot": "polkadot", "matic": "matic-network", "polygon": "matic-network", "ltc": "litecoin", "usdt": "tether", "trx": "tron", "avax": "avalanche-2", "link": "chainlink"}
_PAPRIKA = {"bitcoin": "btc-bitcoin", "ethereum": "eth-ethereum", "solana": "sol-solana", "ripple": "xrp-xrp", "cardano": "ada-cardano", "dogecoin": "doge-dogecoin", "binancecoin": "bnb-binance-coin", "litecoin": "ltc-litecoin", "polkadot": "dot-polkadot", "tron": "trx-tron", "chainlink": "link-chainlink"}
_COIN = r"bitcoin|btc|ethereum|ether|eth|solana|sol|xrp|ripple|cardano|ada|dogecoin|doge|bnb|polkadot|litecoin|ltc|tether|usdt|tron|trx|polygon|matic|avax|chainlink"


@SKILLS.add("pluto_crypto_price", rf"(?:what(?:'s| is) )?(?:the )?(?:current |latest )?(?:price|rate|value) of (?P<c>{_COIN})(?: (?:today|now|right now|in rupees|in inr))*", rf"(?P<c2>{_COIN}) (?:price|rate)(?: (?:today|now|in rupees))*", rf"how much is (?:a |one )?(?P<c3>{_COIN})(?: worth)?(?: (?:today|now|right now))?")
def crypto(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """The price of a coin in rupees and how it moved.

    Say, for example: "price of bitcoin".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``c`` is the coin.

    Returns:
        tuple[str, dict]: The price.

    Raises:
        ValueError: When no coin is named.
    """
    said = (m.get("c") or m.get("c2") or m.get("c3") or "").lower()
    if not said:
        raise ValueError("Which coin? For example \"price of bitcoin\"")
    coin = _COINS.get(said, said)

    def gecko() -> Optional[tuple]:
        """CoinGecko.

        Returns:
            Optional[tuple]: Rupees and the change in a day.
        """
        d = (hub.get("coingecko", "https://api.coingecko.com/api/v3/simple/price", {"ids": coin, "vs_currencies": "inr", "include_24hr_change": "true"}, ttl=120) or {}).get(coin)
        return (d["inr"], d.get("inr_24h_change")) if d else None

    def paprika() -> Optional[tuple]:
        """Coinpaprika, in dollars.

        Returns:
            Optional[tuple]: Rupees and the change in a day.
        """
        if coin not in _PAPRIKA:
            return None
        q = hub.get("coinpaprika", f"https://api.coinpaprika.com/v1/tickers/{_PAPRIKA[coin]}", ttl=120)["quotes"]["USD"]
        try:
            return q["price"] * fx_rate("USD", "INR"), q.get("percent_change_24h")
        except FreeAPIError as exc:
            raise ValueError("The exchange rate can't be reached") from exc
    source, (price, change) = hub.first(("coingecko", gecko), ("coinpaprika", paprika))
    name = coin.replace("-", " ").replace("ripple", "XRP").replace("binancecoin", "BNB").replace("matic network", "Polygon").replace("avalanche 2", "Avalanche")
    return f"{name[0].upper() + name[1:]} is at {_rupees(price, 0 if price > 1000 else 2)}" + (f", {change:+.1f}% in a day" if change is not None else "") + ". In India, profits on it are taxed at 30%, with 1% TDS on sales.", {"coin": coin, "inr": price, "change_24h": change, "source": source}


@SKILLS.add("pluto_company", r"(?:tell me|what do you know) about the company (?P<c>.+)", r"(?:look up|research|profile) (?:the )?company (?P<c2>.+)", r"what do analysts (?:say|think) about (?P<c3>.+)")
def company(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """A listed company: what it does, its size and price, what analysts say, and its latest news.

    Say, for example: "tell me about the company Apple".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``c`` is the company.

    Returns:
        tuple[str, dict]: The profile.

    Raises:
        ValueError: When no company is named or none is known.
    """
    want = (m.get("c") or m.get("c2") or m.get("c3") or "").strip()
    if not want:
        raise ValueError("Which company? For example \"tell me about the company Apple\"")
    base = "https://finnhub.io/api/v1/"

    def symbol() -> str:
        """The ticker of the company.

        Returns:
            str: Such as AAPL.
        """
        if re.fullmatch(r"[A-Z]{1,5}", want):
            return want
        hits = (hub.get("finnhub", base + "search", {"q": want, "exchange": "US"}, ttl=86400) or {}).get("result") or []
        plain = [h for h in hits if "." not in h["symbol"]]
        if not plain:
            raise ValueError(f"{hub.service('finnhub').name} knows no American share of {want}")
        return plain[0]["symbol"]

    def finnhub() -> Optional[dict]:
        """Finnhub: everything.

        Returns:
            Optional[dict]: The company.
        """
        s = symbol()
        p = hub.get("finnhub", base + "stock/profile2", {"symbol": s}, ttl=86400) or {}
        q = hub.get("finnhub", base + "quote", {"symbol": s}, ttl=60) or {}
        today = date.today()
        news = hub.get("finnhub", base + "company-news", {"symbol": s, "from": (today - timedelta(days=7)).isoformat(), "to": today.isoformat()}, ttl=1800) or []
        advice = (hub.get("finnhub", base + "stock/recommendation", {"symbol": s}, ttl=86400) or [None])[0]
        return {"symbol": s, "name": p.get("name") or want, "sector": p.get("finnhubIndustry"), "size": p.get("marketCapitalization"), "price": q.get("c"), "change": q.get("dp"), "news": [(n["headline"], n["url"]) for n in news[:3]], "advice": advice, "currency": p.get("currency") or "USD"}

    def fmp() -> Optional[dict]:
        """Financial Modeling Prep; needs the ticker.

        Returns:
            Optional[dict]: The company.
        """
        rows = hub.get("fmp", "https://financialmodelingprep.com/stable/search-name", {"query": want, "limit": 5}, ttl=86400) or []
        s = want if re.fullmatch(r"[A-Z]{1,5}", want) else next((r["symbol"] for r in rows if "." not in r["symbol"]), "")
        d = (hub.get("fmp", "https://financialmodelingprep.com/stable/profile", {"symbol": s}, ttl=3600) or [None])[0] if s else None
        return {"symbol": s, "name": d["companyName"], "sector": d.get("industry"), "size": (d.get("marketCap") or 0) / 1e6, "price": d.get("price"), "change": d.get("changePercentage"), "news": [], "advice": None, "currency": d.get("currency") or "USD", "about": d.get("description")} if d else None

    def vantage() -> Optional[dict]:
        """Alpha Vantage: the figures.

        Returns:
            Optional[dict]: The company.
        """
        rows = (hub.get("alphavantage", "https://www.alphavantage.co/query", {"function": "SYMBOL_SEARCH", "keywords": want}, ttl=86400) or {}).get("bestMatches") or []
        s = want if re.fullmatch(r"[A-Z]{1,5}", want) else (rows[0]["1. symbol"] if rows else "")
        d = hub.get("alphavantage", "https://www.alphavantage.co/query", {"function": "OVERVIEW", "symbol": s}, ttl=86400) if s else None
        return {"symbol": s, "name": d["Name"], "sector": d.get("Industry", "").title(), "size": float(d.get("MarketCapitalization") or 0) / 1e6, "price": None, "change": None, "news": [], "advice": None, "currency": d.get("Currency") or "USD", "about": d.get("Description")} if d and d.get("Name") else None

    def twelve() -> Optional[dict]:
        """Twelve Data: the price.

        Returns:
            Optional[dict]: The company.
        """
        rows = (hub.get("twelvedata", "https://api.twelvedata.com/symbol_search", {"symbol": want, "outputsize": 3}, ttl=86400) or {}).get("data") or []
        d = hub.get("twelvedata", "https://api.twelvedata.com/quote", {"symbol": rows[0]["symbol"]}, ttl=60) if rows else None
        return {"symbol": d["symbol"], "name": d["name"], "sector": None, "size": None, "price": float(d["close"]), "change": float(d["percent_change"]), "news": [], "advice": None, "currency": d.get("currency") or "USD"} if d and d.get("close") else None
    source, d = hub.first(("finnhub", finnhub), ("fmp", fmp), ("alphavantage", vantage), ("twelvedata", twelve))
    lines = [f"{d['name']} ({d['symbol']})" + (f", {d['sector']}" if d["sector"] else "") + "."]
    if d["price"]:
        lines.append(f"Price {d['price']:,.2f} {d['currency']}" + (f", {d['change']:+.1f}% today" if d["change"] is not None else "") + (f"; the whole company is worth {d['size'] / 1000:,.0f} billion {d['currency']}" if d["size"] else "") + ".")
    if d.get("about"):
        lines.append(" ".join(re.split(r"(?<=[.!?]) ", d["about"])[:2]))
    if d["advice"]:
        a = d["advice"]
        lines.append(f"Analysts: {a.get('strongBuy', 0) + a.get('buy', 0)} say buy, {a.get('hold', 0)} hold, {a.get('sell', 0) + a.get('strongSell', 0)} sell. They say buy far more often than they are right, so take it as mood, not as advice.")
    lines += [f"- {t} {u}" for t, u in d["news"]]
    return "\n".join(lines), {**d, "source": source}


@SKILLS.add("pluto_bank_branch", r"(?:which|what) (?:bank )?branch (?:is|has|does) (?:the )?(?:ifsc )?(?P<i>[a-z]{4}0[a-z0-9]{6})(?: belong to)?", r"(?:look up |check |what is )?(?:the )?ifsc(?: code)? (?P<i2>[a-z]{4}0[a-z0-9]{6})")
def bank_branch(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """The branch behind an IFSC code, to check it before you send money.

    Say, for example: "which branch is SBIN0000300".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``i`` is the code.

    Returns:
        tuple[str, dict]: The branch behind an IFSC code, to check it before you send money.

    Raises:
        ValueError: When the code is wrong.
    """
    found = re.search(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", (m.get("i") or m.get("i2") or text).upper())
    if not found:
        raise ValueError("An IFSC code has 11 characters: four letters, a zero and six more")
    d = hub.get("ifsc", f"https://ifsc.razorpay.com/{found[0]}", ttl=86400 * 30)
    if not d:
        raise ValueError(f"There is no branch with the code {found[0]}. Don't send money to it; ask for the code again")
    ways = [k for k in ("UPI", "NEFT", "RTGS", "IMPS") if d.get(k)]
    return f"{found[0]} is {d['BANK']}, branch {str(d['BRANCH']).title()}, {str(d.get('CITY') or '').title()}, {str(d.get('STATE') or '').title()}. {'It takes ' + listed(ways) + '.' if ways else ''}".strip(), {k.lower(): d.get(k) for k in ("BANK", "BRANCH", "CITY", "STATE", "MICR", "IFSC")}


_FIGURES = {"inflation": ("FP.CPI.TOTL.ZG", "Inflation", "%"), "gdp growth": ("NY.GDP.MKTP.KD.ZG", "Growth of the economy", "%"), "economic growth": ("NY.GDP.MKTP.KD.ZG", "Growth of the economy", "%"), "gdp per person": ("NY.GDP.PCAP.CD", "GDP per person", "$"), "gdp per capita": ("NY.GDP.PCAP.CD", "GDP per person", "$"),
            "gdp": ("NY.GDP.MKTP.CD", "GDP", "$"), "unemployment": ("SL.UEM.TOTL.ZS", "Unemployment", "%"), "population": ("SP.POP.TOTL", "Population", ""), "life expectancy": ("SP.DYN.LE00.IN", "Life expectancy", " years"), "internet use": ("IT.NET.USER.ZS", "People who use the internet", "%"), "co2 per person": ("EN.GHG.CO2.PC.CE.AR5", "CO₂ per person", " t")}


def country_code(name: str) -> str:
    """The two letters of a country.

    Args:
        name (str): Its name.

    Returns:
        str: Such as IN.

    Raises:
        ValueError: When there is no such country.
    """
    from core.free_apis import find_country
    c = find_country(name)
    if not c:
        raise ValueError(f"I don't know a country called {name}")
    return str(c["code"])


@SKILLS.add("pluto_country_figures", rf"(?:what(?:'s| is| was) )?(?:the )?(?P<w>{'|'.join(sorted(_FIGURES, key=len, reverse=True))}) (?:rate )?(?:of|in) (?P<c>[a-z .'-]+?)(?: (?:this year|now|right now|today|lately))?")
def country_figures(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """A figure of a country over the last years, from the World Bank.

    Say, for example: "inflation in India".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``w`` is the figure, ``c`` the country.

    Returns:
        tuple[str, dict]: The figure.

    Raises:
        ValueError: When there is none.
    """
    what = (m.get("w") or next((k for k in _FIGURES if k in text.lower()), "")).lower()
    if what not in _FIGURES:
        raise ValueError(f"I can look up {listed(sorted(set(_FIGURES) - {'gdp per capita', 'economic growth'}))} of a country")
    where = re.sub(r"^the ", "", m.get("c") or "India", flags=re.I)
    code, name, unit = _FIGURES[what]
    doc = hub.get("worldbank", f"https://api.worldbank.org/v2/country/{country_code(where)}/indicator/{code}", {"format": "json", "per_page": 8}, ttl=86400)
    rows = [(r["date"], r["value"]) for r in (doc[1] if isinstance(doc, list) and len(doc) > 1 and doc[1] else []) if r.get("value") is not None]
    if not rows:
        raise ValueError(f"The World Bank has no figure for that")

    def show(v: float) -> str:
        """The value with its unit.

        Args:
            v (float): The figure.

        Returns:
            str: Such as "$3.9 trillion".
        """
        if unit == "$":
            return f"${v / 1e12:,.2f} trillion" if v >= 1e12 else f"${v / 1e9:,.1f} billion" if v >= 1e9 else f"${v:,.0f}"
        if not unit:
            return f"{v / 1e9:,.2f} billion" if v >= 1e9 else f"{v / 1e6:,.1f} million" if v >= 1e6 else f"{v:,.0f}"
        return f"{v:.1f}{unit}"
    title = doc[1][0]["country"]["value"]
    return f"{name} in {title}: {show(rows[0][1])} in {rows[0][0]}, the newest year the World Bank has." + (" Before that " + listed([f"{show(v)} in {y}" for y, v in rows[1:4]]) + "." if len(rows) > 1 else ""), {"figure": what, "country": title, "values": rows}


@SKILLS.add("pluto_mandi_price", r"(?:what(?:'s| is) )?(?:the )?(?:mandi|market|wholesale) (?:price|rate)s? (?:of|for) (?P<c>[a-z ()]+?)(?: in (?P<s>[a-z ]+?))?(?: (?:today|now))?")
def mandi(pluto: Any, text: str, m: dict) -> tuple[str, dict]:
    """What vegetables, fruit and grain cost in wholesale markets today.

    Say, for example: "mandi price of tomato in Maharashtra".

    Args:
        pluto (Any): Pluto, whose settings and web access are used.
        text (str): The request.
        m (dict): ``c`` is the crop, ``s`` the state.

    Returns:
        tuple[str, dict]: Lowest, usual and highest price.

    Raises:
        ValueError: When there is no price.
    """
    crop = (m.get("c") or "").strip().title()
    if not crop:
        raise ValueError("Which crop? For example \"mandi price of tomato in Maharashtra\"")
    state = (m.get("s") or "").strip().title() or None
    d = hub.get("datagovin", "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070", {"format": "json", "limit": 100, "filters[commodity]": crop, "filters[state]": state}, ttl=3600, timeout=25) or {}
    rows = [{"market": r["market"], "price": float(r["modal_price"]), "day": r["arrival_date"], "state": r["state"]} for r in d.get("records") or [] if str(r.get("modal_price") or "").replace(".", "", 1).isdigit() and float(r["modal_price"]) > 0]
    if not rows:
        raise ValueError(f"No market reported {crop.lower()}{f' in {state}' if state else ''} today. Names are those of the market list, such as Onion, Potato, Wheat or Paddy(Dhan)(Common)")
    rows.sort(key=lambda r: r["price"])
    mid = rows[len(rows) // 2]["price"]
    lo, hi = rows[0], rows[-1]
    return f"{crop}{f' in {state}' if state else ' in India'}, {rows[0]['day']}: usually {_rupees(mid / 100, 2)} a kilogram wholesale, from {_rupees(lo['price'] / 100, 2)} in {lo['market']} to {_rupees(hi['price'] / 100, 2)} in {hi['market']} ({len(rows)} reports). Shops ask more.", {"crop": crop, "state": state, "per_kg": round(mid / 100, 2), "markets": rows}
