# modules/pluto/holding_explainer.py

[Source](../../../../modules/pluto/holding_explainer.py) · [Index](../../README.md)

"Explain this holding": one stock or asset, what you own of it, how its price
has behaved, what the news is saying, and what the public filings show.

It gathers four things, each independently, so a failure in one never hides the
others (the reply names what it couldn't get):

1. Your position, from the ``investments`` table: quantity, average cost, and
   profit/loss at the live price.
2. Price behaviour, from the 1-year history ``market_data.fetch_price_history``
   already provides: 1-year and 3-month change, volatility, worst drawdown,
   distance from the 52-week high.
3. Recent headlines from Yahoo Finance's public search endpoint (no key). Only
   titles, publishers and dates are kept; they are untrusted text and are
   cleaned and length-limited before they go anywhere near a model.
4. Fundamentals. Indian tickers (.NS/.BO, which is what a bare name becomes in
   Pluto) use Yahoo Finance's quote-summary endpoint, which needs a cookie and
   "crumb" fetched first (the same handshake the yfinance library does). Other
   symbols use SEC EDGAR "company facts" via ``core.free_apis`` (US filers only).
   Crypto has neither, and the reply says so.

If the market database is connected, the indicator score from
``MarketIntelligenceManager`` is added too. The optional model-written summary
is told to use only the facts above and to treat headlines as data, not
instructions; it is labelled as model-written.

Not tested against the live endpoints in this build (no network access to them
where it was written): the news, Yahoo-summary and SEC parsers are exercised
with fixtures shaped like those responses. If Yahoo changes its handshake the
fundamentals section degrades to "couldn't get fundamentals", nothing else.

## _err

```python
_err(response: str) -> dict
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## clean_text

```python
clean_text(text: Any, limit: int=HEADLINE_MAX) -> str
```

Strip control characters, collapse whitespace, cut to ``limit``.

**Arguments**

- `text` (`Any`): The text to work on.
- `limit` (`int`): How many to give at most. Defaults to ``HEADLINE_MAX``.

**Returns**

- `str`: The cleaned text.

## price_stats

```python
price_stats(series: PriceSeries) -> dict
```

Behaviour of a close-price series. Pure arithmetic over ``series.closes``.

**Arguments**

- `series` (`PriceSeries`): The past prices.

**Returns**

- `dict`: A dictionary with ``ticker``, ``start_date``, ``end_date``, ``last``,
  ``change_period_pct``, ``change_3m_pct``, ``volatility_annual_pct``,
  ``max_drawdown_pct``, ``high``, ``low``, ``from_high_pct`` and ``bars``.

## fetch_news

```python
fetch_news(symbol: str, limit: int=NEWS_LIMIT) -> list[dict]
```

Recent headlines for ``symbol`` from Yahoo's public search endpoint.

Returns [] on any failure (and records throttling in the monitor); the
caller reports the gap. Each item: title, publisher, published (ISO date or None), link (https only).

**Arguments**

- `symbol` (`str`): The share's short name.
- `limit` (`int`): Maximum number of items to return. Defaults to ``NEWS_LIMIT``.

**Returns**

- `list[dict]`: Recent headlines for ``symbol`` from Yahoo's public search endpoint.

## _latest_annual

```python
_latest_annual(facts: dict, tags: list[str], unit: str='USD') -> Optional[dict]
```

Latest fiscal-year value (from a 10-K) for the first tag that has one.

**Arguments**

- `facts` (`dict`): What is known about the holding.
- `tags` (`list[str]`): Tags to attach.
- `unit` (`str`): The unit. Defaults to ``'USD'``.

**Returns**

- `Optional[dict]`: A dictionary with ``tag``, ``end``, ``val`` and ``prior``. None when there
  is nothing to give.

## _days_between

```python
_days_between(earlier: str, later: str) -> int
```

The days between two dates.

**Arguments**

- `earlier` (`str`): The earlier date.
- `later` (`str`): The later date.

**Returns**

- `int`: The days between two dates.

## summarise_sec_facts

```python
summarise_sec_facts(facts: dict) -> Optional[dict]
```

Headline fundamentals from an EDGAR company-facts payload; None if nothing usable.

**Arguments**

- `facts` (`dict`): What is known about the holding.

**Returns**

- `Optional[dict]`: The text.

## _raw

```python
_raw(block: Any, key: str) -> Optional[float]
```

Yahoo wraps numbers as {"raw": 0.12, "fmt": "12%"}; return the raw float or None.

**Arguments**

- `block` (`Any`): One figure as Yahoo sends it, often with the number inside.
- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: Yahoo wraps numbers as {"raw": 0.12, "fmt": "12%"}; return the raw float or
  None.

## summarise_yahoo_summary

```python
summarise_yahoo_summary(payload: dict) -> Optional[dict]
```

Headline ratios from a quoteSummary payload; None if nothing usable.

**Arguments**

- `payload` (`dict`): Request or event payload.

**Returns**

- `Optional[dict]`: The text.

## yahoo_fundamentals

```python
yahoo_fundamentals(symbol: str) -> Optional[dict]
```

Key ratios for an Indian-listed symbol via Yahoo's quote-summary endpoint.

Needs a session cookie and a crumb token first. Returns None on any failure
or while the source is in a rate-limit cooldown.

**Arguments**

- `symbol` (`str`): Ticker symbol.

**Returns**

- `Optional[dict]`: Key ratios for an Indian-listed symbol via Yahoo's quote-summary endpoint.
  None when there is nothing to give.

## default_fundamentals

```python
default_fundamentals(symbol: str, name: str) -> Optional[dict]
```

Yahoo for Indian-listed symbols, SEC for the rest.

**Arguments**

- `symbol` (`str`): Ticker symbol.
- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: Yahoo for Indian-listed symbols, SEC for the rest.

## sec_fundamentals

```python
sec_fundamentals(name: str) -> Optional[dict]
```

Fundamentals for a US-listed company by name, via core.free_apis. None if not found.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: Fundamentals for a US-listed company by name, via core.free_apis. None if
  ``not matches``.

## HoldingExplainer

```python
class HoldingExplainer
```

Holding explainer.

### HoldingExplainer.__init__

```python
__init__(db: Any=None, currency: str='₹', price_fn: Optional[Callable[[str, str], Optional[float]]]=None, history_fn: Callable[..., PriceSeries]=fetch_price_history, news_fn: Callable[[str], list]=fetch_news, fundamentals_fn: Callable[[str, str], Optional[dict]]=default_fundamentals, score_fn: Optional[Callable[[str], Optional[dict]]]=None, llm: Any=None)
```

Initialise the ``HoldingExplainer``.

**Arguments**

- `db` (`Any`): Database handle. Optional.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `price_fn` (`Optional[Callable[[str, str], Optional[float]]]`): Fetches a price. Optional.
- `history_fn` (`Callable[..., PriceSeries]`): Fetches past prices. Defaults to
  ``fetch_price_history``.
- `news_fn` (`Callable[[str], list]`): Fetches headlines. Defaults to ``fetch_news``.
- `fundamentals_fn` (`Callable[[str, str], Optional[dict]]`): Fetches a company's figures.
  Defaults to ``default_fundamentals``.
- `score_fn` (`Optional[Callable[[str], Optional[dict]]]`): Rates a share. Optional.
- `llm` (`Any`): Language-model client. Optional.

### HoldingExplainer._position

```python
_position(name: str) -> Optional[dict]
```

Your holding of a share, with gain or loss.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``type``, ``quantity``, ``avg_cost``,
  ``cost``, ``live_price``, ``value``, ``pnl`` and ``pnl_pct``. None if ``self.db is
  None`` or ``held_name is None``.

### HoldingExplainer.explain

```python
explain(entities: dict) -> dict
```

Explain why a holding stands where it does.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### HoldingExplainer._fmt

```python
_fmt(amount: float) -> str
```

Write an amount in your currency.

**Arguments**

- `amount` (`float`): Amount of money.

**Returns**

- `str`: The formatted text.

### HoldingExplainer._position_text

```python
_position_text(name: str, pos: Optional[dict]) -> str
```

Write your holding for the explanation.

**Arguments**

- `name` (`str`): Name to use.
- `pos` (`Optional[dict]`): Your holding of the share.

**Returns**

- `str`: Your holding for the explanation.

### HoldingExplainer._price_text

```python
_price_text(s: dict) -> str
```

Write how the price moved for the explanation.

**Arguments**

- `s` (`dict`): How the price moved.

**Returns**

- `str`: How the price moved for the explanation.

### HoldingExplainer._news_text

```python
_news_text(news: list[dict]) -> str
```

Write the headlines for the explanation.

**Arguments**

- `news` (`list[dict]`): The headlines.

**Returns**

- `str`: The headlines for the explanation.

### HoldingExplainer._fundamentals_text

```python
_fundamentals_text(f: dict) -> str
```

Write the company's figures for the explanation.

**Arguments**

- `f` (`dict`): Open file handle.

**Returns**

- `str`: The company's figures for the explanation.

### HoldingExplainer._yahoo_fundamentals_text

```python
_yahoo_fundamentals_text(f: dict) -> str
```

Write the company's figures from Yahoo for the explanation.

**Arguments**

- `f` (`dict`): Open file handle.

**Returns**

- `str`: The company's figures from Yahoo for the explanation.

### HoldingExplainer._score_text

```python
_score_text(q: dict) -> str
```

Write the indicator score for the explanation.

**Arguments**

- `q` (`dict`): The search query.

**Returns**

- `str`: The computed text.

### HoldingExplainer._summarise

```python
_summarise(name: str, facts: str) -> Optional[str]
```

Sum up the explanation in a few sentences; None without a language model.

**Arguments**

- `name` (`str`): Name to use.
- `facts` (`str`): What is known about the holding.

**Returns**

- `Optional[str]`: The text.
