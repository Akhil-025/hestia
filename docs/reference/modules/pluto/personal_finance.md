# modules/pluto/personal_finance.py

[Source](../../../../modules/pluto/personal_finance.py) · [Index](../../README.md)

Personal finance manager with improved error handling, caching, and LLM client.

## _clean_asset_name

```python
_clean_asset_name(text: str) -> str
```

The asset itself, without the request around it: "track bitcoin's price" -> "bitcoin".

**Arguments**

- `text` (`str`): A name, or the whole request.

**Returns**

- `str`: The name; may be empty.

## _parse_investment_text

```python
_parse_investment_text(raw: str) -> dict
```

Name, quantity and buy price from a sentence like "bought 10 TCS at 3800".

**Arguments**

- `raw` (`str`): The user's words.

**Returns**

- `dict`: ``name`` (may be empty), ``quantity`` and ``price`` (None when not stated).

## LivePriceResult

```python
class LivePriceResult
```

Live price result record.

### LivePriceResult.available

```python
available() -> bool
```

Whether a price was found.

**Returns**

- `bool`: True if a price was found, otherwise False.

## PlutoError

```python
class PlutoError(Exception)
```

Base exception for Pluto failures.

## LivePriceFetchError

```python
class LivePriceFetchError(PlutoError)
```

Raised when a live price cannot be retrieved.

## LivePriceUnknown

```python
class LivePriceUnknown(LivePriceFetchError)
```

The price source has no such name (HTTP 404). Asking again can't help.

## LivePriceThrottled

```python
class LivePriceThrottled(LivePriceFetchError)
```

The price source answered HTTP 429. Not retried.

## _ok

```python
_ok(response: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a normal answer.

**Arguments**

- `response` (`str`): Response to inspect.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _friendly_price_error

```python
_friendly_price_error(error: str) -> str
```

A short, speakable reason for a failed price lookup. The full error (URLs, proxy and socket details) is
already in the log; reading it aloud in voice mode helps nobody.

**Arguments**

- `error` (`str`): What went wrong.

**Returns**

- `str`: A short, speakable reason for a failed price lookup.

## _err

```python
_err(response: str) -> dict
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## PersonalFinanceManager

```python
class PersonalFinanceManager
```

Personal finance manager.

### PersonalFinanceManager.__init__

```python
__init__(config: PlutoConfig, db_manager: Optional[DatabaseManager]=None, llm_client: Optional[LLMClient]=None, metrics: Optional[MetricsCollector]=None)
```

Initialise the ``PersonalFinanceManager``.

**Arguments**

- `config` (`PlutoConfig`): Configuration mapping.
- `db_manager` (`Optional[DatabaseManager]`): The money database. Optional.
- `llm_client` (`Optional[LLMClient]`): The language model. Optional.
- `metrics` (`Optional[MetricsCollector]`): Counts and times the calls. Optional.

### PersonalFinanceManager._repair_investment_names

```python
_repair_investment_names() -> None
```

Older versions could save a whole sentence as the holding ("bought 10 shares of tcs at 3800"), which has no price and
counts as nothing. Read the name, number and price out of it.

### PersonalFinanceManager.get_context

```python
get_context() -> dict
```

Tell the other modules what you spent and on what.

**Returns**

- `dict`: A dictionary with ``pluto_total_spent``, ``pluto_top_category`` and
  ``pluto_categories``.

### PersonalFinanceManager.log_expense

```python
log_expense(entities: dict) -> dict
```

Save an expense and guess its category.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager.budget_summary

```python
budget_summary() -> dict
```

Say how much was spent on what.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager.track_investment

```python
track_investment(entities: dict) -> dict
```

Save a purchase, and compare it with today's price.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager._spending_period

```python
_spending_period(text: str, today: date) -> Optional[tuple[date, date, str]]
```

The period a question about spending names.

**Arguments**

- `text` (`str`): The request.
- `today` (`date`): The day that counts as today.

**Returns**

- `Optional[tuple[date, date, str]]`: First day, the day after the last, and its name; None when it names none.

### PersonalFinanceManager.spending_answer

```python
spending_answer(entities: dict) -> dict
```

Answer "how much did I spend (on food) (this month)", or give the whole report.

**Arguments**

- `entities` (`dict`): ``category``, ``period`` and ``raw_query``. All optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager.spending_report

```python
spending_report() -> dict
```

Say how you spent your money, with the latest expenses.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager.convert_currency

```python
convert_currency(entities: dict) -> dict
```

Convert an amount between currencies via Frankfurter (ECB rates,
free, no key, no rate limit). New intent: `convert_currency`.

Expected entities: amount, from_currency (or 'from'), to_currency
(or 'to'); to_currency defaults to the module's configured
currency symbol's ISO code when not supplied and inferable.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager.company_lookup

```python
company_lookup(entities: dict) -> dict
```

Lightweight macro/company context using two free, keyless-ish
sources: SEC EDGAR (company lookup, always free) and FRED
(macro series, needs an optional FRED_API_KEY — degrades to
"unavailable" rather than erroring when absent).

New intent: `company_lookup`. Deliberately named apart from
modules/pluto/market_intelligence.py's `MarketIntelligenceManager`
(a separate Postgres/Redis/XGBoost quant pipeline via
`analyze_asset`) — this is a much lighter, free-data-only path for
"what does the public record say about X" questions.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### PersonalFinanceManager._sanitize_input

```python
_sanitize_input(text: str) -> str
```

Sanitize user input to prevent prompt injection and control characters.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned input.

### PersonalFinanceManager._infer_category

```python
_infer_category(description: str, amount: float) -> str
```

Guess an expense's category from its words, and ask the language model when they say
nothing.

**Arguments**

- `description` (`str`): What the money was spent on.
- `amount` (`float`): Amount of money.

**Returns**

- `str`: An expense's category from its words.

### PersonalFinanceManager._fmt

```python
_fmt(amount: float) -> str
```

Write an amount in your currency.

**Arguments**

- `amount` (`float`): Amount of money.

**Returns**

- `str`: The formatted text.

### PersonalFinanceManager._advice_facts

```python
_advice_facts(totals: list[dict], grand: float) -> str
```

Deterministic targets. Weekly figures assume the logged total spans
about a month (4.33 weeks); a 20% cut is suggested on the top category.

**Arguments**

- `totals` (`list[dict]`): The sums.
- `grand` (`float`): The sum of all.

**Returns**

- `str`: Deterministic targets.

### PersonalFinanceManager._breakdown_text

```python
_breakdown_text(totals: list[dict], grand: float) -> str
```

Write the spending by category as lines.

**Arguments**

- `totals` (`list[dict]`): The sums.
- `grand` (`float`): The sum of all.

**Returns**

- `str`: The spending by category as lines.

### PersonalFinanceManager._fetch_live_price

```python
_fetch_live_price(name: str, asset_type: str) -> LivePriceResult
```

Fetch live price with retries.

**Arguments**

- `name` (`str`): Name to use.
- `asset_type` (`str`): The kind of investment: share, fund or cryptocurrency.

**Returns**

- `LivePriceResult`: The ``LivePriceResult``.

### PersonalFinanceManager._fetch_crypto_price

```python
_fetch_crypto_price(name: str) -> LivePriceResult
```

Fetch the price of a cryptocurrency.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `LivePriceResult`: The price of a cryptocurrency.

**Raises**

- `LivePriceFetchError`: If ``slug not in data``.
- `LivePriceThrottled`: If ``MONITOR.note_http('coingecko', getattr(response, 'status_code', Non...``.

### PersonalFinanceManager._fetch_yahoo_price

```python
_fetch_yahoo_price(name: str) -> LivePriceResult
```

Fetch the price of a share.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `LivePriceResult`: The price of a share.

**Raises**

- `LivePriceFetchError`: If ``price is None``.
- `LivePriceThrottled`: If ``MONITOR.note_http('yahoo_quote', getattr(response, 'status_code', N...``.

### PersonalFinanceManager._classify_asset

```python
_classify_asset(name: str) -> str
```

Sort an investment into share, fund or cryptocurrency by its name.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: The group it belongs to.

### PersonalFinanceManager._build_investment_lines

```python
_build_investment_lines(name: str, asset_type: str, quantity: float, buy_price: float, live: LivePriceResult) -> list[str]
```

Write a purchase with its present value.

**Arguments**

- `name` (`str`): Name to use.
- `asset_type` (`str`): The kind of investment: share, fund or cryptocurrency.
- `quantity` (`float`): How many pieces.
- `buy_price` (`float`): What was paid for one piece.
- `live` (`LivePriceResult`): What the price search found.

**Returns**

- `list[str]`: A purchase with its present value.
