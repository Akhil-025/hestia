# core/free_apis.py

[Source](../../../core/free_apis.py) · [Index](../README.md)

Centralized client library for free public APIs (from the public-apis/
public-apis directory: https://github.com/public-apis/public-apis) used
across Hestia's modules (Pluto, Apollo, Artemis, Dionysus, Ares, Chronos).

Design notes
------------
- Every function is a plain module-level function returning either a
  plain dict/list of results or raising ``FreeAPIError`` on failure. No
  function ever raises requests' own exception types — callers only ever
  need to catch ``FreeAPIError``.
- All calls use a short, explicit timeout and never retry internally;
  retry policy belongs to the caller (most modules already have a
  ``retry`` decorator — see modules/pluto/retry.py for the pattern).
- No API key is required for anything in this file. A couple of entries
  (FRED, NewsAPI) accept an *optional* key via env var and silently
  degrade to "unavailable" if it's not set, rather than raising, so
  Hestia keeps working out of the box.
- Every client caches nothing itself — callers that want caching (e.g.
  Chronos re-checking the same holiday within a session) should wrap
  these calls, e.g. via functools.lru_cache with a short TTL substitute.

Covered APIs (all free / keyless unless noted)
-----------------------------------------------
Currency / Finance
    - Frankfurter            https://frankfurter.dev                (ECB FX rates)
    - SEC EDGAR               https://www.sec.gov/edgar               (US public company filings)
    - FRED*                   https://fred.stlouisfed.org             (*needs free FRED_API_KEY)

Health / Food
    - Open Food Facts        https://world.openfoodfacts.org
    - wger Workout Manager   https://wger.de/api/v2

Calendar / Productivity
    - holidays (a package)    https://pypi.org/project/holidays       (public holidays without the internet)
    - Nager.Date              https://date.nager.at                   (public holidays abroad, if the package is missing)
    - Bored API                https://bored-api.appbrewery.com        (activity suggestions)

Entertainment
    - TheAudioDB              https://www.theaudiodb.com               (music metadata, key "2" test key)
    - TheMealDB                https://www.themealdb.com                (recipes, key "1" test key)
    - TheCocktailDB            https://www.thecocktaildb.com            (cocktails, key "1" test key)
    - Open Trivia DB           https://opentdb.com                      (trivia questions)

Geo / Misc
    - config/countries.json    https://github.com/mledoze/countries     (country metadata, on this computer; ODbL licence)

## FreeAPIError

```python
class FreeAPIError(Exception)
```

Raised whenever any client in this module fails to produce a result.

## _get

```python
_get(url: str, *, params: Optional[dict]=None, headers: Optional[dict]=None, timeout: int=_DEFAULT_TIMEOUT) -> Any
```

Fetch JSON from a public service.

**Arguments**

- `url` (`str`): URL to fetch or open.
- `params` (`Optional[dict]`): The details to send along. Optional.
- `headers` (`Optional[dict]`): What to send along with the request. Optional.
- `timeout` (`int`): Timeout in seconds. Defaults to ``_DEFAULT_TIMEOUT``.

**Returns**

- `Any`: The value of ``resp.json()``.

**Raises**

- `FreeAPIError`: When the wrapped operation fails.

## convert_currency

```python
convert_currency(amount: float, from_currency: str, to_currency: str) -> float
```

Convert `amount` from one ISO currency code to another via Frankfurter.

**Arguments**

- `amount` (`float`): Amount of money.
- `from_currency` (`str`): The currency you have.
- `to_currency` (`str`): The currency you want.

**Returns**

- `float`: The converted value.

**Raises**

- `FreeAPIError`: If ``to_currency not in rates``.

## fx_rate

```python
fx_rate(from_currency: str, to_currency: str) -> float
```

Return the current 1-unit exchange rate from_currency -> to_currency.

**Arguments**

- `from_currency` (`str`): The currency you have.
- `to_currency` (`str`): The currency you want.

**Returns**

- `float`: The current 1-unit exchange rate from_currency -> to_currency.

## sec_company_facts

```python
sec_company_facts(cik: str) -> dict
```

Fetch a public company's SEC 'company facts' (financial data over time)
by CIK (Central Index Key, e.g. '0000320193' for Apple).

**Arguments**

- `cik` (`str`): The company's number at the US stock exchange authority.

**Returns**

- `dict`: A public company's SEC 'company facts' (financial data over time) by CIK (Central
  Index Key.

## sec_company_search

```python
sec_company_search(company_name: str) -> list[dict]
```

Look up ticker/CIK candidates for a company name using SEC's public
company_tickers.json index (small, cached by SEC at the edge).

**Arguments**

- `company_name` (`str`): The company's name.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

**Raises**

- `FreeAPIError`: If ``not isinstance(company_name, str) or not company_name.strip()``.

## fred_series_latest

```python
fred_series_latest(series_id: str) -> Optional[float]
```

Return the latest observed value for a FRED economic series
(e.g. 'CPIAUCSL' for US CPI). Returns None (not an error) if
FRED_API_KEY isn't configured, so callers can treat it as
"macro context unavailable" rather than a hard failure.

**Arguments**

- `series_id` (`str`): Identifier of the series.

**Returns**

- `Optional[float]`: The latest observed value for a FRED economic series (e.g. 'CPIAUCSL' for
  US CPI). None when there is nothing to give.

## food_lookup

```python
food_lookup(query: str, limit: int=5) -> list[dict]
```

Search Open Food Facts by product name; returns simplified records.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## exercise_lookup

```python
exercise_lookup(query: str, limit: int=5) -> list[dict]
```

Search wger's public exercise database by (English) name substring.

**Arguments**

- `query` (`str`): The user's query.
- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

## public_holidays

```python
public_holidays(year: int, country_code: str='IN') -> list[dict]
```

All public holidays for a given year/country (ISO 3166-1 alpha-2).

**Arguments**

- `year` (`int`): The year.
- `country_code` (`str`): The country's two letters, such as ``IN``. Defaults to ``'IN'``.

**Returns**

- `list[dict]`: All public holidays for a given year/country (ISO 3166-1 alpha-2).

## is_public_holiday

```python
is_public_holiday(iso_date: str, country_code: str='IN') -> Optional[str]
```

Return the holiday's local name if `iso_date` (YYYY-MM-DD) is a public
holiday in `country_code`, else None.

**Arguments**

- `iso_date` (`str`): The day as ``YYYY-MM-DD``.
- `country_code` (`str`): The country's two letters, such as ``IN``. Defaults to ``'IN'``.

**Returns**

- `Optional[str]`: The holiday's local name if `iso_date` (YYYY-MM-DD) is a public holiday in
  `country_code`, else None.

## suggest_activity

```python
suggest_activity(activity_type: Optional[str]=None) -> dict
```

Suggest a random activity to fight stagnation/boredom. Falls back to a
static local list if the remote service is unavailable.

**Arguments**

- `activity_type` (`Optional[str]`): The kind of activity, such as ``cooking``; None for any.

**Returns**

- `dict`: A random activity to fight stagnation/boredom.

## audiodb_artist_lookup

```python
audiodb_artist_lookup(artist_name: str) -> Optional[dict]
```

Look up an artist's bio/genre/style from TheAudioDB (when Deezer has nothing).

**Arguments**

- `artist_name` (`str`): The artist's name.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``genre``, ``style``, ``bio`` and
  ``formed_year``. None if ``not artists``.

## audiodb_top_tracks

```python
audiodb_top_tracks(artist_name: str, limit: int=5) -> list[dict]
```

Return an artist's most popular tracks (when Deezer has nothing).

**Arguments**

- `artist_name` (`str`): The artist's name.
- `limit` (`int`): Maximum number of items to return. Defaults to ``5``.

**Returns**

- `list[dict]`: An artist's most popular tracks (when Deezer has nothing).

## meal_suggestion

```python
meal_suggestion(cuisine: Optional[str]=None) -> Optional[dict]
```

Random meal idea, optionally filtered by cuisine/area (e.g. 'Indian').

**Arguments**

- `cuisine` (`Optional[str]`): The kitchen of a country. Optional.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``area`` and ``category``. None if ``not
  meals``.

## cocktail_suggestion

```python
cocktail_suggestion() -> Optional[dict]
```

Random cocktail idea for `plan_outing` / date-night suggestions.

**Returns**

- `Optional[dict]`: A dictionary with ``name`` and ``glass``. None if ``not drinks``.

## trivia_question

```python
trivia_question(category: Optional[int]=None, difficulty: Optional[str]=None) -> Optional[dict]
```

One random trivia question — used to spice up `plan_outing` suggestions.

**Arguments**

- `category` (`Optional[int]`): Category name. Optional.
- `difficulty` (`Optional[str]`): How hard the question may be. Optional.

**Returns**

- `Optional[dict]`: A dictionary with ``question``, ``correct_answer``, ``category`` and
  ``difficulty``. None if ``not results``.

## find_country

```python
find_country(name: str) -> Optional[dict]
```

A country by its name, a short form of it or its two letters.

**Arguments**

- `name` (`str`): Such as "Bhutan", "the UK" or "NP".

**Returns**

- `Optional[dict]`: ``name``, ``official``, ``code``, ``capital``, ``region``, ``currencies``, ``languages``, ``borders``, ``area``, ``dial``.

## country_info

```python
country_info(name: str) -> Optional[dict]
```

Basic country metadata (capital, region, currencies, languages).

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[dict]`: A dictionary with ``name``, ``capital``, ``region``, ``currencies`` and
  ``languages``. None if ``not c``.
