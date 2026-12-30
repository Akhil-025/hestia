# modules/pluto/networth.py

[Source](../../../../modules/pluto/networth.py) · [Index](../../README.md)

Multi-currency net worth.

Pluto's ``investments`` table has no currency column and every other feature
assumes one currency. Rather than change that schema, the currency of a holding
is kept as a small ``{name: ISO code}`` map in the settings table. A holding
without an entry is taken to be in the home currency, except that ``.NS`` / ``.BO`` names
are INR. The reply says how many were assumed, because a wrong assumption
is the main way this total can mislead.

Valuation: live price x quantity where a live price exists, otherwise cost.
A stock's live price is taken to be in the holding's own currency (that is how
Yahoo quotes a listing). Crypto live prices come from CoinGecko in INR, so those
are converted from INR whatever the holding's currency is set to.

Conversion uses ``fx_fn(from, to)``. A holding whose rate cannot be fetched is
left out of the total and named, so the total is then a floor, not a sum.
Only investments are counted: no cash, property or loans.

## parse_currency

```python
parse_currency(raw: Any) -> Optional[str]
```

ISO code for '$', 'dollars', 'usd', 'EUR' ...; None when not recognised.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `Optional[str]`: The parsed currency.

## base_code

```python
base_code(symbol: str) -> str
```

The currency of a symbol; rupees when it is unknown.

**Arguments**

- `symbol` (`str`): Ticker symbol.

**Returns**

- `str`: The currency of a symbol; rupees when it is unknown.

## _key

```python
_key(name: str) -> str
```

Write a name so that spellings can be compared.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: A name so that spellings can be compared.

## aggregate_lots

```python
aggregate_lots(investments: list[dict]) -> dict
```

name(lower) -> {name, type, quantity, cost}, summing every lot of that holding.

**Arguments**

- `investments` (`list[dict]`): The investments.

**Returns**

- `dict`: A dictionary with the details.

## NetWorth

```python
class NetWorth
```

Net worth.

### NetWorth.__init__

```python
__init__(db: Any, base_currency: str='INR', symbol: str='₹', price_fn: Optional[Callable[[str, str], Optional[float]]]=None, fx_fn: Optional[Callable[[str, str], float]]=None)
```

Initialise the ``NetWorth``.

**Arguments**

- `db` (`Any`): Database handle.
- `base_currency` (`str`): Your currency, such as ``INR``. Defaults to ``'INR'``.
- `symbol` (`str`): Ticker symbol. Defaults to ``'₹'``.
- `price_fn` (`Optional[Callable[[str, str], Optional[float]]]`): Fetches a price. Optional.
- `fx_fn` (`Optional[Callable[[str, str], float]]`): Fetches the rate between two currencies.
  Optional.

### NetWorth._load

```python
_load() -> dict
```

Read in which currency each holding is priced.

**Returns**

- `dict`: What was read.

### NetWorth._save

```python
_save(mapping: dict) -> None
```

Save in which currency each holding is priced.

**Arguments**

- `mapping` (`dict`): Which holding has which value.

### NetWorth._currency_of

```python
_currency_of(name: str, mapping: dict) -> tuple[str, bool]
```

(ISO code, was_assumed).

**Arguments**

- `name` (`str`): Name to use.
- `mapping` (`dict`): Which holding has which value.

**Returns**

- `tuple[str, bool]`: (ISO code, was_assumed).

### NetWorth.set_currency

```python
set_currency(entities: dict) -> dict
```

Set in which currency a holding is priced.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### NetWorth._rest

```python
_rest() -> dict[str, float]
```

What counts besides investments, as far as you told Pluto.

**Returns**

- `dict[str, float]`: ``savings``, ``other`` assets, ``loans`` and what you have ``owed`` to people.

### NetWorth.net_worth

```python
net_worth(entities: Optional[dict]=None) -> dict
```

Work out what you own at today's prices, in your currency.

**Arguments**

- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _reply

```python
_reply(text: str, confidence: float=0.9, data: Optional[dict]=None) -> dict
```

Build an answer.

**Arguments**

- `text` (`str`): The text to work on.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.
- `data` (`Optional[dict]`): Input data. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
