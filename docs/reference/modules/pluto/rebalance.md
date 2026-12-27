# modules/pluto/rebalance.py

[Source](../../../../modules/pluto/rebalance.py) · [Index](../../README.md)

Rebalancing suggestions from drift against a target allocation.

Two ideas that sound alike and are not:

* ``optimize_portfolio`` (portfolio.py) asks "what mix would have had the best
  risk-adjusted return?" from past prices, and it picks the targets for you.
* This module takes targets YOU set ("60% stocks, 30% mutual funds, 10%
  crypto"), measures how far your holdings have drifted from them, and says
  what to move to get back. No market view is involved.

Targets are kept either by asset class (stock / mutual_fund / crypto, the
``type`` Pluto already assigns when you track an investment) or by individual
holding, never a mix of both, because a holding would be counted twice.
They must add up to 100 and must cover everything you hold: a held class with
no target is an error, not silently treated as "sell it all".

Valuation: live price x quantity where a live price can be fetched, otherwise
cost (quantity x buy price), and the reply says how many holdings were valued
at cost. All prices are assumed to be in one currency (Pluto's), as in the
rest of the module; mixed-currency portfolios are not handled.

Two ways to get back to target:

* rebalance: sell what is over, buy what is under, total unchanged.
* add new money: ``contribution`` is spread over the under-weight areas only,
  so nothing is sold. It will not fully fix a large drift, and says how far it got.

Nothing here knows about tax, fees or minimum lot sizes. The reply says so.

## RebalanceError

```python
class RebalanceError(ValueError)
```

A problem with the targets or holdings, phrased for the user.

## _label

```python
_label(text: str) -> str
```

Take the name out of a line such as "shares: 60%".

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The name out of a line such as "shares.

## parse_targets

```python
parse_targets(raw: Any) -> dict[str, float]
```

``"60 stocks, 30 mutual funds, 10 crypto"`` or a dict -> {label: percent}.

Labels that name an asset class are normalised to ``stock`` / ``mutual_fund``
/ ``crypto``; anything else is kept as a holding name. Raises RebalanceError.

**Arguments**

- `raw` (`Any`): The value as you said it.

**Returns**

- `dict[str, float]`: The parsed targets.

**Raises**

- `RebalanceError`: If ``abs(total - 100.0) > SUM_TOLERANCE``.

## target_mode

```python
target_mode(targets: dict[str, float]) -> str
```

'type' when every label is an asset class, 'holding' when none is.

**Arguments**

- `targets` (`dict[str, float]`): The share that each kind should have.

**Returns**

- `str`: The text.

**Raises**

- `RebalanceError`: When nothing above fits.

## RebalanceAdvisor

```python
class RebalanceAdvisor
```

Rebalance advisor.

### RebalanceAdvisor.__init__

```python
__init__(db: Any=None, currency: str='₹', price_fn: Optional[Callable[[str, str], Optional[float]]]=None)
```

Initialise the ``RebalanceAdvisor``.

**Arguments**

- `db` (`Any`): Database handle. Optional.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `price_fn` (`Optional[Callable[[str, str], Optional[float]]]`): Fetches a price. Optional.

### RebalanceAdvisor.get_targets

```python
get_targets() -> Optional[dict]
```

Your target mix.

**Returns**

- `Optional[dict]`: A dictionary with ``mode`` and ``targets``. None when there is nothing
  to give.

### RebalanceAdvisor.set_targets

```python
set_targets(entities: dict) -> dict
```

Set your target mix.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RebalanceAdvisor._holdings

```python
_holdings() -> tuple[list[dict], list[str]]
```

Aggregate rows by name -> ([{name,type,qty,cost,price,value,at_cost}], names without a quantity).

**Returns**

- `tuple[list[dict], list[str]]`: In this order: ``holdings`` and ``no_qty``.

### RebalanceAdvisor.suggest

```python
suggest(entities: dict) -> dict
```

Say what to buy or sell to get back to your target mix.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### RebalanceAdvisor._new_money_moves

```python
_new_money_moves(rows: list[dict], total: float, contribution: float) -> list[dict]
```

Spread ``contribution`` over under-weight buckets in proportion to their shortfall.

**Arguments**

- `rows` (`list[dict]`): Database rows.
- `total` (`float`): The sum.
- `contribution` (`float`): What you want to invest now.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### RebalanceAdvisor._render

```python
_render(rows, total, threshold, breached, moves, contribution, at_cost, no_qty, mode) -> str
```

Write what to buy or sell.

**Arguments**

- `rows`: Database rows.
- `total`: The sum.
- `threshold`: Threshold to compare against.
- `breached`: Whether something is outside its limits.
- `moves`: What to buy and sell.
- `contribution`: What you want to invest now.
- `at_cost`: The holdings that are counted at their purchase price, as no price was found.
- `no_qty`: The holdings without a quantity.
- `mode`: Mode to run in.

**Returns**

- `str`: What to buy or sell.

### RebalanceAdvisor._move_text

```python
_move_text(m: dict, buy: bool) -> str
```

Say what to buy or sell.

**Arguments**

- `m` (`dict`): What to buy or sell.
- `buy` (`bool`): True for buying, False for selling.

**Returns**

- `str`: The finished text.

## _targets_text

```python
_targets_text(targets: dict[str, float]) -> str
```

Write the target mix as lines.

**Arguments**

- `targets` (`dict[str, float]`): The share that each kind should have.

**Returns**

- `str`: The target mix as lines.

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

## _err

```python
_err(response: str) -> dict
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
