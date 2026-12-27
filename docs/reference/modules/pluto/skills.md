# modules/pluto/skills.py

[Source](../../../../modules/pluto/skills.py) · [Index](../../README.md)

Pluto's deeper planning: a day-by-day cash flow with the chance of running short, and dividing a monthly amount over
debts, a safety cushion and goals. Both only calculate; nothing is paid or moved, and neither is financial advice.

## simulate

```python
simulate(start: float, days: int, today: date, fixed: list[tuple[int, float]], daily: np.ndarray, runs: int=3000, seed: int=5) -> np.ndarray
```

Many possible courses of a balance.

**Arguments**

- `start` (`float`): Money now.
- `days` (`int`): How far ahead.
- `today` (`date`): The day that counts as today.
- `fixed` (`list[tuple[int, float]]`): Day of the month and amount; income is positive, bills are negative.
- `daily` (`np.ndarray`): Everyday spending on past days, including days with none.
- `runs` (`int`): How many courses. Defaults to ``3000``.
- `seed` (`int`): Random seed. Defaults to ``5``.

**Returns**

- `np.ndarray`: Balances, runs by days.

## cash_flow

```python
cash_flow(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

Your likely balance day by day, from income, bills, loan instalments and how you really spend.

Say, for example: "show my cash flow for 60 days".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` and ``unit`` for the period, ``bal`` for the balance now.

**Returns**

- `tuple[str, dict]`: The forecast.

## set_pay_day

```python
set_pay_day(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

Remember on which day of the month your salary comes.

Say, for example: "my payday is the 28th".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): ``d``, the day.

**Returns**

- `tuple[str, dict]`: The confirmation.

## allocate

```python
allocate(amount: float, cushion_gap: float, loans: list[dict], goals: list[dict], best_return: float) -> tuple[list[dict], float]
```

Divide a monthly amount.

Order: a one-month safety cushion, debts that cost more than investing is likely to earn, the rest of the cushion,
then goals. When the goals together need more than is left, each gets the same share of what it needs, so that no
goal is given up without telling you.

**Arguments**

- `amount` (`float`): Money a month.
- `cushion_gap` (`float`): What is missing from the safety cushion.
- `loans` (`list[dict]`): ``name``, ``balance`` and ``annual_rate``.
- `goals` (`list[dict]`): ``name``, ``sip`` (needed a month) and ``left_years``.
- `best_return` (`float`): Yearly return, in percent, that investing might bring.

**Returns**

- `tuple[list[dict], float]`: ``name``, ``amount`` and ``why`` of each part, and what is left over.

## split_savings

```python
split_savings(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

Divide what you can save a month over a cushion, debts and goals.

Say, for example: "how should I split 40000 a month between my goals".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): ``x``, the amount.

**Returns**

- `tuple[str, dict]`: The division.
