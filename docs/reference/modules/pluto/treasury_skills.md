# modules/pluto/treasury_skills.py

[Source](../../../../modules/pluto/treasury_skills.py) · [Index](../../README.md)

Thirteen weeks of money in and out, once as expected and once with your largest customer a month late, and the unpaid invoices it
needs for that. It only reads and calculates: nothing is paid, moved or cancelled, and it doesn't replace an accountant.

## receivable

```python
receivable(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

Note an invoice somebody still has to pay, or that it was paid.

Say, for example: "add an unpaid invoice to Asha Engineering: 45000 due 20 January", then "Asha Engineering paid the invoice".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` with ``q``, or ``paid`` with ``no`` and ``on``.

**Returns**

- `tuple[str, dict]`: A confirmation.

**Raises**

- `ValueError`: Without an amount, or when no such invoice is open.

## _past

```python
_past(words: str, today: date) -> date
```

A day that has been.

**Arguments**

- `words` (`str`): Such as "on 3 January"; today when empty.
- `today` (`date`): The day that counts as today.

**Returns**

- `date`: The day, never later than today.

## lateness

```python
lateness(rows: list[dict]) -> dict[str, int]
```

How many days late each customer usually pays.

**Arguments**

- `rows` (`list[dict]`): Paid invoices with ``name`` and ``late``.

**Returns**

- `dict[str, int]`: The median by name, for those who are usually late.

## closing

```python
closing(path: Path) -> Optional[float]
```

The last balance in a bank export.

**Arguments**

- `path` (`Path`): The .csv or .xlsx file.

**Returns**

- `Optional[float]`: The balance of the latest day; None when the file has no such column.

## weeks_of

```python
weeks_of(start: float, first: date, flows: list[tuple[date, float]], spend: float) -> list[dict]
```

Money in, money out and the balance of each week.

**Arguments**

- `start` (`float`): The balance before the first day.
- `first` (`date`): The first day.
- `flows` (`list[tuple[date, float]]`): Day and amount; money out is negative.
- `spend` (`float`): Everyday spending in a week.

**Returns**

- `list[dict]`: ``from`` (ISO), ``in``, ``out`` and ``end`` of thirteen weeks.

## monthly

```python
monthly(day: int, amount: float, first: date) -> list[tuple[date, float]]
```

A payment that comes every month, over the thirteen weeks.

**Arguments**

- `day` (`int`): Day of the month; the last day in shorter months.
- `amount` (`float`): Negative for money out.
- `first` (`date`): The first day.

**Returns**

- `list[tuple[date, float]]`: Each time it falls due.

## cash_forecast

```python
cash_forecast(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

Thirteen weeks of cash, as expected and with your largest customer a month late, with the lowest week and three ways to raise it.

Say, for example: "13 week cash forecast from statement.csv" or "when does my cash get tight with 42000".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request; it may name a bank export or the balance now.
- `m` (`dict`): ``rest`` of the request.

**Returns**

- `tuple[str, dict]`: Both forecasts, what to do, and every assumption.

**Raises**

- `ValueError`: When there is no balance to start from, or nothing to forecast.

## _ways

```python
_ways(case: list[dict], at: int, today: date, open_: list[dict], comes: dict[int, date], flows: list, spend: float, M: Any) -> list[str]
```

Up to three ways to have more in the lowest week, each with what it brings there.

**Arguments**

- `case` (`list[dict]`): The weeks.
- `at` (`int`): Which is the lowest.
- `today` (`date`): The day that counts as today.
- `open_` (`list[dict]`): Unpaid invoices.
- `comes` (`dict[int, date]`): When each is expected.
- `flows` (`list`): Day, amount and name of everything else.
- `spend` (`float`): Everyday spending in a week.
- `M` (`Any`): Writes an amount.

**Returns**

- `list[str]`: The ways, the most effective first.
