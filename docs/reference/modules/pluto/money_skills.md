# modules/pluto/money_skills.py

[Source](../../../../modules/pluto/money_skills.py) · [Index](../../README.md)

Compares your bank statement with what you logged, shows everything about your money at a glance, and keeps an eye on
subscriptions: what they cost a year, which became dearer and which came twice.

## when

```python
when(s: Any) -> Optional[date]
```

A date as Indian banks write it.

**Arguments**

- `s` (`Any`): The cell.

**Returns**

- `Optional[date]`: The date, or None.

## money

```python
money(s: Any) -> Optional[float]
```

An amount.

**Arguments**

- `s` (`Any`): The cell, such as "1,234.50 Dr".

**Returns**

- `Optional[float]`: The amount without its sign, or None.

## statement

```python
statement(path: Path) -> list[dict]
```

The payments in a bank or card statement.

**Arguments**

- `path` (`Path`): A .csv or .xlsx file as downloaded from the bank.

**Returns**

- `list[dict]`: ``day``, ``what``, ``amount`` and ``out`` (True for money that left).

**Raises**

- `ValueError`: When the columns can't be recognised.

## shop

```python
shop(what: str) -> str
```

The name of who was paid, out of a bank's description.

**Arguments**

- `what` (`str`): Such as "UPI-SWIGGY-swiggy@icici-4123 PAYMENT".

**Returns**

- `str`: Such as "swiggy".

## match

```python
match(bank: list[dict], mine: list[dict]) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]
```

Pair what the bank saw with what you logged: same amount, at most four days apart, nearest and best named first.

**Arguments**

- `bank` (`list[dict]`): Money that left, from ``statement``.
- `mine` (`list[dict]`): Your entries, in the same form.

**Returns**

- `tuple[list[tuple[dict, dict]], list[dict], list[dict]]`: Pairs, only at the bank, only in your entries.

## logged

```python
logged(pl: Any, a: date, b: date) -> list[dict]
```

Your entries between two days.

**Arguments**

- `pl` (`Any`): Pluto.
- `a` (`date`): From.
- `b` (`date`): To, included.

**Returns**

- `list[dict]`: ``day``, ``what``, ``amount`` and ``category``.

## reconcile

```python
reconcile(pl: Any, text: str, m: dict) -> Any
```

Compare a bank statement with your entries, and add what you forgot after a yes.

Say, for example: "reconcile my expenses with statement.csv".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request with the file's name.
- `m` (`dict`): Unused.

**Returns**

- `Any`: The differences with a question, or what was added.

## guess

```python
guess(words: str) -> str
```

A category from the name of a shop.

**Arguments**

- `words` (`str`): The name.

**Returns**

- `str`: The category; "Other" when nothing fits.

## subscriptions

```python
subscriptions(rows: list[dict], today: date) -> list[dict]
```

Payments that come back in the same rhythm.

**Arguments**

- `rows` (`list[dict]`): ``day``, ``what`` and ``amount``.
- `today` (`date`): The day that counts as today.

**Returns**

- `list[dict]`: ``name``, ``every`` (days), ``amount``, ``year`` (a year's cost), ``before`` (the earlier price if it rose), ``next`` and ``ended``.

## subscription_review

```python
subscription_review(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

What you pay regularly, what became dearer, and what you said you don't use.

Say, for example: "review my subscriptions".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, a subscription you do or don't use.

**Returns**

- `tuple[str, dict]`: The list.

**Raises**

- `ValueError`: When there is none.

## dashboard

```python
dashboard(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

Income, spending, budgets, bills, debts and wealth in one answer.

Say, for example: "show my money dashboard".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The overview.

**Raises**

- `ValueError`: When nothing is known yet.
