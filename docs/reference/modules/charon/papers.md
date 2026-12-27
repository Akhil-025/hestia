# modules/charon/papers.py

[Source](../../../../modules/charon/papers.py) · [Index](../../README.md)

Passports, visas and other papers; what a trip costs and who owes whom; loyalty points and preferences; and figures
about past trips.

## _whose

```python
_whose(owner: str) -> str
```

The owner of a document as the start of a sentence.

**Arguments**

- `owner` (`str`): ``me`` or a name.

**Returns**

- `str`: Such as ``Your`` or ``Riya's``.

## Papers

```python
class Papers(Shared)
```

Documents, money, loyalty, preferences and statistics.

### Papers._passport

```python
_passport() -> str
```

The country of your passport.

**Returns**

- `str`: Its two-letter code.

### Papers._visa_line

```python
_visa_line(country: str) -> str
```

The visa rule for a country in one sentence.

**Arguments**

- `country` (`str`): The name of the country.

**Returns**

- `str`: The sentence, or empty when unknown.

### Papers._land

```python
_land(name: str) -> str
```

A country's name from words like "UK" or "tourist Schengen", without the internet.

**Arguments**

- `name` (`str`): The words.

**Returns**

- `str`: The name.

### Papers._do_visa

```python
_do_visa(req: Request) -> dict
```

Answer about visas and follow applications.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### Papers._visa_need

```python
_visa_need(a: dict) -> dict
```

Whether you need a visa.

**Arguments**

- `a` (`dict`): ``x`` for a country, or ``free`` for the list.

**Returns**

- `dict`: The rule and where it comes from.

### Papers._do_document

```python
_do_document(req: Request) -> dict
```

Keep travel papers and say what is missing.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### Papers._add_document

```python
_add_document(a: dict, who: str, kind: str) -> dict
```

Save a document, or add to one already saved.

**Arguments**

- `a` (`dict`): What was said.
- `who` (`str`): Its owner.
- `kind` (`str`): What it is.

**Returns**

- `dict`: The reply, with anything wrong for the next trip.

**Raises**

- `ValueError`: If a file you named isn't there.

### Papers._paper_problems

```python
_paper_problems(t: dict) -> list[str]
```

Papers that won't do for a trip.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `list[str]`: One warning per problem.

### Papers._checklist

```python
_checklist(t: dict) -> dict
```

What a trip still needs.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `dict`: The list.

### Papers._spent

```python
_spent(t: dict) -> tuple[dict[str, float], list[str]]
```

What a trip cost so far, bookings included, in your own currency.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `tuple[dict[str, float], list[str]]`: Category -> amount, and currencies without a rate.

### Papers._do_trip_money

```python
_do_trip_money(req: Request) -> dict
```

Set, estimate, record, show or split a trip's money.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

**Raises**

- `ValueError`: If there is no usable amount.

### Papers._spend

```python
_spend(t: dict, a: dict) -> dict
```

Record an expense on a trip, and in Pluto when you paid.

**Arguments**

- `t` (`dict`): The trip.
- `a` (`dict`): What was said.

**Returns**

- `dict`: The reply.

**Raises**

- `ValueError`: If there is no amount.

### Papers._settle

```python
_settle(t: dict) -> dict
```

Work out who owes whom, with few payments.

**Arguments**

- `t` (`dict`): The trip.

**Returns**

- `dict`: The payments.

### Papers._estimate

```python
_estimate(a: dict) -> dict
```

What a trip may cost before anything is booked.

**Arguments**

- `a` (`dict`): ``x`` for a place and ``days``, or ``trip``.

**Returns**

- `dict`: The estimate and what it assumes.

### Papers._account

```python
_account(name: str) -> dict
```

The loyalty account some words mean.

**Arguments**

- `name` (`str`): The words.

**Returns**

- `dict`: The loyalty account some words mean.

**Raises**

- `ValueError`: If there is none, or it isn't clear which.

### Papers._do_loyalty

```python
_do_loyalty(req: Request) -> dict
```

Keep loyalty accounts, points and benefits.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

**Raises**

- `ValueError`: If there aren't enough points, or a benefit isn't known.

### Papers._redeem

```python
_redeem(rows: list[dict]) -> list[str]
```

Where points could be used.

**Arguments**

- `rows` (`list[dict]`): The accounts.

**Returns**

- `list[str]`: The ideas.

### Papers._do_travel_prefs

```python
_do_travel_prefs(req: Request) -> dict
```

Keep how you like to travel.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### Papers._do_travel_stats

```python
_do_travel_stats(req: Request) -> dict
```

Figures about all your trips.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The figures.
