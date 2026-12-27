# modules/pluto/api_skills.py

[Source](../../../../modules/pluto/api_skills.py) · [Index](../../README.md)

Money questions that public figures answer: fund values, gold, crypto, companies, bank branches, market prices of crops and the
economy of a country. Only the name of the thing is sent, never what you own.

## _rupees

```python
_rupees(x: float, places: int=0) -> str
```

An amount in rupees, grouped the Indian way.

**Arguments**

- `x` (`float`): The amount.
- `places` (`int`): Decimals. Defaults to ``0``.

**Returns**

- `str`: Such as "₹1,23,456".

## pick_fund

```python
pick_fund(rows: list[dict], want: str) -> Optional[dict]
```

The scheme you most likely mean: the direct growth plan, unless you say otherwise.

**Arguments**

- `rows` (`list[dict]`): ``schemeCode`` and ``schemeName``.
- `want` (`str`): What you said.

**Returns**

- `Optional[dict]`: The scheme.

## fund_nav

```python
fund_nav(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

Today's value of a mutual fund and what it returned over 1, 3 and 5 years.

Say, for example: "nav of parag parikh flexi cap".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` is the fund.

**Returns**

- `tuple[str, dict]`: Today's value of a mutual fund and what it returned over 1, 3 and 5 years.

**Raises**

- `ValueError`: When there is no such fund.

## gold

```python
gold(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

The world price of gold or silver in rupees, and what a jeweller adds.

Say, for example: "gold price today".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``m`` is the metal.

**Returns**

- `tuple[str, dict]`: The price.

**Raises**

- `ValueError`: When the exchange rate is missing.

## crypto

```python
crypto(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

The price of a coin in rupees and how it moved.

Say, for example: "price of bitcoin".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` is the coin.

**Returns**

- `tuple[str, dict]`: The price.

**Raises**

- `ValueError`: When no coin is named.

## company

```python
company(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

A listed company: what it does, its size and price, what analysts say, and its latest news.

Say, for example: "tell me about the company Apple".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` is the company.

**Returns**

- `tuple[str, dict]`: The profile.

**Raises**

- `ValueError`: When no company is named or none is known.

## bank_branch

```python
bank_branch(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

The branch behind an IFSC code, to check it before you send money.

Say, for example: "which branch is SBIN0000300".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``i`` is the code.

**Returns**

- `tuple[str, dict]`: The branch behind an IFSC code, to check it before you send money.

**Raises**

- `ValueError`: When the code is wrong.

## country_code

```python
country_code(name: str) -> str
```

The two letters of a country.

**Arguments**

- `name` (`str`): Its name.

**Returns**

- `str`: Such as IN.

**Raises**

- `ValueError`: When there is no such country.

## country_figures

```python
country_figures(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

A figure of a country over the last years, from the World Bank.

Say, for example: "inflation in India".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is the figure, ``c`` the country.

**Returns**

- `tuple[str, dict]`: The figure.

**Raises**

- `ValueError`: When there is none.

## mandi

```python
mandi(pluto: Any, text: str, m: dict) -> tuple[str, dict]
```

What vegetables, fruit and grain cost in wholesale markets today.

Say, for example: "mandi price of tomato in Maharashtra".

**Arguments**

- `pluto` (`Any`): Pluto, whose settings and web access are used.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` is the crop, ``s`` the state.

**Returns**

- `tuple[str, dict]`: Lowest, usual and highest price.

**Raises**

- `ValueError`: When there is no price.
