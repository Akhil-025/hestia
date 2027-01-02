# modules/pluto/fund_statement.py

[Source](../../../../modules/pluto/fund_statement.py) · [Index](../../README.md)

Mutual funds from the statement that CAMS and KFintech send (the consolidated account statement, a PDF with a password). The file is read on
this computer. Only the funds, their units and what they cost are kept: no name, PAN, folio number, address or phone number.

## Fund

```python
class Fund
```

One fund on a statement.

## holdings

```python
holdings(statement: Any) -> tuple[list[Fund], list[str]]
```

The funds on a parsed statement, the same fund in several folios counted once.

**Arguments**

- `statement` (`Any`): What ``casparser.read_cas_pdf`` returns.

**Returns**

- `tuple[list[Fund], list[str]]`: The funds that still have units, the largest first, and what to look at yourself.

## label

```python
label(f: Fund) -> str
```

The name under which a fund is kept; the number lets Pluto ask for its value without guessing.

**Arguments**

- `f` (`Fund`): The fund.

**Returns**

- `str`: Such as "Parag Parikh Flexi Cap Fund - Direct Growth (122639)".

## code_of

```python
code_of(name: str) -> Optional[str]
```

The number in such a name.

**Arguments**

- `name` (`str`): The name of an investment.

**Returns**

- `Optional[str]`: Six digits, or None.

## changes

```python
changes(db: Any, funds: list[Fund]) -> dict[str, list]
```

What a statement would change in Pluto.

**Arguments**

- `db` (`Any`): Pluto's database.
- `funds` (`list[Fund]`): From ``holdings``.

**Returns**

- `dict[str, list]`: ``new`` and ``changed`` and ``same`` funds, and ``gone``: funds from an earlier statement that this one doesn't have.

## save

```python
save(db: Any, funds: list[Fund]) -> int
```

Put the funds of a statement into Pluto; those that it already knows are replaced, all or nothing.

**Arguments**

- `db` (`Any`): Pluto's database.
- `funds` (`list[Fund]`): The new and changed ones.

**Returns**

- `int`: How many were written.

## latest_value

```python
latest_value(name: str) -> Optional[float]
```

The last published value of one unit of a fund.

**Arguments**

- `name` (`str`): Its name, best with its number at the end.

**Returns**

- `Optional[float]`: Rupees, or None when no fund fits.

**Raises**

- `ValueError`: When the service can't be reached.
