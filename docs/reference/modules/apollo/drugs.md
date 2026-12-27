# modules/apollo/drugs.py

[Source](../../../../modules/apollo/drugs.py) · [Index](../../README.md)

What Hestia knows about medicines: Indian brand names, which substances belong together, and the combinations that hurt people
most often. It is short on purpose. That something isn't in it never means that it is safe.

The combinations are those that national formularies (BNF, NFI) and labels mark as serious, in plain words.

## clean

```python
clean(name: str) -> str
```

A medicine's name without strength and form.

**Arguments**

- `name` (`str`): Such as "Tab. Dolo-650 mg".

**Returns**

- `str`: "dolo 650".

## inside

```python
inside(name: str) -> tuple[str, ...]
```

What a medicine is made of.

**Arguments**

- `name` (`str`): A brand or a substance.

**Returns**

- `tuple[str, ...]`: Its substances; empty when it isn't known.

## _is

```python
_is(substance: str, what: str) -> bool
```

Whether a substance is of a kind, or the one named.

**Arguments**

- `substance` (`str`): The name of the medicine.
- `what` (`str`): A kind or a substance.

**Returns**

- `bool`: True if so.

## between

```python
between(a: Iterable[str], b: Iterable[str]) -> list[dict]
```

Known trouble between two medicines.

**Arguments**

- `a` (`Iterable[str]`): Substances of the first.
- `b` (`Iterable[str]`): Substances of the second.

**Returns**

- `list[dict]`: ``level``, ``why`` and the two substances, the worst first.

## with_illness

```python
with_illness(a: Iterable[str], ills: Iterable[str]) -> list[dict]
```

Known trouble between a medicine and what is in the medical file.

**Arguments**

- `a` (`Iterable[str]`): Its substances.
- `ills` (`Iterable[str]`): Conditions.

**Returns**

- `list[dict]`: ``level``, ``why``, ``a`` and ``ill``.

## allergic

```python
allergic(a: Iterable[str], allergies: Iterable[str]) -> Optional[str]
```

The allergy a medicine would set off.

**Arguments**

- `a` (`Iterable[str]`): Its substances.
- `allergies` (`Iterable[str]`): From the medical file.

**Returns**

- `Optional[str]`: The entry, or None.
