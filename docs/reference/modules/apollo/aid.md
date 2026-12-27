# modules/apollo/aid.py

[Source](../../../../modules/apollo/aid.py) · [Index](../../README.md)

First aid and warning signs, as data. It needs no internet and no language model, because emergencies don't wait for either.

First aid follows the 2025 guidelines of the American Heart Association and the Red Cross; snake bites follow the Indian
national protocol. Numbers are Indian: 112 (all emergencies), 108 (ambulance), 1800 116 117 (poison centre, AIIMS), 14416
(Tele-MANAS, for the mind).

## topic

```python
topic(words: str) -> Optional[tuple]
```

The first-aid entry some words are about.

**Arguments**

- `words` (`str`): Such as "my dad has chest pain".

**Returns**

- `Optional[tuple]`: The row of ``AID``, or None.

## symptoms_in

```python
symptoms_in(words: str) -> list[tuple]
```

The symptoms some words name.

**Arguments**

- `words` (`str`): A sentence.

**Returns**

- `list[tuple]`: Rows of ``SYMPTOMS``.

## alarms

```python
alarms(words: str) -> list[str]
```

Reasons in a sentence to get help at once.

**Arguments**

- `words` (`str`): The sentence.

**Returns**

- `list[str]`: Such as "fever with a stiff neck can be meningitis".
