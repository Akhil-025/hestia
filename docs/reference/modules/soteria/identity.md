# modules/soteria/identity.py

[Source](../../../../modules/soteria/identity.py) · [Index](../../README.md)

You, as the target: leaked accounts, weak passwords, and messages that want to trick you. A password never leaves this computer.
Of its fingerprint only the first five characters go out; thousands of passwords share them.

## leaks

```python
leaks(mail: str) -> list[dict]
```

The leaks in which an e-mail address was found, from XposedOrNot. The address goes to that service.

**Arguments**

- `mail` (`str`): The address.

**Returns**

- `list[dict]`: ``name``, ``year``, ``what`` was lost and ``sites``, the newest first; empty when there is none.

**Raises**

- `ValueError`: When it isn't an address or the service doesn't answer.

## pwned

```python
pwned(password: str) -> int
```

How often a password stands in leaked lists.

**Arguments**

- `password` (`str`): It.

**Returns**

- `int`: How often; 0 when never.

**Raises**

- `ValueError`: When the service doesn't answer.

## strength

```python
strength(password: str) -> tuple[float, str]
```

How many guesses a password stands, and what is wrong with it.

**Arguments**

- `password` (`str`): It.

**Returns**

- `tuple[float, str]`: The strength in bits (60 is good) and a remark; "" when there is none.

## invent

```python
invent(words: bool=False, length: int=20) -> str
```

A new password from real chance.

**Arguments**

- `words` (`bool`): Six words that you can remember, instead of signs. Defaults to ``False``.
- `length` (`int`): How many signs. Defaults to ``20``.

**Returns**

- `str`: It.

## read_export

```python
read_export(path: Path) -> list[dict]
```

The logins in a file that a browser or password manager exported.

**Arguments**

- `path` (`Path`): A CSV file.

**Returns**

- `list[dict]`: ``site``, ``user`` and ``password``.

**Raises**

- `ValueError`: When it isn't such a file.

## judge_export

```python
judge_export(rows: list[dict]) -> dict
```

Which logins need a new password. No password is in the answer.

**Arguments**

- `rows` (`list[dict]`): From ``read_export``.

**Returns**

- `dict`: ``count``, ``leaked`` (site and how often), ``same`` (groups of sites that share one), ``weak`` (site and why), and ``unasked`` (how many couldn't be compared with the leaked lists).

## scam

```python
scam(text: str, tricks: Optional[Any]=None) -> dict
```

What speaks for a trick in a message. Everything happens here; nothing is sent.

**Arguments**

- `text` (`str`): The message.
- `tricks` (`Optional[Any]`): Judges a link: address to a list of reasons. Optional.

**Returns**

- `dict`: ``points``, ``level`` ("scam", "careful" or "none"), ``why`` and ``links``.
