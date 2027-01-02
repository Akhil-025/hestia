# modules/pluto/statement_skills.py

[Source](../../../../modules/pluto/statement_skills.py) · [Index](../../README.md)

How to bring in the mutual fund statement. The file has a password, and a password never goes through the chat: a small script asks for it
in the terminal and forgets it.

## statement

```python
statement(pl: Any, text: str, m: dict) -> tuple[str, dict]
```

How to import the statement of your mutual funds without giving its password to the chat.

Say, for example: "import my mutual fund statement".

**Arguments**

- `pl` (`Any`): Pluto.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The steps, and how many funds are known already.
