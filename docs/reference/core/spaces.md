# core/spaces.py

[Source](../../../core/spaces.py) · [Index](../README.md)

Programs of volunteers on Hugging Face ("Spaces") that make songs and clips on Hugging Face's graphics cards. Each one describes
what it takes, so its parts are filled in by name: a Space may gain a setting without breaking anything here.

## home

```python
home(space: str) -> str
```

The address of a Space.

**Arguments**

- `space` (`str`): Such as ``victor/ace-step-jam``.

**Returns**

- `str`: ``https://victor-ace-step-jam.hf.space``.

**Raises**

- `ValueError`: When it isn't the name of one.

## upload

```python
upload(space: str, path: Path) -> dict
```

Hand a file to a Space.

**Arguments**

- `space` (`str`): Its name.
- `path` (`Path`): The file.

**Returns**

- `dict`: How it is named in a request.

## _events

```python
_events(text: str) -> tuple[str, Any]
```

The last word of a Space's answer.

**Arguments**

- `text` (`str`): The stream: lines ``event:`` and ``data:``.

**Returns**

- `tuple[str, Any]`: ``complete`` or ``error``, and its data.

## call

```python
call(space: str, endpoint: str, *, timeout: float=600.0, **values: Any) -> list
```

Let a Space do something and wait for it.

**Arguments**

- `space` (`str`): Its name.
- `endpoint` (`str`): What it should do, such as ``generate``.
- `timeout` (`float`): Seconds. Defaults to ``600.0``.
- `**values` (`Any`): Its parts by name; the others keep the Space's own values, and names it doesn't know are left out.

**Returns**

- `list`: What it gives.

**Raises**

- `ValueError`: When it can't, with the reason.

## file_of

```python
file_of(space: str, value: Any) -> Optional[bytes]
```

The content of a file that a Space gives.

**Arguments**

- `space` (`str`): Its name.
- `value` (`Any`): Its answer: a file, or a picture or film that holds one.

**Returns**

- `Optional[bytes]`: The content, or None when there is no file.
