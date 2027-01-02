# core/start_menu.py

[Source](../../../core/start_menu.py) · [Index](../README.md)

The programs in the Windows Start menu, also those from the Store such as WhatsApp, which have no file that could be started by name. Read
once and kept, since asking Windows takes a few seconds. The screen tools have their own copy of this: they also run on computers without Hestia.

## entries

```python
entries() -> list[tuple[str, str]]
```

Every entry of the Start menu.

**Returns**

- `list[tuple[str, str]]`: Name and id; empty on other systems or when Windows doesn't answer.

## known

```python
known(name: str) -> bool
```

Whether a program of exactly this name is installed, from what was read already; it never waits for Windows.

**Arguments**

- `name` (`str`): The name.

**Returns**

- `bool`: True if so.

## best_app

```python
best_app(name: str, apps: list[tuple[str, str]]) -> Optional[tuple[str, str]]
```

The Start menu entry a name means.

**Arguments**

- `name` (`str`): Such as "vs code".
- `apps` (`list[tuple[str, str]]`): Name and id of each entry.

**Returns**

- `Optional[tuple[str, str]]`: The entry.

## start

```python
start(name: str) -> str
```

Start a program.

**Arguments**

- `name` (`str`): As people call it.

**Returns**

- `str`: Its name in the Start menu; "" when there is none like that.
