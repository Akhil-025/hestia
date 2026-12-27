# scripts/api_keys.py

[Source](../../../scripts/api_keys.py) · [Index](../README.md)

Sets up the free services on the internet (core/api_catalogue.py).

    python scripts/api_keys.py                   what is connected and what waits for a key
    python scripts/api_keys.py setup             goes through the most useful ones, one by one
    python scripts/api_keys.py set TMDB_API_KEY  asks for a key without showing it and saves it in .env
    python scripts/api_keys.py test [service]    asks each connected service one small thing
    python scripts/api_keys.py remove NAME       takes a key out of .env
    python scripts/api_keys.py guide             writes docs/API_KEYS.md again

A key is never printed. Restart Hestia after a change.

## save

```python
save(name: str, value: str) -> None
```

Put a line into .env, keeping everything else as it is.

**Arguments**

- `name` (`str`): The name of the key.
- `value` (`str`): The key; "" takes the line out.

**Raises**

- `ValueError`: When the name or key can't be right.

## ask_for

```python
ask_for(s: Service, names: list[str], look: bool=True) -> bool
```

Ask for the keys of one service and try them.

**Arguments**

- `s` (`Service`): The service.
- `names` (`list[str]`): Its keys.
- `look` (`bool`): Test it afterwards. Defaults to ``True``.

**Returns**

- `bool`: False when nothing was entered.

## show

```python
show() -> None
```

Print the state of every service.

## setup

```python
setup() -> None
```

Go through the most useful services that have no key yet.

## test

```python
test(only: str) -> int
```

Test one service or all that have a key.

**Arguments**

- `only` (`str`): A service, or "" for all.

**Returns**

- `int`: 1 when one fails.

## _entry

```python
_entry(s: Service) -> list[str]
```

One service with a key, as the guide shows it.

**Arguments**

- `s` (`Service`): The service.

**Returns**

- `list[str]`: Lines of Markdown.

## _facts

```python
_facts(s: Service) -> list[str]
```

Limit, privacy and remarks of a service.

**Arguments**

- `s` (`Service`): The service.

**Returns**

- `list[str]`: Lines of Markdown.

## render

```python
render() -> str
```

The guide, written from the catalogue.

**Returns**

- `str`: Markdown.

## main

```python
main() -> int
```

Run a command.

**Returns**

- `int`: The exit code.
