# scripts/hestia_mcp.py

[Source](../../../scripts/hestia_mcp.py) · [Index](../README.md)

Connects AI apps on this computer to Hestia. The app starts this small program itself and talks to it; the program passes every message on
to Hestia, who must be running. It needs nothing but Python.

    python scripts/hestia_mcp.py --setup claude           the Claude desktop app
    python scripts/hestia_mcp.py --setup claude-code      Claude Code
    python scripts/hestia_mcp.py --setup cursor           Cursor
    python scripts/hestia_mcp.py --setup other            shows the settings for any other app
    python scripts/hestia_mcp.py --apps                   which apps are connected
    python scripts/hestia_mcp.py --remove claude          shut one out
    python scripts/hestia_mcp.py --test                   try the connection

## address

```python
address() -> str
```

Where Hestia listens.

**Returns**

- `str`: The address, from ``HESTIA_MCP_URL`` or the config.

## ask

```python
ask(msg: dict, url: str, key: str, timeout: float=60.0) -> Optional[dict]
```

Pass a message on to Hestia.

**Arguments**

- `msg` (`dict`): The message.
- `url` (`str`): Her address.
- `key` (`str`): The app's key.
- `timeout` (`float`): Seconds. Defaults to ``60.0``.

**Returns**

- `Optional[dict]`: Her answer; None for a notification.

**Raises**

- `OSError`: When she can't be reached.

## alone

```python
alone(msg: dict, why: str) -> Optional[dict]
```

Answer without Hestia, so that the app stays connected until she runs.

**Arguments**

- `msg` (`dict`): The message.
- `why` (`str`): Why she doesn't answer.

**Returns**

- `Optional[dict]`: The answer; every tool says what to do.

## serve

```python
serve(lines: Any, out: Callable[[str], Any], url: str, key: str) -> None
```

Pass messages on until the app closes the connection.

**Arguments**

- `lines` (`Any`): What the app writes, one message a line.
- `out` (`Callable[[str], Any]`): Writes an answer.
- `url` (`str`): Hestia's address.
- `key` (`str`): The app's key.

## places

```python
places() -> dict[str, Path]
```

Where the apps keep their settings.

**Returns**

- `dict[str, Path]`: The app and its file.

## entry

```python
entry(key: str) -> dict
```

How an app starts this program.

**Arguments**

- `key` (`str`): The app's key.

**Returns**

- `dict`: ``command``, ``args`` and ``env``.

## put

```python
put(path: Path, key: str) -> None
```

Add Hestia to the settings of an app. Everything else in them stays, and the old file is kept beside it.

**Arguments**

- `path` (`Path`): The file.
- `key` (`str`): The app's key.

**Raises**

- `ValueError`: When the file isn't what it should be.

## setup

```python
setup(name: str) -> int
```

Connect an app.

**Arguments**

- `name` (`str`): ``claude``, ``claude-code``, ``cursor`` or a name of your own.

**Returns**

- `int`: 0 when it worked.

## test

```python
test() -> int
```

Try the whole way with a key that ends at once.

**Returns**

- `int`: 0 when it works.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line. Without arguments it serves the app that started it.

**Arguments**

- `argv` (`Optional[list[str]]`): The arguments. Optional.

**Returns**

- `int`: 0 when it worked.
