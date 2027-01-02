# core/mcp/protocol.py

[Source](../../../../core/mcp/protocol.py) · [Index](../../README.md)

The Model Context Protocol itself: messages in, messages out. It keeps no state between messages, so it serves the present revision
(2026-07-28, where each request stands alone) and the earlier ones (2024-11-05 to 2025-11-25, which begin with ``initialize``) alike.

## _schema

```python
_schema(props: dict, need: Optional[list]=None) -> dict
```

The form of some arguments or results.

**Arguments**

- `props` (`dict`): The fields.
- `need` (`Optional[list]`): Those that must be there. Optional.

**Returns**

- `dict`: A JSON schema.

## Fault

```python
class Fault(Exception)
```

An error of the protocol.

### Fault.__init__

```python
__init__(code: int, text: str, data: Any=None) -> None
```

Keep the details.

**Arguments**

- `code` (`int`): The JSON-RPC code.
- `text` (`str`): What is wrong.
- `data` (`Any`): More about it. Optional.

## modern

```python
modern(msg: dict) -> bool
```

Whether a message follows the present revision, where each request says its version.

**Arguments**

- `msg` (`dict`): The message.

**Returns**

- `bool`: True if so.

## answer

```python
answer(msg: Any, use: Callable[[str, dict], dict], access: Optional[Access]=None) -> Optional[dict]
```

Answer one message.

**Arguments**

- `msg` (`Any`): The message.
- `use` (`Callable[[str, dict], dict]`): Uses a tool: its name and arguments -> ``text``, ``data`` and ``error``.
- `access` (`Optional[Access]`): For the lists of open abilities. Optional.

**Returns**

- `Optional[dict]`: The answer; None for a notification.

## _method

```python
_method(name: str, params: dict, use: Callable[[str, dict], dict], access: Optional[Access], new: bool) -> dict
```

Carry out a method.

**Arguments**

- `name` (`str`): The method.
- `params` (`dict`): Its parameters.
- `use` (`Callable[[str, dict], dict]`): Uses a tool.
- `access` (`Optional[Access]`): For the lists of open abilities.
- `new` (`bool`): Whether it follows the present revision.

**Returns**

- `dict`: The result.

**Raises**

- `Fault`: When there is no such method, or a parameter is wrong.

## _misfit

```python
_misfit(schema: dict, args: dict) -> str
```

What is wrong with the arguments of a tool.

**Arguments**

- `schema` (`dict`): Their form.
- `args` (`dict`): The arguments.

**Returns**

- `str`: One sentence that helps the model to mend it, or "".

## _read

```python
_read(uri: str, access: Optional[Access]) -> Optional[str]
```

The text of a resource.

**Arguments**

- `uri` (`str`): Its address.
- `access` (`Optional[Access]`): What is open; only the calculators and public facts when omitted.

**Returns**

- `Optional[str]`: The text, or None when there is none.
