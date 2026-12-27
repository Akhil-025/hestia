# core/mcp_client.py

[Source](../../../core/mcp_client.py) · [Index](../README.md)

Uses tools from other programs through the Model Context Protocol. You list the servers; Hestia starts or calls them, asks
what they can do, and uses a tool when you ask for it.

    mcp:
      servers:
        files: {command: [npx, -y, "@modelcontextprotocol/server-filesystem", "D:/Papers"], read_only: [read_file, list_directory]}
        remote: {url: "https://example.com/mcp", headers: {Authorization: "vault:remote-token"}, tools: [search]}

Only tools named under ``read_only`` run without your yes. ``tools`` limits which ones are seen at all. What a tool returns,
and how it describes itself, is treated as text from outside (``core/untrusted.py``).

## MCPError

```python
class MCPError(RuntimeError)
```

A server doesn't answer or refuses.

## _Program

```python
class _Program
```

A server that runs here and talks over its input and output.

### _Program.__init__

```python
__init__(command: list[str], env: Optional[dict]=None) -> None
```

Start it.

**Arguments**

- `command` (`list[str]`): The program and its arguments.
- `env` (`Optional[dict]`): Extra environment variables. Hestia's own secrets are not passed on. Optional.

### _Program._read

```python
_read() -> None
```

Collect what it prints.

### _Program.send

```python
send(msg: dict, timeout: float) -> Optional[dict]
```

Send a message and wait for its answer.

**Arguments**

- `msg` (`dict`): The message.
- `timeout` (`float`): Seconds.

**Returns**

- `Optional[dict]`: The answer; None for a message without a number.

**Raises**

- `MCPError`: When it is gone or too slow.

### _Program.close

```python
close() -> None
```

End the program.

## _Web

```python
class _Web
```

A server on the network.

### _Web.__init__

```python
__init__(url: str, headers: Optional[dict]=None, opener: Optional[Callable]=None) -> None
```

Remember where it is.

**Arguments**

- `url` (`str`): Its address.
- `headers` (`Optional[dict]`): Sent with every message. Optional.
- `opener` (`Optional[Callable]`): Sends a request. Optional.

### _Web.send

```python
send(msg: dict, timeout: float) -> Optional[dict]
```

Send a message and read the answer.

**Arguments**

- `msg` (`dict`): The message.
- `timeout` (`float`): Seconds.

**Returns**

- `Optional[dict]`: The answer.

**Raises**

- `MCPError`: When it can't be reached.

### _Web.close

```python
close() -> None
```

Nothing to end.

## MCP

```python
class MCP
```

Every server you set up.

### MCP.__init__

```python
__init__(servers: Optional[dict], timeout: float=60.0) -> None
```

Read the list; a server is started when it is first needed.

**Arguments**

- `servers` (`Optional[dict]`): Name to settings. Optional.
- `timeout` (`float`): Seconds for each answer. Defaults to ``60.0``.

### MCP._call

```python
_call(name: str, method: str, params: Optional[dict]=None) -> dict
```

Send a request to a server.

**Arguments**

- `name` (`str`): The server.
- `method` (`str`): What the other program should do.
- `params` (`Optional[dict]`): Its parameters. Optional.

**Returns**

- `dict`: A dictionary with the details.

**Raises**

- `MCPError`: When it fails.

### MCP._connect

```python
_connect(name: str) -> Any
```

Start or reach a server.

**Arguments**

- `name` (`str`): The server.

**Returns**

- `Any`: The connection.

**Raises**

- `MCPError`: When it can't be started.

### MCP.tools

```python
tools(name: str='') -> list[dict]
```

The tools you may use.

**Arguments**

- `name` (`str`): Only of this server. Defaults to all.

**Returns**

- `list[dict]`: ``server``, ``name``, ``about``, ``inputs`` and ``read_only``; a server that fails is left out.

### MCP.use

```python
use(server: str, tool: str, inputs: dict) -> str
```

Use a tool.

**Arguments**

- `server` (`str`): The name of the other program.
- `tool` (`str`): The name of the tool.
- `inputs` (`dict`): Its inputs.

**Returns**

- `str`: Its text.

**Raises**

- `MCPError`: When it isn't allowed, inputs are missing, or it fails.

### MCP.close

```python
close() -> None
```

End every connection.
