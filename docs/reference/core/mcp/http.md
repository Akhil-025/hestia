# core/mcp/http.py

[Source](../../../../core/mcp/http.py) · [Index](../../README.md)

The address ``/mcp`` of the web page's server, where apps on this computer reach Hestia. Each message is one request with one answer.

## register

```python
register(ui: Any) -> None
```

Add the address.

**Arguments**

- `ui` (`Any`): The web UI.
