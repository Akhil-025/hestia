# core/ollama_manager.py

[Source](../../../core/ollama_manager.py) · [Index](../README.md)

Start Ollama when it isn't running yet.

## OllamaManager

```python
class OllamaManager
```

Ollama manager.

### OllamaManager.__init__

```python
__init__(host='127.0.0.1', port=11434)
```

Initialise the ``OllamaManager``.

**Arguments**

- `host` (`str`): Host name or address. Defaults to ``'127.0.0.1'``.
- `port` (`int`): TCP port. Defaults to ``11434``.

### OllamaManager.is_running

```python
is_running() -> bool
```

Return whether running.

**Returns**

- `bool`: True if running, otherwise False.

### OllamaManager.ensure_running

```python
ensure_running(retries=5, delay=2) -> bool
```

Step 1: Check if already running.

**Arguments**

- `retries` (`int`): How often to try. Defaults to ``5``.
- `delay` (`int`): How many seconds to wait between tries. Defaults to ``2``.

**Returns**

- `bool`: True for yes, False for no.
