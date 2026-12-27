# modules/pluto/__init__.py

[Source](../../../../modules/pluto/__init__.py) · [Index](../../README.md)

Pluto, who looks after your money. The parts that other files need are named here.

## __getattr__

```python
__getattr__(name)
```

LangGraphOrchestrator pulls in langgraph; load it only when asked for.

**Arguments**

- `name`: Name to use.

**Returns**

- The wanted class.

**Raises**

- `AttributeError`: For any other name.
