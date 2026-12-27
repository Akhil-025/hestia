# modules/hephaestus/mech/route.py

[Source](../../../../../modules/hephaestus/mech/route.py) · [Index](../../../README.md)

Deterministic routing for engineering requests, used by the NLU before any model call (and so with Ollama down).
Conservative by design: it only answers when the signal is unmistakable - a CAD/G-code/solver-log file, a structure
written as nodes and members, a unit conversion between engineering units, or a calculator keyword together with a
number carrying an engineering unit. Everything else returns None and goes through the normal NLU.

## classify

```python
classify(text: str) -> Optional[str]
```

Recognise an engineering request by its words, files and units.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[str]`: An engineering request by its words. None when there is nothing to give.
