# scripts/build_module_guide.py

[Source](../../../scripts/build_module_guide.py) · [Index](../README.md)

Write ``god_function.md``, the guide to what each module does, from the code.

    python scripts/build_module_guide.py           # rewrite the guide
    python scripts/build_module_guide.py --check   # exit 1 if it is out of date

Everything in it comes from files that are already kept right: the intents and
their owners from ``modules/hecate/intent_registry.py``, each module's purpose,
limits, queries and events from its ``manifest.yaml``, and one example phrase
per intent from ``config/nlu_examples*.yaml`` (or its first alias). Run it after adding an intent.

## render

```python
render() -> str
```

The guide's text.

**Returns**

- `str`: Markdown.

## main

```python
main(argv: Optional[Sequence[str]]=None) -> int
```

Write the guide, or check it.

**Arguments**

- `argv` (`Optional[Sequence[str]]`): Command-line arguments. Optional.

**Returns**

- `int`: 0, or 1 when ``--check`` finds it out of date.
