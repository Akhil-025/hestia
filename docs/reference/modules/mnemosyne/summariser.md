# modules/mnemosyne/summariser.py

[Source](../../../../modules/mnemosyne/summariser.py) · [Index](../../README.md)

Sum up older conversations, so that memory stays small but nothing important is lost.

## Summariser

```python
class Summariser
```

Sums up older conversations, so that memory stays small.

### Summariser.__init__

```python
__init__(engine, hestia_llm)
```

Initialise the ``Summariser``.

**Arguments**

- `engine`: The engine under test or in use.
- `hestia_llm`: Hestia's language model.

### Summariser.should_summarise

```python
should_summarise() -> bool
```

Whether there is enough new talk to sum up.

**Returns**

- `bool`: True if there is enough new talk to sum up, otherwise False.

### Summariser.run

```python
run() -> bool
```

Sum up the talk that nobody has summed up yet.

**Returns**

- `bool`: True for yes, False for no.
