# scripts/build_nlu_examples.py

[Source](../../../scripts/build_nlu_examples.py) · [Index](../README.md)

Convert the legacy monolithic config/nlu_prompt.txt into data:

    config/nlu_examples.yaml   examples (utterance -> intent, entities) + per-section notes

Section = a "# ---- NAME ----" header; the "#" comment lines under it are the
disambiguation notes for that group. Re-runnable and idempotent.

## parse

```python
parse(text: str)
```

Read sections and examples from the prompt.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- The parsed value.

## main

```python
main() -> int
```

Turn the prompt's examples into a list that can be searched.

**Returns**

- `int`: The exit code: 0 when all went well.
