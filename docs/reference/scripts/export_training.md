# scripts/export_training.py

[Source](../../../scripts/export_training.py) · [Index](../README.md)

Turns your own use of Hestia into a data set for adapting a language model (LoRA fine-tuning, with a tool such as Unsloth or
Axolotl). Only the data is made here; training needs a graphics card with 8 GB or more and happens outside Hestia.

    python scripts/export_training.py understanding.jsonl                sentence to intent, from the examples and your corrections
    python scripts/export_training.py answers.jsonl --answers            your questions and the answers you didn't complain about

Names, numbers, addresses and anything about health or money are replaced or left out. Look through the file before you use
it anywhere else; this can't recognise everything.

## understanding

```python
understanding() -> list[dict]
```

Sentence to intent, from the examples that ship with Hestia.

**Returns**

- `list[dict]`: Chats of one question and one answer.

## answers

```python
answers(db: Path, names: list[str]) -> list[dict]
```

Your questions with the answers that nothing suggests were wrong.

**Arguments**

- `db` (`Path`): Mnemosyne's database.
- `names` (`list[str]`): Names to replace.

**Returns**

- `list[dict]`: Chats of one question and one answer.

## main

```python
main(argv: 'list[str] | None'=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
