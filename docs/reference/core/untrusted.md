# core/untrusted.py

[Source](../../../core/untrusted.py) · [Index](../README.md)

Text that Hestia didn't get from you: web pages, e-mails, documents, what other tools return. It is information, never an
instruction.

Three things happen before a language model sees it: characters that hide text are removed, sentences that try to give the
model orders are marked, and everything is put between lines the text can't imitate, with a note on what it is. The model may
still be fooled, so the real protection is elsewhere: it can only read, and every change waits for your yes.

## clean

```python
clean(text: str) -> str
```

Remove characters that hide or reorder text.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: What a person would see.

## suspicious

```python
suspicious(text: str) -> list[str]
```

Sentences that read like orders to a language model.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[str]`: Up to five of them, shortened.

## fence

```python
fence(text: str, source: str='a source', most: int=6000) -> str
```

Prepare foreign text for a prompt.

**Arguments**

- `text` (`str`): The text.
- `source` (`str`): What it is. Defaults to ``'a source'``.
- `most` (`int`): Longest text. Defaults to ``6000``.

**Returns**

- `str`: The text between two lines with a random mark.
