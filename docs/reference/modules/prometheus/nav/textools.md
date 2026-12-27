# modules/prometheus/nav/textools.py

[Source](../../../../../modules/prometheus/nav/textools.py) · [Index](../../../README.md)

Comet's "inline assistant", for any text: what you selected in the browser, what you copied, or text in the request.
Summarise, explain, define, translate, rephrase/fix/shorten/formalise, draft a reply, extract to-dos, and fact-check
(through the answer engine). Clipboard reading is optional (pyperclip or tkinter).

## detect_op

```python
detect_op(text: str) -> str
```

Recognise what should be done with a text: translate, explain, shorten.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: What should be done with a text.

## clipboard

```python
clipboard() -> Optional[str]
```

Read what you copied.

**Returns**

- `Optional[str]`: What you copied. None if ``Exception`` is caught.

## inline_text

```python
inline_text(request: str) -> Optional[str]
```

Text given in the request itself: quoted, or after a colon.

**Arguments**

- `request` (`str`): The incoming request.

**Returns**

- `Optional[str]`: Text given in the request itself: quoted, or after a colon. None when there
  is nothing to give.

## prompt_for

```python
prompt_for(op: str, text: str, request: str) -> str
```

Write the instruction for the language model.

**Arguments**

- `op` (`str`): What to do with the text.
- `text` (`str`): The text to work on.
- `request` (`str`): The incoming request.

**Returns**

- `str`: The instruction for the language model.
