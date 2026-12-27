# modules/iris/ocr.py

[Source](../../../../modules/iris/ocr.py) · [Index](../../README.md)

Text in photos: screenshots, documents, whiteboards, signs, receipts, slides, labels.

Tesseract (via pytesseract, if both are installed) reads the text locally and fast; otherwise the vision model is asked
to transcribe it. The text is stored with the photo, so "the photo of the whiteboard that says deadline" or "the
screenshot with the error message" is found by search.

## tesseract_available

```python
tesseract_available() -> bool
```

Whether Tesseract is installed.

**Returns**

- `bool`: True if Tesseract is installed, otherwise False.

## looks_textual

```python
looks_textual(caption: str='', tags: str='', path: str='') -> bool
```

Whether a picture shows mainly text, such as a bill or a screen.

**Arguments**

- `caption` (`str`): What the picture shows. Defaults to ``''``.
- `tags` (`str`): Tags to attach. Defaults to ``''``.
- `path` (`str`): Filesystem path to work on. Defaults to ``''``.

**Returns**

- `bool`: True if a picture shows mainly text, such as a bill or a screen, otherwise False.

## clean

```python
clean(text: str) -> str
```

Tidy text that was read in a picture.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## tesseract_text

```python
tesseract_text(path: str, lang: str='eng') -> str
```

Read the text of a picture with Tesseract.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `lang` (`str`): Language code. Defaults to ``'eng'``.

**Returns**

- `str`: The text of a picture with Tesseract.

## read_text

```python
read_text(path: str, vision: Optional[Callable[[str, str], str]]=None, lang: str='eng') -> tuple[str, str]
```

(text, engine) where engine is 'tesseract', 'vision' or ''.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `vision` (`Optional[Callable[[str, str], str]]`): Asks a model that can see. Optional.
- `lang` (`str`): Language code. Defaults to ``'eng'``.

**Returns**

- `tuple[str, str]`: (text, engine) where engine is 'tesseract', 'vision' or ''.

## looks_like_receipt

```python
looks_like_receipt(text: str) -> bool
```

Return whether OCR text reads like a receipt or bill (a "Total" line with an amount).

**Arguments**

- `text` (`str`): Text read from an image.

**Returns**

- `bool`: True if OCR text reads like a receipt or bill (a "Total" line with an amount),
  otherwise False.
