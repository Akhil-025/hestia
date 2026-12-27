# modules/athena/ocr_language.py

[Source](../../../../modules/athena/ocr_language.py) · [Index](../../README.md)

OCR language auto-detection.

OCR used to be hard-wired to ``-l eng``. Approach, in order:

1. Probe one sample page with every *installed* candidate language at once
   (Tesseract accepts ``eng+fra+deu``).
2. Detect the language of the probe text with ``langdetect``.
3. Choose the matching Tesseract pack only if it is installed, and keep
   English alongside it (scientific text mixes English terms in).

Every failure path ends at ``"eng"``, the old behaviour. Detection runs once
per document, not per page.

## installed_languages

```python
installed_languages() -> set[str]
```

Tesseract packs actually installed (``osd`` excluded). {"eng"} on any error.

**Returns**

- `set[str]`: Tesseract packs actually installed (``osd`` excluded). {"eng"} on any error.

## probe_language_string

```python
probe_language_string(installed: Iterable[str]) -> str
```

``eng+fra+deu``-style string for the probe pass; just ``eng`` if nothing else is installed.

**Arguments**

- `installed` (`Iterable[str]`): The languages that can be read.

**Returns**

- `str`: The text.

## detect_language

```python
detect_language(text: str) -> Optional[str]
```

ISO 639-1 code of *text*, or None when it can't be told (too short, no langdetect).

**Arguments**

- `text` (`str`): The text.

**Returns**

- `Optional[str]`: ISO 639-1 code of *text*, or None when it can't be told (too short, no
  langdetect).

## choose_ocr_language

```python
choose_ocr_language(detected_iso: Optional[str], installed: Iterable[str]) -> str
```

Tesseract ``-l`` value for a detected language; ``eng`` if unknown or pack missing.

**Arguments**

- `detected_iso` (`Optional[str]`): The language that was found, as two letters.
- `installed` (`Iterable[str]`): The languages that can be read.

**Returns**

- `str`: Tesseract ``-l`` value for a detected language; ``eng`` if unknown or pack missing.

## auto_ocr_language

```python
auto_ocr_language(probe_ocr, sample_image, installed: Optional[Iterable[str]]=None) -> str
```

Full pipeline for one document. *probe_ocr(image, lang)* runs OCR and
returns text (injected so this is testable without Tesseract). Never raises.

**Arguments**

- `probe_ocr`: Reads the test page.
- `sample_image`: The page to try out.
- `installed` (`Optional[Iterable[str]]`): The languages that can be read. Optional.

**Returns**

- `str`: Full pipeline for one document.
