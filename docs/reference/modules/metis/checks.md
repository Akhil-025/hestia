# modules/metis/checks.py

[Source](../../../../modules/metis/checks.py) · [Index](../../README.md)

Metis' deterministic checks: technical and academic writing (units, acronyms, figure/table/equation and citation
references, numbers, style), British/American spelling, and word-level diffs of an edit. No language model: the same
text always gives the same report, and the automatic fixes only touch what a rule is sure about.

## Issue

```python
class Issue
```

Issue record.

## _line_of

```python
_line_of(text: str, pos: int) -> int
```

The line number of a position.

**Arguments**

- `text` (`str`): The text to work on.
- `pos` (`int`): The place in the text.

**Returns**

- `int`: The line number of a position.

## _excerpt

```python
_excerpt(text: str, a: int, b: int, pad: int=25) -> str
```

A short piece around a finding.

**Arguments**

- `text` (`str`): The text to work on.
- `a` (`int`): Where the part begins.
- `b` (`int`): Where the part ends.
- `pad` (`int`): How many characters to show around it. Defaults to ``25``.

**Returns**

- `str`: A short piece around a finding.

## fix_units

```python
fix_units(text: str) -> tuple[str, int]
```

Number+unit spacing ('5kN' -> '5 kN', except %, °, ′) and wrong-case symbols ('10 Mpa' -> '10 MPa').

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, int]`: In this order: ``out`` and ``n``.

## unit_issues

```python
unit_issues(text: str) -> list[Issue]
```

Find missing spaces and wrong symbols in units, and figures with too many digits.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## acronym_issues

```python
acronym_issues(text: str) -> list[Issue]
```

Find acronyms that aren't explained, or explained and never used.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## _lines

```python
_lines(text: str)
```

Go through a text line by line with the position of each.

**Arguments**

- `text` (`str`): The text to work on.

**Yields**

- Each item in turn.

## _kind

```python
_kind(word: str) -> str
```

Name what a reference points to: figure, table or equation.

**Arguments**

- `word` (`str`): The word to work on.

**Returns**

- `str`: What a reference points to.

## reference_issues

```python
reference_issues(text: str) -> list[Issue]
```

Find figures and tables that are never mentioned, and mentions of ones that don't exist.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## _expand

```python
_expand(spec: str) -> list[int]
```

Write out ``3-5, 8`` as single numbers.

**Arguments**

- `spec` (`str`): What the part should look like.

**Returns**

- `list[int]`: The entries, each a ``int``.

## citation_issues

```python
citation_issues(text: str) -> list[Issue]
```

Find citations without an entry, and entries that are never cited.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## split_sentences

```python
split_sentences(text: str) -> list[tuple[int, str]]
```

Split a text into sentences with their positions.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[tuple[int, str]]`: The parts.

## style_issues

```python
style_issues(text: str, formal: bool=True) -> list[Issue]
```

Find long sentences, doubled words and too casual wording.

**Arguments**

- `text` (`str`): The text to work on.
- `formal` (`bool`): Whether to also mark short forms such as "don't". Defaults to ``True``.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## _pairs

```python
_pairs() -> dict[str, str]
```

Build the list of British and American spellings with their endings.

**Returns**

- `dict[str, str]`: The list of British and American spellings with their endings.

## _match_case

```python
_match_case(src: str, word: str) -> str
```

Give a word the capitals of another.

**Arguments**

- `src` (`str`): Source path or text.
- `word` (`str`): The word to work on.

**Returns**

- `str`: A word the capitals of another.

## convert_spelling

```python
convert_spelling(text: str, to: str='uk') -> tuple[str, list[tuple[str, str]]]
```

Change British spelling to American or the other way round.

**Arguments**

- `text` (`str`): The text to work on.
- `to` (`str`): The kind of English, ``british`` or ``american``. Defaults to ``'uk'``.

**Returns**

- `tuple[str, list[tuple[str, str]]]`: In this order: ``out`` and ``changes``.

## spelling_mix

```python
spelling_mix(text: str) -> dict
```

How many British and American spellings the text uses (words that differ only by variety).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict`: A dictionary with ``uk``, ``us``, ``uk_n`` and ``us_n``.

## spelling_issues

```python
spelling_issues(text: str) -> list[Issue]
```

Say which spelling is in the minority when both are mixed.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## technical_check

```python
technical_check(text: str, formal: bool=True) -> list[Issue]
```

Run all checks for technical writing.

**Arguments**

- `text` (`str`): The text to work on.
- `formal` (`bool`): Whether to also mark short forms such as "don't". Defaults to ``True``.

**Returns**

- `list[Issue]`: The entries, each a ``Issue``.

## format_report

```python
format_report(issues: list[Issue], limit_per_kind: int=8) -> str
```

Write what is wrong with a technical text.

**Arguments**

- `issues` (`list[Issue]`): What was found.
- `limit_per_kind` (`int`): How many of each kind to show. Defaults to ``8``.

**Returns**

- `str`: The formatted report.

## word_diff

```python
word_diff(before: str, after: str, limit: int=40) -> list[dict]
```

The real word-level changes from *before* to *after* (not the model's description of them).

**Arguments**

- `before` (`str`): The text before the correction.
- `after` (`str`): The corrected text.
- `limit` (`int`): Maximum number of items to return. Defaults to ``40``.

**Returns**

- `list[dict]`: The real word-level changes from *before* to *after* (not the model's
  description of them).

## format_diff

```python
format_diff(changes: list[dict], limit: int=12) -> str
```

Write which words were changed.

**Arguments**

- `changes` (`list[dict]`): The changes that were made.
- `limit` (`int`): Maximum number of items to return. Defaults to ``12``.

**Returns**

- `str`: The formatted diff.
