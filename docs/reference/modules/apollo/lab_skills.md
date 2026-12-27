# modules/apollo/lab_skills.py

[Source](../../../../modules/apollo/lab_skills.py) · [Index](../../README.md)

Laboratory reports: read from a PDF or a photo, explained in plain words, and turned into the figures doctors calculate from
them (kidney filtration, insulin resistance, liver score, heart and diabetes risk).

## latest

```python
latest() -> dict[str, dict]
```

The newest value of each known test in your file.

**Returns**

- `dict[str, dict]`: Key of ``labs.TESTS`` to the record, with ``same`` (the value in the unit of the table, or None).

## reading

```python
reading(t: labs.Test, r: dict, sex: str='m') -> tuple[int, str]
```

How a value lies.

**Arguments**

- `t` (`labs.Test`): The test.
- `r` (`dict`): ``value``, ``lo``, ``hi`` and ``same``.
- `sex` (`str`): ``m`` or ``f``. Defaults to ``'m'``.

**Returns**

- `tuple[int, str]`: -1 low, 0 within, 1 high; and words with the range used.

## lab_explain

```python
lab_explain(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What a laboratory value measures, where yours lies, and what high or low commonly points to.

Say, for example: "explain my lab results".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` one test and maybe ``v`` its value; every saved value without it.

**Returns**

- `tuple[str, dict]`: The explanation.

**Raises**

- `ValueError`: When nothing is saved.

## _text_of

```python
_text_of(path: Path) -> str
```

The text of a report.

**Arguments**

- `path` (`Path`): A PDF, text file or picture.

**Returns**

- `str`: The text of a report.

**Raises**

- `ValueError`: When none can be read.

## lab_import

```python
lab_import(ap: Any, text: str, m: dict) -> Any
```

Read the values of a laboratory report (PDF, photo or text) and keep them after you have checked them.

Say, for example: "read my lab report thyrocare.pdf".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the file; ``rows`` and ``sure`` after your yes.

**Returns**

- `Any`: The values with a question, then a confirmation.

**Raises**

- `ValueError`: When no value is found.

## risk_check

```python
risk_check(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Your risk of heart disease (Framingham) and diabetes (Indian score), kidney filtration, insulin resistance and liver score, from what is in your file.

Say, for example: "what is my diabetes risk".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``k``, one of them; all without it.

**Returns**

- `tuple[str, dict]`: The figures, and what is still missing.

## medical_calc

```python
medical_calc(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Single formulas: eGFR, LDL, due date, average sugar from HbA1c, sugar units.

Say, for example: "egfr for creatinine 1.2, 50 years, male".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): The figures.

**Returns**

- `tuple[str, dict]`: Single formulas: eGFR, LDL, due date, average sugar from HbA1c, sugar
  units.

**Raises**

- `ValueError`: When a figure can't be used.
