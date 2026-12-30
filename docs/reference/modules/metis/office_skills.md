# modules/metis/office_skills.py

[Source](../../../../modules/metis/office_skills.py) · [Index](../../README.md)

Spreadsheets and documents: checks a workbook for wrong formulas, answers questions about a table, makes workbooks with live
formulas, and writes Word documents, slides and invoices.

## _shape

```python
_shape(formula: str, row: int, col: int) -> str
```

A formula with its references written as offsets, so that a copied formula looks the same in each row.

**Arguments**

- `formula` (`str`): The formula as you said it.
- `row` (`int`): Its row.
- `col` (`int`): Its column.

**Returns**

- `str`: A formula with its references written as offsets, so that a copied formula looks the
  same in each row.

## check_book

```python
check_book(path: Path) -> list[tuple[str, str]]
```

Likely mistakes in a workbook.

**Arguments**

- `path` (`Path`): An .xlsx file.

**Returns**

- `list[tuple[str, str]]`: Where and what.

## check_spreadsheet

```python
check_spreadsheet(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Look for wrong formulas in a workbook.

Say, for example: "check the spreadsheet budget.xlsx".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request with the file's name.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The findings.

## make_spreadsheet

```python
make_spreadsheet(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Make a workbook with headings, live formulas and a total row.

Say, for example: "make a spreadsheet with columns part, quantity, price, total = quantity *
price".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``cols``, such as "item, quantity, price, total = quantity * price"; or ``kind``.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: When a formula names an unknown column.

## ask_table

```python
ask_table(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Totals and averages from a table, also per group.

Say, for example: "what is the total sales by region in sales.csv".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): The calculation, column, group or condition.

**Returns**

- `tuple[str, dict]`: The figures.

**Raises**

- `ValueError`: When a column isn't there.

## make_document

```python
make_document(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Write a Word document or slides, from your text or about a topic.

Say, for example: "make a presentation about fuel cells".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request; line breaks are kept.
- `m` (`dict`): ``k``, ``t`` and ``body``.

**Returns**

- `tuple[str, dict]`: The file.

**Raises**

- `ValueError`: Without a text and without a language model.

## invoice

```python
invoice(me: Any, text: str, m: dict) -> tuple[str, dict]
```

An invoice or quotation as PDF, with your details from the first one onwards.

Say, for example: "make an invoice for Asha Engineering: 3 x design review at 2000, GST 18%".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` and ``items``, such as "3 x design review at 2000, 1 x drawing at 500, GST 18%".

**Returns**

- `tuple[str, dict]`: The file and the total.

**Raises**

- `ValueError`: When no item has a price.

## invoice_details

```python
invoice_details(me: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep the name and address that go on your invoices.

Say, for example: "my invoice details are Omkar Rao, Pune".

**Arguments**

- `me` (`Any`): Metis.
- `text` (`str`): The request.
- `m` (`dict`): ``d``.

**Returns**

- `tuple[str, dict]`: A confirmation.

## _findings_sheet

```python
_findings_sheet(title, body)
```

Make a two-column workbook from findings.

**Arguments**

- `title` (`str`): The workbook's title.
- `body` (`str`): Findings as "Source: text", with an empty line between them.

**Returns**

- `dict`: The receipt.
