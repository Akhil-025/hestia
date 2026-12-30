# modules/pluto/receipts.py

[Source](../../../../modules/pluto/receipts.py) · [Index](../../README.md)

Log an expense from a photo of a receipt.

Pipeline: image file -> OCR text -> pick out merchant, total and date ->
save through the same ``expenses`` table ``log_expense`` writes to.

On "pairs with Iris's OCR pipeline": Iris has no OCR step in this codebase
(it captions and embeds images), so this module runs pytesseract itself, the
same library Athena uses for scanned PDFs. ``pytesseract`` and Pillow are in
requirements.txt; the Tesseract program must be installed separately. When
either is missing the reply says so rather than failing.

OCR misreads digits, so a wrong total is the main risk. The rules:

* A total is trusted only when it sits on a line labelled like a total
  ("grand total", "amount payable", "total", ...). Subtotal, tax, discount,
  change and tender lines are never taken for it.
* With no labelled total the reply shows what was read and asks for the
  amount instead of guessing from "the biggest number on the page".
* The reply always states what was saved (amount, merchant, date) so a
  misread is visible at once.
* Same amount and merchant already logged for that day is reported as a
  likely duplicate and not saved, unless the caller confirms.

The receipt image itself is never copied or stored by this module.

## path_in_text

```python
path_in_text(raw: str) -> str
```

The image path written in a request ("log this receipt C:\Users\me\bill.jpg"), or "".

**Arguments**

- `raw` (`str`): The user's words.

**Returns**

- `str`: The path as written.

## ReceiptError

```python
class ReceiptError(Exception)
```

Something the user can act on (missing file, OCR not installed, ...).

## ParsedReceipt

```python
class ParsedReceipt
```

Parsed receipt record.

### ParsedReceipt.confident

```python
confident() -> bool
```

Whether the total stood beside a word such as "total".

**Returns**

- `bool`: True if the total stood beside a word such as "total", otherwise False.

## _to_amount

```python
_to_amount(text: str) -> Optional[float]
```

Read an amount from a receipt.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[float]`: The amount. None if ``ValueError`` is caught.

## _amounts_in

```python
_amounts_in(line: str) -> list[float]
```

Find the amounts in a line.

**Arguments**

- `line` (`str`): One line of text.

**Returns**

- `list[float]`: The amounts in a line.

## find_total

```python
find_total(lines: list[str]) -> tuple[Optional[float], bool]
```

(amount, came_from_a_total_line). Falls back to the largest amount, unlabelled.

**Arguments**

- `lines` (`list[str]`): Lines of text.

**Returns**

- `tuple[Optional[float], bool]`: (amount, came_from_a_total_line).

## find_date

```python
find_date(text: str, today: Optional[date]=None) -> Optional[date]
```

First plausible date: day-first numeric (Indian receipts), ISO, or '12 Mar 2026'.

Dates in the future, or more than two years back, are ignored as OCR noise.

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `Optional[date]`: First plausible date: day-first numeric (Indian receipts), ISO, or '12 Mar
  2026'. None when there is nothing to give.

## find_merchant

```python
find_merchant(lines: list[str]) -> Optional[str]
```

First of the top few lines that looks like a shop name.

**Arguments**

- `lines` (`list[str]`): Lines of text.

**Returns**

- `Optional[str]`: First of the top few lines that looks like a shop name. None when there is
  nothing to give.

## parse_receipt_text

```python
parse_receipt_text(text: str, today: Optional[date]=None) -> ParsedReceipt
```

Read shop, date and total from a receipt's text.

**Arguments**

- `text` (`str`): The text to work on.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `ParsedReceipt`: The parsed receipt text.

## tesseract_ocr

```python
tesseract_ocr(path: Path) -> str
```

Default OCR: Pillow + pytesseract. Raises ReceiptError with an install hint if absent.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `str`: The text.

**Raises**

- `ReceiptError`: When the wrapped operation fails.

## ReceiptIngestor

```python
class ReceiptIngestor
```

Receipt ingestor.

### ReceiptIngestor.__init__

```python
__init__(db: Any=None, currency: str='₹', ocr_fn: Optional[Callable[[Path], str]]=None, category_fn: Optional[Callable[[str, float], str]]=None, sanitize_fn: Optional[Callable[[str], str]]=None)
```

Initialise the ``ReceiptIngestor``.

**Arguments**

- `db` (`Any`): Database handle. Optional.
- `currency` (`str`): Currency code. Defaults to ``'₹'``.
- `ocr_fn` (`Optional[Callable[[Path], str]]`): Reads the text of a picture. Optional.
- `category_fn` (`Optional[Callable[[str, float], str]]`): Finds the category of an expense.
  Optional.
- `sanitize_fn` (`Optional[Callable[[str], str]]`): Makes a text safe to store. Optional.

### ReceiptIngestor.check_image

```python
check_image(path_text: str) -> Path
```

Validate a user-supplied path. Raises ReceiptError.

**Arguments**

- `path_text` (`str`): Where the file is.

**Returns**

- `Path`: The ``Path``.

**Raises**

- `ReceiptError`: If ``size == 0 or size > MAX_IMAGE_BYTES``.

### ReceiptIngestor.ingest

```python
ingest(entities: dict, today: Optional[date]=None) -> dict
```

Read a receipt from a picture and save the expense.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ReceiptIngestor.look

```python
look(text: str) -> dict
```

What a receipt says and whether it is logged already. Saves nothing.

**Arguments**

- `text` (`str`): The receipt's text.

**Returns**

- `dict`: ``merchant``, ``amount``, ``date`` (ISO), ``sure`` (a labelled total was found) and ``duplicate``.

### ReceiptIngestor.ingest_text

```python
ingest_text(text: str, entities: dict, today: Optional[date]=None) -> dict
```

The part after OCR, separate so it can be tested without an image.

**Arguments**

- `text` (`str`): The text to work on.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### ReceiptIngestor._read_back

```python
_read_back(p: ParsedReceipt, merchant: str) -> str
```

Say what was read from the receipt.

**Arguments**

- `p` (`ParsedReceipt`): What was read from the receipt.
- `merchant` (`str`): The name of the shop.

**Returns**

- `str`: The finished text.

### ReceiptIngestor._duplicate

```python
_duplicate(amount: float, description: str, when: Optional[date], today: Optional[date]) -> bool
```

Whether this expense is already saved.

**Arguments**

- `amount` (`float`): Amount of money.
- `description` (`str`): What the money was spent on.
- `when` (`Optional[date]`): When it should happen.
- `today` (`Optional[date]`): Today's date (injectable for tests).

**Returns**

- `bool`: True if this expense is already saved, otherwise False.

### ReceiptIngestor._fmt

```python
_fmt(amount: float) -> str
```

Write an amount in your currency.

**Arguments**

- `amount` (`float`): Amount of money.

**Returns**

- `str`: The formatted text.

## _err

```python
_err(response: str) -> dict
```

Build an answer for something that didn't work.

**Arguments**

- `response` (`str`): Response to inspect.

**Returns**

- `dict`: Response dict with the reply text under ``response``.
