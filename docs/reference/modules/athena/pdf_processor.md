# modules/athena/pdf_processor.py

[Source](../../../../modules/athena/pdf_processor.py) · [Index](../../README.md)

PDF text extraction (with OCR fallback) and semantic chunking.
Fixed for Hestia integration: config import is now relative.

## PDFProcessor

```python
class PDFProcessor
```

PDF processor.

### PDFProcessor.__init__

```python
__init__(chunk_size: Optional[int]=None, chunk_overlap: Optional[int]=None) -> None
```

Initialise the ``PDFProcessor``.

**Arguments**

- `chunk_size` (`Optional[int]`): How long a passage is, in characters. Optional.
- `chunk_overlap` (`Optional[int]`): How much two passages share, in characters. Optional.

### PDFProcessor.use_gpu

```python
use_gpu() -> bool
```

Whether a graphics card can help; asked when a page has to be read, since ``torch`` is large.

**Returns**

- `bool`: True if so.

### PDFProcessor.extract_text_from_pdf

```python
extract_text_from_pdf(file_path: str) -> List[Dict[str, Any]]
```

Read a PDF's text; pages without any are read as pictures.

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `List[Dict[str, Any]]`: The parsed text from pdf.

### PDFProcessor.process_pdf

```python
process_pdf(file_path: str, chunk_size: Optional[int]=None, chunk_overlap: Optional[int]=None) -> List[Dict[str, Any]]
```

Read a PDF and cut it into passages.

**Arguments**

- `file_path` (`str`): Path of the file to work on.
- `chunk_size` (`Optional[int]`): How long a passage is, in characters. Optional.
- `chunk_overlap` (`Optional[int]`): How much two passages share, in characters. Optional.

**Returns**

- `List[Dict[str, Any]]`: A PDF and cut it into passages.

### PDFProcessor._structured_chunks

```python
_structured_chunks(file_path: str) -> List[Dict[str, Any]]
```

Table/figure chunks for *file_path*; [] if disabled or anything goes wrong.

**Arguments**

- `file_path` (`str`): Where the file is.

**Returns**

- `List[Dict[str, Any]]`: The entries, each a ``Dict``.

### PDFProcessor._extract_pymupdf

```python
_extract_pymupdf(file_path: str) -> List[Dict[str, Any]]
```

Read the text that is stored in a PDF.

**Arguments**

- `file_path` (`str`): Path of the file to work on.

**Returns**

- `List[Dict[str, Any]]`: The parsed pymupdf.

### PDFProcessor._extract_ocr

```python
_extract_ocr(file_path: str, *, skip=()) -> List[Dict[str, Any]]
```

Read the pages of a scanned PDF as pictures.

**Arguments**

- `file_path` (`str`): Path of the file to work on.
- `skip` (`Iterable[int]`): Pages that already have text, counted from 1. Defaults to none.

**Returns**

- `List[Dict[str, Any]]`: The text by page.

### PDFProcessor._pick_ocr_language

```python
_pick_ocr_language(image: Image.Image) -> str
```

Auto-detect the document language unless disabled in config.

**Arguments**

- `image` (`Image.Image`): The image to work on.

**Returns**

- `str`: The text.

### PDFProcessor._tesseract_text

```python
_tesseract_text(image: Image.Image, lang: str) -> str
```

Raw Tesseract call for *lang*; raises on failure (callers decide how to cope).

**Arguments**

- `image` (`Image.Image`): The image to work on.
- `lang` (`str`): The language, as a short code.

**Returns**

- `str`: Raw Tesseract call for *lang*; raises on failure (callers decide how to cope).

### PDFProcessor._tesseract_ocr

```python
_tesseract_ocr(image: Image.Image) -> str
```

Read a picture's text with Tesseract.

**Arguments**

- `image` (`Image.Image`): The image to work on.

**Returns**

- `str`: A picture's text with Tesseract.

### PDFProcessor._easyocr_fallback

```python
_easyocr_fallback(image: Image.Image, page_number: int) -> str
```

Read a picture's text with EasyOCR when Tesseract can't.

**Arguments**

- `image` (`Image.Image`): The image to work on.
- `page_number` (`int`): The number of the page.

**Returns**

- `str`: A picture's text with EasyOCR when Tesseract can't.

### PDFProcessor._vision_describe

```python
_vision_describe(image)
```

Have a vision model describe a page that holds no text.

**Arguments**

- `image`: The image to work on.

**Returns**

- The description.

### PDFProcessor.clean_text

```python
clean_text(text: str) -> str
```

Remove addresses, odd characters and needless spaces.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned text.

### PDFProcessor.semantic_chunking

```python
semantic_chunking(text: str, chunk_size: Optional[int]=None, chunk_overlap: Optional[int]=None) -> List[str]
```

Split *text* into semantically-grouped chunks around headings.

*chunk_size*/*chunk_overlap* override the instance defaults for
this call only (a caller resolves a per-document-
type value via `AthenaConfig.chunk_config_by_type` and passes it
here, rather than every document in the whole index sharing one
global chunk size).

**Arguments**

- `text` (`str`): The text.
- `chunk_size` (`Optional[int]`): How long a passage is, in characters. Optional.
- `chunk_overlap` (`Optional[int]`): How much two passages share, in characters. Optional.

**Returns**

- `List[str]`: The parts.

### PDFProcessor._make_page

```python
_make_page(text: str, page_number: int, file_path: str, total_pages: int) -> Dict[str, Any]
```

Build a page.

**Arguments**

- `text` (`str`): The text to work on.
- `page_number` (`int`): The number of the page.
- `file_path` (`str`): Path of the file to work on.
- `total_pages` (`int`): How many pages there are.

**Returns**

- `Dict[str, Any]`: A dictionary with ``text``, ``page_number``, ``file_name``,
  ``file_path`` and ``total_pages``.

### PDFProcessor._is_blank_page

```python
_is_blank_page(pil_img: Image.Image) -> bool
```

Return whether blank page.

**Arguments**

- `pil_img` (`Image.Image`): The page as a picture.

**Returns**

- `bool`: True if blank page, otherwise False.

## get_supported_files

```python
get_supported_files(data_dir: Optional[str]=None) -> List[Dict[str, str]]
```

List the files of a folder that can be read.

**Arguments**

- `data_dir` (`Optional[str]`): Path of the data folder. Optional.

**Returns**

- `List[Dict[str, str]]`: The files of a folder that can be read.

## get_organization_structure

```python
get_organization_structure(data_dir: Optional[str]=None) -> Dict[str, Dict[str, List[str]]]
```

Group a folder's files by subject and module.

**Arguments**

- `data_dir` (`Optional[str]`): Path of the data folder. Optional.

**Returns**

- `Dict[str, Dict[str, List[str]]]`: What was collected, with ``str`` keys.
