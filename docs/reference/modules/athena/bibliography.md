# modules/athena/bibliography.py

[Source](../../../../modules/athena/bibliography.py) · [Index](../../README.md)

Reading a paper's reference list and working out which of YOUR other
documents each reference points at (cross-document citation
graphs).

Why this exists
---------------
Athena's chunk index cannot answer "which paper cites which". Ingestion runs
``PDFProcessor.clean_text`` over every page, which deletes URLs (so every
``https://doi.org/...`` is gone), flattens line breaks (so reference entries
run together) and the sentence-based chunker then drops short fragments. The
reference list is the one part of a paper where all of that matters. So this
module works on RAW text read from the source file, and the index is only used
to learn which files exist.

What is here (all pure Python, no I/O, no third-party imports)
--------------------------------------------------------------
* ``find_reference_section`` / ``split_references`` / ``parse_reference``:
  raw text -> a list of :class:`Reference`.
* ``identity_from_*``: a document's own title / arXiv id / DOI / year.
* ``match_references``: references x library documents -> citation links,
  each carrying the METHOD that matched and a confidence.

Honesty rules (same spirit as ``citation_service``)
---------------------------------------------------
* A link is only made on evidence: an exact DOI, an exact arXiv id, or the
  document's own title appearing in the reference entry. Author + year alone
  is NOT evidence (one author publishes several papers a year).
* A reference that two different library documents match equally well is
  reported as ambiguous and produces NO link, rather than a coin-flip.
* A document with a short or generic title (fewer than three words) can only
  be matched by DOI or arXiv id, because "Attention" or "Deep Learning"
  appears inside hundreds of unrelated entries.
* Nothing is invented: a title, year or id that cannot be read stays empty.

## fold

```python
fold(text: str) -> str
```

Lower-case, strip accents and ligatures. Keeps punctuation.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

## tokens

```python
tokens(text: str) -> list[str]
```

Alphanumeric word tokens of ``fold(text)`` - the unit title matching works on.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: Alphanumeric word tokens of ``fold(text)`` - the unit title matching works on.

## norm_title

```python
norm_title(text: str) -> str
```

Write a title so that spellings can be compared.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A title so that spellings can be compared.

## clean_doi

```python
clean_doi(raw: str) -> str
```

A DOI as it should be compared: lower case, trailing punctuation removed.

**Arguments**

- `raw` (`str`): The DOI as it was found.

**Returns**

- `str`: The cleaned doi.

## find_doi

```python
find_doi(text: str) -> str
```

Find a DOI in a text.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A DOI in a text.

## find_arxiv_id

```python
find_arxiv_id(text: str) -> str
```

The first arXiv id in *text*, version suffix removed; '' if none.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: The first arXiv id in *text*, version suffix removed; '' if none.

## arxiv_id_from_filename

```python
arxiv_id_from_filename(file_name: str) -> str
```

'arxiv_2301.01234.md' (what paper_monitor writes) or '1706.03762v5.pdf'
(what arXiv itself names a download). Old-style ids contain a slash, which
paper_monitor writes as '_' ('arxiv_hep-th_9901001.md').

**Arguments**

- `file_name` (`str`): The name of the file.

**Returns**

- `str`: The text.

## year_from_arxiv_id

```python
year_from_arxiv_id(arxiv_id: str) -> Optional[int]
```

New-style ids start YYMM: '1706.03762' -> 2017. Old style: 'hep-th/9901001' -> 1999.

**Arguments**

- `arxiv_id` (`str`): Identifier of the arxiv.

**Returns**

- `Optional[int]`: The number. None when there is nothing to give.

## Reference

```python
class Reference
```

One entry of a paper's reference list.

### Reference.to_dict

```python
to_dict() -> dict
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict`: The fields by name.

### Reference.from_dict

```python
from_dict(d: dict) -> 'Reference'
```

Build an instance from dict.

**Arguments**

- `d` (`dict`): The saved data.

**Returns**

- `'Reference'`: An instance from dict.

## Identity

```python
class Identity
```

Who a document says it is. Every field may be empty; ``title_source`` says how the title was found.

### Identity.to_dict

```python
to_dict() -> dict
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict`: The fields by name.

### Identity.from_dict

```python
from_dict(d: dict) -> 'Identity'
```

Build an instance from dict.

**Arguments**

- `d` (`dict`): The saved data.

**Returns**

- `'Identity'`: An instance from dict.

## text_before_references

```python
text_before_references(text: str) -> str
```

*text* up to its first reference-list heading: the part that says who the document IS.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `str`: The text.

## has_reference_heading

```python
has_reference_heading(text: str) -> bool
```

True if any line of *text* is a reference-list heading (used to find the right tail page).

**Arguments**

- `text` (`str`): The text.

**Returns**

- `bool`: True if any line of *text* is a reference-list heading (used to find the right tail
  page), otherwise False.

## find_reference_section

```python
find_reference_section(text: str, early_cutoff: bool=True) -> Optional[str]
```

The text after the LAST reference-list heading, cut at a following
appendix-type heading. None when the document has no such heading.

The last heading is used because "References" can also open a short
section earlier (a related-work note, a table of contents). A heading in
the first third of a long document is ignored for the same reason, unless
``early_cutoff`` is False - which is what a caller passes when *text* is
already only the tail of the document, so "early in this text" means
nothing.

**Arguments**

- `text` (`str`): The text to work on.
- `early_cutoff` (`bool`): Whether a list of references near the beginning is believed. Defaults
  to ``True``.

**Returns**

- `Optional[str]`: The text after the LAST reference-list heading, cut at a following
  appendix-type heading. None if ``not text`` or ``start_idx is None``.

## _is_increasing

```python
_is_increasing(nums: list[int]) -> bool
```

Mostly 1,2,3,... - tolerant of a few missed numbers, not of random digits.

**Arguments**

- `nums` (`list[int]`): The numbers in front of the references.

**Returns**

- `bool`: True for yes, False for no.

## _join_lines

```python
_join_lines(lines: Iterable[str]) -> str
```

Re-join wrapped lines of one entry, repairing hyphenation at a line break.

**Arguments**

- `lines` (`Iterable[str]`): Lines of text.

**Returns**

- `str`: The text.

## split_references

```python
split_references(section: str) -> list[str]
```

Split a reference section into one string per entry.

Handles ``[1] ...``, ``1. ...`` and author-year lists. Anything it cannot
confidently split is returned as one entry per blank-line paragraph, or as
nothing - never as a guess that merges two papers into one.

**Arguments**

- `section` (`str`): The part with the references.

**Returns**

- `list[str]`: The parts.

## _cut

```python
_cut(text: str, marks: list) -> list[str]
```

Cut a reference list at the marks where its entries begin.

**Arguments**

- `text` (`str`): The text to work on.
- `marks` (`list`): The places at which references begin.

**Returns**

- `list[str]`: The entries, each a ``str``.

## _entry_years

```python
_entry_years(text: str) -> list[int]
```

Plausible publication years in an entry, ignoring digits inside DOIs / arXiv ids / page ranges.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[int]`: Plausible publication years in an entry, ignoring digits inside DOIs / arXiv ids
  / page ranges.

## _name_word

```python
_name_word(w: str) -> bool
```

Whether a word looks like part of a person's name.

**Arguments**

- `w` (`str`): The word.

**Returns**

- `bool`: True if a word looks like part of a person's name, otherwise False.

## _author_like

```python
_author_like(seg: str, first: bool=False) -> bool
```

A segment that reads as an author list: 'Smith, J', 'et al', 'A. B. Jones', and, for the first segment of
an entry, full-name lists such as 'Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio'. (Full-name lists are
only accepted in first position, where authors come, because a Title Case title such as 'Rich Feature
Hierarchies and Semantic Segmentation' has the same shape.)

**Arguments**

- `seg` (`str`): A piece of the reference.
- `first` (`bool`): Whether it is the first piece of the reference. Defaults to ``False``.

**Returns**

- `bool`: True for yes, False for no.

## _usable_title

```python
_usable_title(t: str) -> str
```

Keep a text as a title, unless it is too short or reads like a journal.

**Arguments**

- `t` (`str`): The title.

**Returns**

- `str`: The text.

## guess_title

```python
guess_title(entry: str) -> str
```

Best-effort title of a reference entry, used for DISPLAY and for grouping
unresolved references. Link-making never relies on this: it matches the
library document's own title against the whole entry instead. When no
guess looks trustworthy the answer is '' rather than a venue or an author.

**Arguments**

- `entry` (`str`): One line of the list of references.

**Returns**

- `str`: The text.

## parse_reference

```python
parse_reference(entry: str) -> Reference
```

Take a reference apart: authors, year, title and DOI.

**Arguments**

- `entry` (`str`): One line of the list of references.

**Returns**

- `Reference`: The parsed reference.

## parse_reference_section

```python
parse_reference_section(section: str) -> list[Reference]
```

References of a section that has ALREADY been cut at its heading.

**Arguments**

- `section` (`str`): The part with the references.

**Returns**

- `list[Reference]`: The parsed reference section.

## parse_references

```python
parse_references(text: str, early_cutoff: bool=True) -> tuple[list[Reference], bool]
```

(references, found_a_reference_section) for a document's raw text.

**Arguments**

- `text` (`str`): The text to work on.
- `early_cutoff` (`bool`): Whether a list of references near the beginning is believed. Defaults
  to ``True``.

**Returns**

- `tuple[list[Reference], bool]`: The parsed references.

## year_from_text

```python
year_from_text(text: str) -> Optional[int]
```

The publication year a first page states in a date-like context, else None.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[int]`: The publication year a first page states in a date-like context, else None.

## identity_from_markdown

```python
identity_from_markdown(text: str, file_name: str='') -> Optional[Identity]
```

The Markdown that mnemosyne's paper_monitor writes for each arXiv paper
('# Title' then '- arXiv: ..', '- Authors: ..', '- Published: ..').
None when the text does not look like one of those files.

**Arguments**

- `text` (`str`): The text to work on.
- `file_name` (`str`): The name of the file. Defaults to ``''``.

**Returns**

- `Optional[Identity]`: The Markdown that mnemosyne's paper_monitor writes for each arXiv paper
  ('# Title' then '- arXiv: ..', '- Authors: ..', '- Published: ..'). None if ``not m or
  'arXiv' not in meta``.

## identity_from_first_page

```python
identity_from_first_page(lines: list[tuple[str, float]], page_text: str, file_name: str='', pdf_title: str='', pdf_author: str='') -> Identity
```

Identity of a document from its first page.

*lines* are ``(text, font_size)`` in reading order (``font_size`` 0 when
the source has no sizes, e.g. a Word file). The title is, in order of
trust: the largest-type block on the page; the file's own metadata title
when it looks like a real title; the first reasonable line; the file name.

**Arguments**

- `lines` (`list[tuple[str, float]]`): *lines* are ``(text, font_size)`` in reading order (``font_size`` 0
  when the source has no sizes, e.g.
- `page_text` (`str`): The text of the first page.
- `file_name` (`str`): The name of the file. Defaults to ``''``.
- `pdf_title` (`str`): The title as the file has it. Defaults to ``''``.
- `pdf_author` (`str`): The author as the file names him. Defaults to ``''``.

**Returns**

- `Identity`: Identity of a document from its first page.

## _tidy_title

```python
_tidy_title(title: str) -> str
```

Repair a title that was broken over two lines.

**Arguments**

- `title` (`str`): Title text.

**Returns**

- `str`: The text.

## identity_from_filename

```python
identity_from_filename(file_name: str) -> Identity
```

Title (and year) from a file name. Handles the common 'Author_2017_Title_words.pdf' / 'Author - 2017 -
Title.pdf' layout: the author and year are taken off the front, so the title can be matched.

**Arguments**

- `file_name` (`str`): The name of the file.

**Returns**

- `Identity`: Title (and year) from a file name.

## LibraryDoc

```python
class LibraryDoc
```

What the matcher needs to know about one library document.

### LibraryDoc.__post_init__

```python
__post_init__() -> None
```

Validate and normalise fields after dataclass initialisation.

## Link

```python
class Link
```

``source`` cites ``target``.

### Link.to_dict

```python
to_dict() -> dict
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict`: The fields by name.

## MatchOutcome

```python
class MatchOutcome
```

Match outcome record.

## _year_gap

```python
_year_gap(doc_year: Optional[int], ref_years: list) -> Optional[int]
```

Smallest distance between the document's year and any year in the entry; None if either is unknown.

**Arguments**

- `doc_year` (`Optional[int]`): The year of your document.
- `ref_years` (`list`): The years that the reference names.

**Returns**

- `Optional[int]`: Smallest distance between the document's year and any year in the entry; None
  if either is unknown.

## _fuzzy_title_hit

```python
_fuzzy_title_hit(title_toks: list[str], entry_toks: list[str]) -> float
```

Best similarity of the title against any same-length window of the entry (0 when hopeless).

**Arguments**

- `title_toks` (`list[str]`): The words of the title.
- `entry_toks` (`list[str]`): The words of the reference.

**Returns**

- `float`: Best similarity of the title against any same-length window of the entry (0 when
  hopeless).

## _score_title

```python
_score_title(doc: LibraryDoc, ref: Reference, entry_toks: list[str], entry_set: frozenset, entry_norm: str)
```

(method, confidence, year_mismatch) for a title-based match, or None.

**Arguments**

- `doc` (`LibraryDoc`): The document to work on.
- `ref` (`Reference`): The reference.
- `entry_toks` (`list[str]`): The words of the reference.
- `entry_set` (`frozenset`): The words of the reference.
- `entry_norm` (`str`): The reference without capitals and marks.

**Returns**

- The computed title.

## match_references

```python
match_references(refs_by_doc: dict[str, list[Reference]], docs: Iterable[LibraryDoc]) -> MatchOutcome
```

Resolve every reference of every document against the library.

``refs_by_doc`` maps a document key to its parsed references; ``docs`` is
the whole library (a document may be cited without having a reference list
of its own, e.g. an arXiv abstract file).

**Arguments**

- `refs_by_doc` (`dict[str, list[Reference]]`): The references of each document.
- `docs` (`Iterable[LibraryDoc]`): Documents to work on.

**Returns**

- `MatchOutcome`: Every reference of every document against the library.

## reference_group_key

```python
reference_group_key(ref: Reference) -> str
```

A key two entries share only when they are the same work: DOI, arXiv id,
or an identical normalised title of at least four words. '' otherwise,
which keeps weak guesses from merging different papers.

**Arguments**

- `ref` (`Reference`): The reference.

**Returns**

- `str`: A key two entries share only when they are the same work: DOI, arXiv id, or an
  identical normalised title of at least four words. '' otherwise, which keeps weak
  guesses from merging different papers.
