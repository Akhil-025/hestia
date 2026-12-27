# modules/athena/generation.py

[Source](../../../../modules/athena/generation.py) · [Index](../../README.md)

Report generation for Athena.

One report model, several renderers
-----------------------------------
``ReportModel`` (title, sections, references) is built once, from the
literature review Athena can already write plus the file-based citations
the citation manager produces. Every output format renders that same
model, so a fix to content shows up in all of them:

* ``render_pdf``    -- reportlab
* ``render_latex``  -- a ``.tex`` plus a ``.bib``
* ``render_pptx``   -- python-pptx slide deck

``generate_methodology`` asks the model for a JSON research-method
skeleton, validates it strictly, and turns it into a ``ReportModel`` so it
goes through the same renderers.

Honest limits
-------------
* References are FILE-based (see citation_service.py): no author or year
  is invented.
* When the model is down or returns junk, nothing half-written is saved:
  callers get ``None`` / a ``GenerationError`` carrying a plain message.
* The LaTeX output is a scaffold meant to be edited, not a finished paper.

## GenerationError

```python
class GenerationError(Exception)
```

A failure with a message that is safe to say to the user.

## Section

```python
class Section
```

Section record.

## Reference

```python
class Reference
```

Reference record.

## ReportModel

```python
class ReportModel
```

Report model record.

### ReportModel.paragraphs

```python
paragraphs(section: Section) -> list[str]
```

Split a section into paragraphs.

**Arguments**

- `section` (`Section`): The part of the report.

**Returns**

- `list[str]`: The parts.

## normalise_format

```python
normalise_format(value: Optional[str], default: str='pdf') -> str
```

Canonical format name; raises GenerationError for one we can't make.

**Arguments**

- `value` (`Optional[str]`): The value to work on.
- `default` (`str`): Value to fall back to. Defaults to ``'pdf'``.

**Returns**

- `str`: The cleaned format.

**Raises**

- `GenerationError`: If ``key not in _FORMAT_ALIASES``.

## build_references

```python
build_references(sources: list[dict[str, Any]]) -> list[Reference]
```

File-based references from search-source dicts or {"file_name"} dicts.

**Arguments**

- `sources` (`list[dict[str, Any]]`): The sources.

**Returns**

- `list[Reference]`: The entries, each a ``Reference``.

## review_failed

```python
review_failed(review: str) -> bool
```

SynthesisService reports failure as a plain sentence; detect it.

**Arguments**

- `review` (`str`): What was found wrong with the report.

**Returns**

- `bool`: True for yes, False for no.

## build_report_from_subject

```python
build_report_from_subject(synthesis, subject: str, title: Optional[str]=None) -> ReportModel
```

Report on *subject* from the literature review plus the reference list.
Raises GenerationError (with a user-safe message) when there is nothing
good to build from; never returns an empty report.

**Arguments**

- `synthesis`: What was worked out from the sources.
- `subject` (`str`): The subject.
- `title` (`Optional[str]`): Title text. Optional.

**Returns**

- `ReportModel`: An empty report.

**Raises**

- `GenerationError`: If ``review_failed(review)``.

## _extract_json_object

```python
_extract_json_object(text: str) -> Optional[dict]
```

The first JSON object in *text*, tolerating code fences and chatter.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `Optional[dict]`: The parsed json object.

## validate_methodology

```python
validate_methodology(obj: Any) -> Optional[dict[str, Any]]
```

Normalised methodology dict, or None if it isn't usable. Required: a
research question, a design, and at least one independent and one
dependent variable. Lists are coerced from a single string if needed.

**Arguments**

- `obj` (`Any`): The value to turn into something simple.

**Returns**

- `Optional[dict[str, Any]]`: Normalised methodology dict, or None if it isn't usable.

## methodology_to_report

```python
methodology_to_report(m: dict[str, Any]) -> ReportModel
```

Turn a planned study into a report.

**Arguments**

- `m` (`dict[str, Any]`): The method of the paper.

**Returns**

- `ReportModel`: The ``ReportModel``.

## generate_methodology

```python
generate_methodology(ai, question: str) -> dict[str, Any]
```

Ask the model for a methodology skeleton and validate it. *ai* is a
HestiaLLMAdapter-like object (``generate(prompt) -> {"text","error"}``).
Raises GenerationError with a clear message if the model is down or
returns something that isn't a usable skeleton.

**Arguments**

- `ai`: *ai* is a HestiaLLMAdapter-like object (``generate(prompt) -> {"text","error"}``).
- `question` (`str`): The user's question.

**Returns**

- `dict[str, Any]`: The generated methodology.

**Raises**

- `GenerationError`: If ``valid is None``.

## _bulletize

```python
_bulletize(body: str) -> list[str]
```

Deterministic bullets: list items as written, otherwise first sentences.

**Arguments**

- `body` (`str`): Body text.

**Returns**

- `list[str]`: Deterministic bullets: list items as written, otherwise first sentences.

## deterministic_outline

```python
deterministic_outline(model: ReportModel) -> list[dict[str, Any]]
```

Turn a report into slides without a language model, one for each section.

**Arguments**

- `model` (`ReportModel`): Name of the model to use.

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

## outline_with_llm

```python
outline_with_llm(ai, model: ReportModel) -> list[dict[str, Any]]
```

Ask the model for tighter slide bullets; fall back to the deterministic
outline on ANY problem (model down, junk JSON, empty result).

**Arguments**

- `ai`: The outline from the language model.
- `model` (`ReportModel`): Name of the model to use.

**Returns**

- `list[dict[str, Any]]`: The entries, each a ``dict``.

## _ref_line

```python
_ref_line(r: Reference) -> str
```

Write a source for a reference list.

**Arguments**

- `r` (`Reference`): The reference.

**Returns**

- `str`: A source for a reference list.

## _xml_escape

```python
_xml_escape(text: str) -> str
```

Make a text safe for XML.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text safe for XML.

## render_pdf

```python
render_pdf(model: ReportModel, path: str) -> str
```

Write *model* to a PDF at *path* (reportlab). Returns the path.

**Arguments**

- `model` (`ReportModel`): The report to write.
- `path` (`str`): Where the file is.

**Returns**

- `str`: The path.

## latex_escape

```python
latex_escape(text: str) -> str
```

Make a text safe for LaTeX.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text safe for LaTeX.

## _bib_value

```python
_bib_value(text: str) -> str
```

A value that is safe inside BibTeX braces.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A value that is safe inside BibTeX braces.

## render_latex

```python
render_latex(model: ReportModel, tex_path: str) -> tuple[str, str]
```

Write ``<name>.tex`` and, when there are references, ``<name>.bib``
next to it. Returns (tex_path, bib_path); bib_path is "" if no .bib was
needed. The .tex uses plain ``article`` and ``\nocite{*}``
so every reference is listed even before you add \cite commands.

**Arguments**

- `model` (`ReportModel`): Name of the model to use.
- `tex_path` (`str`): The report in LaTeX.

**Returns**

- `tuple[str, str]`: The values, in a fixed order: ``str``, ``str``.

## render_pptx

```python
render_pptx(model: ReportModel, path: str, outline: Optional[list[dict[str, Any]]]=None) -> str
```

Write a slide deck: title slide, one slide per outline entry, sources slide.

**Arguments**

- `model` (`ReportModel`): Name of the model to use.
- `path` (`str`): Filesystem path to work on.
- `outline` (`Optional[list[dict[str, Any]]]`): The slides to make; worked out from the report
  when left out.

**Returns**

- `str`: A slide deck.

## slugify

```python
slugify(text: str, max_len: int=40) -> str
```

Turn a title into a file name.

**Arguments**

- `text` (`str`): The text to work on.
- `max_len` (`int`): How many characters at most. Defaults to ``40``.

**Returns**

- `str`: The finished text.

## render

```python
render(model: ReportModel, fmt: str, out_dir: str, stem: str, outline_fn: Optional[Callable[[ReportModel], list[dict[str, Any]]]]=None) -> list[str]
```

Render *model* as *fmt* into *out_dir*; returns the file paths created.

**Arguments**

- `model` (`ReportModel`): The report to write.
- `fmt` (`str`): The form that is wanted.
- `out_dir` (`str`): The folder for the result.
- `stem` (`str`): The name without its ending.
- `outline_fn`: Makes the outline of the slides. Optional.

**Returns**

- `list[str]`: The file paths created.

**Raises**

- `GenerationError`: When the wrapped operation fails.

## parse_report_request

```python
parse_report_request(raw: str) -> tuple[str, Optional[str]]
```

(subject, format) from phrasings like "make a pdf report on heat transfer"
or "turn my machine learning notes into a powerpoint". Either may be
empty/None when it can't be found.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `tuple[str, Optional[str]]`: The parsed report request.

## parse_methodology_request

```python
parse_methodology_request(raw: str) -> str
```

The topic after "methodology for/on/about", or the query minus its lead-in.

**Arguments**

- `raw` (`str`): Your own words.

**Returns**

- `str`: The parsed methodology request.
