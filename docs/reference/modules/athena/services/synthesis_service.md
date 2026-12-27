# modules/athena/services/synthesis_service.py

[Source](../../../../../modules/athena/services/synthesis_service.py) · [Index](../../../README.md)

Multi-document synthesis over already-ingested content: literature review generation, research-gap detection, and
comparative queries across documents.

All three share the same shape — gather representative content from one
or more already-ingested documents (via `MergedLocalRAG.get_chunks_for_file`
/ a targeted `search`, never a fresh document fetch — this operates
entirely on what's already in the index), build one prompt, ask the LLM
to synthesize, return prose. Kept as one small service rather than three
separate ones since the gather-then-synthesize shape and error handling
are identical; only the prompt differs.

None of these methods are wired to a user-facing intent yet in THIS
change — see `modules/athena/engine.py` for the handlers that call them
and `CONTRIBUTING.md` for the intent-registration checklist if extending
this further.

## SynthesisService

```python
class SynthesisService
```

Synthesis service.

### SynthesisService.__init__

```python
__init__(rag, ai) -> None
```

*rag*: a MergedLocalRAG (or anything with list_files/get_chunks_for_file/search).
*ai*: a HestiaLLMAdapter (or anything with .generate(prompt) -> {"text", "error"}).

**Arguments**

- `rag`: A MergedLocalRAG (or anything with list_files/get_chunks_for_file/search).
- `ai`: A HestiaLLMAdapter (or anything with .generate(prompt) -> {"text", "error"}).

### SynthesisService._gather_subject_material

```python
_gather_subject_material(subject: str) -> list[tuple[str, str]]
```

[(file_name, joined_text)] for every file ingested under *subject*.

**Arguments**

- `subject` (`str`): The subject.

**Returns**

- `list[tuple[str, str]]`: The entries, each a ``tuple``.

### SynthesisService._call_llm

```python
_call_llm(prompt: str, empty_message: str) -> str
```

Shared error handling for every synthesis call in this service.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.
- `empty_message` (`str`): What to say when the model gives nothing.

**Returns**

- `str`: Shared error handling for every synthesis call in this service.

### SynthesisService.generate_literature_review

```python
generate_literature_review(subject: str) -> dict[str, Any]
```

Synthesize a literature-review-style overview across every
document ingested under *subject* — recurring themes, points of
agreement/disagreement between sources, and an overall summary.
Returns {"review": str, "sources": [file_name, ...]} — empty
review with an explanatory message if there's nothing ingested
for the subject, never raises.

**Arguments**

- `subject` (`str`): Subject line.

**Returns**

- `dict[str, Any]`: The generated literature review.

### SynthesisService.detect_research_gaps

```python
detect_research_gaps(subject: str) -> dict[str, Any]
```

Look for recurring "limitations", "future work", or open-question
language across a subject's ingested documents and synthesize
what gaps the sources themselves point to. This is explicitly
about what the SOURCES SAY is unresolved, not an independent
judgement Hestia forms about the field.

**Arguments**

- `subject` (`str`): Subject line.

**Returns**

- `dict[str, Any]`: A dictionary with ``gaps`` and ``sources``.

### SynthesisService.compare_documents

```python
compare_documents(question: str, file_names: list[str], subject: Optional[str]=None) -> dict[str, Any]
```

Answer *question* by comparing content ACROSS the named files
specifically — not a general subject-wide synthesis, a targeted
comparison of exactly the documents named. Returns which of the
requested files actually had content to compare, since a name
that doesn't match anything ingested is a likely typo worth
surfacing rather than silently ignoring.

**Arguments**

- `question` (`str`): The user's question.
- `file_names` (`list[str]`): The names of the documents.
- `subject` (`Optional[str]`): Subject line. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``answer``, ``compared`` and ``missing``.

### SynthesisService.translate_document

```python
translate_document(file_name: str, target_language: str, subject: Optional[str]=None) -> dict[str, Any]
```

Translate an already-ingested document's content into
*target_language* via the same local LLM used for everything
else in this service — no separate translation API/library, since
the model itself handles this reasonably for common languages.

Chunked internally at roughly `_MAX_CHARS_PER_DOCUMENT`-sized
pieces and translated piece by piece, then rejoined — a document
long enough to need chunking for ingestion is long enough to need
it here too, for the same context-window reasons.

**Arguments**

- `file_name` (`str`): The name of the file.
- `target_language` (`str`): The language to translate into.
- `subject` (`Optional[str]`): Subject line. Optional.

**Returns**

- `dict[str, Any]`: A dictionary with ``translation``, ``file_name``, ``target_language``
  and ``chunks_translated``.
