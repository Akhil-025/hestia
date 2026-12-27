# modules/athena/grounded.py

[Source](../../../../modules/athena/grounded.py) · [Index](../../README.md)

Grounded answers from your documents.

The old path sent the local model at most 3 excerpts of 800 characters and then cut the prompt at 4,000 characters,
often mid-sentence, with "cite sources" as the only instruction. This one:

* packs whole passages: neighbouring chunks of the same page are merged, files are interleaved so one long book
  can't crowd out everything else, and the budget (default 9,000 characters, with an 8k-token context requested from
  Ollama) is filled with complete passages only;
* numbers the sources [1], [2] with file name and page, and asks for a citation after every claim;
* checks every cited sentence against the passage it cites (core.citations): claims that don't match are marked ⚠;
* says plainly when your documents don't cover the question, and still shows the closest passages;
* with the model down, answers by quoting the most relevant sentences, cited, instead of failing.

## Packed

```python
class Packed
```

Packed record.

### Packed.page_label

```python
page_label() -> str
```

Write the pages of a source.

**Returns**

- `str`: The pages of a source.

### Packed.label

```python
label() -> str
```

Name a passage by its file and page.

**Returns**

- `str`: A passage by its file and page.

## _merge_text

```python
_merge_text(a: str, b: str) -> str
```

Join two chunks, dropping the overlap the chunker repeats at the boundary.

**Arguments**

- `a` (`str`): The first passage.
- `b` (`str`): The second passage.

**Returns**

- `str`: Two chunks.

## pack

```python
pack(sources: list, max_chars: int=9000, max_sources: int=8) -> list[Packed]
```

Join passages of the same page, number them and keep as many as fit into the prompt.

**Arguments**

- `sources` (`list`): The sources.
- `max_chars` (`int`): How many characters at most. Defaults to ``9000``.
- `max_sources` (`int`): Maximum sources. Defaults to ``8``.

**Returns**

- `list[Packed]`: The entries, each a ``Packed``.

## _call

```python
_call(llm: Any, prompt: str, num_ctx: int) -> Optional[str]
```

Ask the language model; None when it doesn't answer.

**Arguments**

- `llm` (`Any`): Language-model client.
- `prompt` (`str`): Prompt sent to the language model.
- `num_ctx` (`int`): Number of ctx.

**Returns**

- `Optional[str]`: The finished text.

## Grounded

```python
class Grounded
```

Grounded record.

### Grounded.sources_block

```python
sources_block(limit: int=8) -> str
```

List the sources with their numbers.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``8``.

**Returns**

- `str`: The sources with their numbers.

### Grounded.full

```python
full() -> str
```

The answer with its sources, and a warning when parts of it aren't backed.

**Returns**

- `str`: The answer with its sources, and a warning when parts of it aren't backed.

## GroundedAnswerer

```python
class GroundedAnswerer
```

Grounded answerer.

### GroundedAnswerer.__init__

```python
__init__(llm: Any=None, max_chars: int=9000, max_sources: int=8, num_ctx: int=8192, words: int=250)
```

Initialise the ``GroundedAnswerer``.

**Arguments**

- `llm` (`Any`): Language-model client. Optional.
- `max_chars` (`int`): How many characters at most. Defaults to ``9000``.
- `max_sources` (`int`): Maximum sources. Defaults to ``8``.
- `num_ctx` (`int`): Number of ctx. Defaults to ``8192``.
- `words` (`int`): Words to work on. Defaults to ``250``.

### GroundedAnswerer.prompt

```python
prompt(question: str, packed: list[Packed], task: str='') -> str
```

Write the request to the language model, with the passages and the question.

**Arguments**

- `question` (`str`): The user's question.
- `packed` (`list[Packed]`): The passages that were chosen.
- `task` (`str`): The task. Defaults to ``''``.

**Returns**

- `str`: The request to the language model.

### GroundedAnswerer.covered

```python
covered(question: str, packed: list[Packed]) -> bool
```

Whether the passages hold at least half of the question's words.

**Arguments**

- `question` (`str`): The user's question.
- `packed` (`list[Packed]`): The passages that were chosen.

**Returns**

- `bool`: True if the passages hold at least half of the question's words, otherwise False.

### GroundedAnswerer.extractive

```python
extractive(question: str, packed: list[Packed], k: int=4) -> str
```

Answer with direct quotes when no language model is there.

**Arguments**

- `question` (`str`): The user's question.
- `packed` (`list[Packed]`): The passages that were chosen.
- `k` (`int`): How many items to return. Defaults to ``4``.

**Returns**

- `str`: The finished text.

### GroundedAnswerer.answer

```python
answer(question: str, sources: list, task: str='', packed: Optional[list[Packed]]=None) -> Grounded
```

Answer a question from passages, and check the answer against them.

**Arguments**

- `question` (`str`): The user's question.
- `sources` (`list`): The sources.
- `task` (`str`): The task. Defaults to ``''``.
- `packed` (`Optional[list[Packed]]`): The passages that were chosen. Optional.

**Returns**

- `Grounded`: The ``Grounded``.
