# modules/prometheus/nav/answer.py

[Source](../../../../../modules/prometheus/nav/answer.py) · [Index](../../../README.md)

The answer engine: search -> read -> rank -> write -> verify.

1. Plan: the question becomes one query (quick), or several (pro: the model or rules write variants; comparisons
   split per side), with a focus (web/news/academic/discussions/video/code) and a time filter.
2. Search several providers at once, de-duplicate.
3. Read the best pages in parallel (HTML, JavaScript pages via the headless browser, PDFs).
4. Rank passages with BM25 against the question, with a per-source cap so one site can't dominate.
5. Write the answer with the local model, every claim cited [n]; with no model, quote the best sentences instead.
6. Verify every cited sentence against its source: content-word coverage and every number must appear in a cited
   source. Claims that don't check out are marked, so you see what to double-check. (Perplexity doesn't do this.)

Deep research runs this per sub-question and writes a cited markdown report. Fact-check returns a verdict.

## Source

```python
class Source
```

Source record.

## Answer

```python
class Answer
```

Answer record.

### Answer.sources_block

```python
sources_block(limit: int=8) -> str
```

List the sources with site and date.

**Arguments**

- `limit` (`int`): Maximum number of items to return. Defaults to ``8``.

**Returns**

- `str`: The sources with site and date.

### Answer.to_data

```python
to_data() -> dict
```

Write the answer and its sources as a plain dictionary.

**Returns**

- `dict`: The fields by name.

## _ask_llm

```python
_ask_llm(llm, prompt: str, fmt: Optional[str]=None, temperature: float=0.2) -> Optional[str]
```

Ask the language model; None when it doesn't answer.

**Arguments**

- `llm`: Language-model client.
- `prompt` (`str`): Prompt sent to the language model.
- `fmt` (`Optional[str]`): The form of the answer, such as ``json``. Optional.
- `temperature` (`float`): How freely the model writes; low is stricter. Defaults to ``0.2``.

**Returns**

- `Optional[str]`: The finished text.

## AnswerEngine

```python
class AnswerEngine
```

Answer engine.

### AnswerEngine.__init__

```python
__init__(searcher: Searcher, fetch: Callable[[str], Optional[Page]], llm=None, research_dir: str='data/research', now: Callable[[], datetime]=datetime.now, workers: int=6)
```

Initialise the ``AnswerEngine``.

**Arguments**

- `searcher` (`Searcher`): Searches the web.
- `fetch` (`Callable[[str], Optional[Page]]`): Reads a page.
- `llm`: Language-model client. Optional.
- `research_dir` (`str`): Path of the research folder. Defaults to ``'data/research'``.
- `now` (`Callable[[], datetime]`): Current time (injectable for tests). Defaults to ``datetime.now``.
- `workers` (`int`): How many pages are read at once. Defaults to ``6``.

### AnswerEngine.plan

```python
plan(question: str, mode: str) -> list[str]
```

Think of searches that together answer a question.

**Arguments**

- `question` (`str`): The user's question.
- `mode` (`str`): Mode to run in.

**Returns**

- `list[str]`: Think of searches that together answer a question.

### AnswerEngine.gather

```python
gather(question: str, queries: list[str], mode: str, focus: str, timelimit, sites=None, extra_pages: Optional[list]=None, prefer: tuple=()) -> list[Source]
```

Search, read the best pages and keep their passages that fit the question.

**Arguments**

- `question` (`str`): The user's question.
- `queries` (`list[str]`): The searches to run.
- `mode` (`str`): Mode to run in.
- `focus` (`str`): What the answer should pay attention to.
- `timelimit`: How old results may be: ``d``, ``w``, ``m`` or ``y``.
- `sites`: Only these sites. Optional.
- `extra_pages` (`Optional[list]`): Pages that must be read as well. Optional.
- `prefer` (`tuple`): Sites to prefer. Defaults to ``()``.

**Returns**

- `list[Source]`: The entries, each a ``Source``.

### AnswerEngine._safe_fetch

```python
_safe_fetch(url: str) -> Optional[Page]
```

Read a page; None when that fails.

**Arguments**

- `url` (`str`): URL to fetch or open.

**Returns**

- `Optional[Page]`: A page.

### AnswerEngine._context

```python
_context(sources: list[Source]) -> str
```

Write the sources as the text that a language model gets.

**Arguments**

- `sources` (`list[Source]`): The sources.

**Returns**

- `str`: The sources as the text that a language model gets.

### AnswerEngine.write

```python
write(question: str, sources: list[Source], words: int, history: str='', style: str='') -> tuple[str, bool]
```

Write an answer from the sources, with a number after each statement.

**Arguments**

- `question` (`str`): The user's question.
- `sources` (`list[Source]`): The sources.
- `words` (`int`): Words to work on.
- `history` (`str`): Conversation or value history. Defaults to ``''``.
- `style` (`str`): How the text should sound. Defaults to ``''``.

**Returns**

- `tuple[str, bool]`: An answer from the sources.

### AnswerEngine.extractive

```python
extractive(question: str, sources: list[Source], k: int=4) -> str
```

Answer with direct quotes when no language model is there.

**Arguments**

- `question` (`str`): The user's question.
- `sources` (`list[Source]`): The sources.
- `k` (`int`): How many items to return. Defaults to ``4``.

**Returns**

- `str`: The finished text.

### AnswerEngine.verify

```python
verify(text: str, sources: list[Source]) -> tuple[str, dict]
```

Check whether the sources support each statement.

**Arguments**

- `text` (`str`): The text to work on.
- `sources` (`list[Source]`): The sources.

**Returns**

- `tuple[str, dict]`: What was found.

### AnswerEngine.ask

```python
ask(question: str, mode: str='quick', focus: Optional[str]=None, timelimit: Optional[str]=None, sites: Optional[list]=None, history: str='', extra_pages: Optional[list]=None, prior_sources: Optional[list]=None) -> Answer
```

Answer a question from the web, with sources.

Say, for example: "what's the real-world range of the Tata Nexon EV, with sources" or "who
is the current prime minister of India".

**Arguments**

- `question` (`str`): The user's question.
- `mode` (`str`): Mode to run in. Defaults to ``'quick'``.
- `focus` (`Optional[str]`): What the answer should pay attention to. Optional.
- `timelimit` (`Optional[str]`): How old results may be: ``d``, ``w``, ``m`` or ``y``.
  Optional.
- `sites` (`Optional[list]`): Only these sites. Optional.
- `history` (`str`): Conversation or value history. Defaults to ``''``.
- `extra_pages` (`Optional[list]`): Pages that must be read as well. Optional.
- `prior_sources` (`Optional[list]`): The sources of the earlier answer. Optional.

**Returns**

- `Answer`: The ``Answer``.

### AnswerEngine.fact_check

```python
fact_check(claim: str) -> Answer
```

Check a statement against sources that agree and that disagree.

Say, for example: "fact check: the Great Wall of China is visible from space".

**Arguments**

- `claim` (`str`): The statement to check.

**Returns**

- `Answer`: What was found.

### AnswerEngine.deep_research

```python
deep_research(question: str, progress: Optional[Callable[[str], None]]=None) -> Answer
```

Research a subject in several rounds and write a report.

Say, for example: "do deep research on solid-state batteries for EVs".

**Arguments**

- `question` (`str`): The user's question.
- `progress` (`Optional[Callable[[str], None]]`): Is told how far it is. Optional.

**Returns**

- `Answer`: The ``Answer``.
