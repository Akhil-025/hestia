# modules/athena/scholar_skills.py

[Source](../../../../modules/athena/scholar_skills.py) · [Index](../../README.md)

For research: finds papers in open catalogues, checks that references are real and say what they should, tabulates what
several papers did, writes equations in LaTeX, and keeps a record of experiments that can be repeated.

## fetch

```python
fetch(url: str, kind: str='json') -> Any
```

Read from an open catalogue.

**Arguments**

- `url` (`str`): The address.
- `kind` (`str`): ``json`` or ``text``. Defaults to ``'json'``.

**Returns**

- `Any`: The document; None when it doesn't exist.

**Raises**

- `ValueError`: When the catalogue can't be reached.

## _crossref

```python
_crossref(w: dict) -> dict
```

A Crossref record in common form.

**Arguments**

- `w` (`dict`): The record.

**Returns**

- `dict`: ``title``, ``authors``, ``year``, ``venue``, ``doi``, ``cited``, ``abstract``, ``retracted``.

## _openalex

```python
_openalex(w: dict) -> dict
```

An OpenAlex record in common form.

**Arguments**

- `w` (`dict`): The record.

**Returns**

- `dict`: As ``_crossref``.

## _semantic

```python
_semantic(w: dict) -> dict
```

A Semantic Scholar record in common form.

**Arguments**

- `w` (`dict`): The record.

**Returns**

- `dict`: As ``_crossref``.

## _arxiv

```python
_arxiv(raw: str) -> list[dict]
```

arXiv's answer in common form.

**Arguments**

- `raw` (`str`): The Atom feed.

**Returns**

- `list[dict]`: As ``_crossref``.

## _alike

```python
_alike(a: str, b: str) -> float
```

How alike two titles are.

**Arguments**

- `a` (`str`): One.
- `b` (`str`): The other.

**Returns**

- `float`: 0 to 1.

## find

```python
find(q: str, n: int=10, since: int=0) -> tuple[list[dict], list[str]]
```

Search four open catalogues at once and join their answers.

**Arguments**

- `q` (`str`): What for.
- `n` (`int`): How many papers. Defaults to ``10``.
- `since` (`int`): The earliest year. Defaults to ``0``.

**Returns**

- `tuple[list[dict], list[str]]`: The papers, most relevant first, and the catalogues that didn't answer.

## cite

```python
cite(r: dict) -> str
```

A paper on one line.

**Arguments**

- `r` (`dict`): From ``find``.

**Returns**

- `str`: The line.

## find_papers

```python
find_papers(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Papers from OpenAlex, Crossref, Semantic Scholar and arXiv.

Say, for example: "find scientific papers on membrane degradation since 2022".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` and ``y``.

**Returns**

- `tuple[str, dict]`: Papers from OpenAlex, Crossref, Semantic Scholar and arXiv.

**Raises**

- `ValueError`: When no catalogue answers.

## references

```python
references(text: str) -> list[dict]
```

The references in a text or .bib file.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[dict]`: ``raw``, ``doi``, ``title``, ``year``, ``author``.

## verify

```python
verify(ref: dict) -> dict
```

Whether a reference exists and is written down right.

**Arguments**

- `ref` (`dict`): From ``references``.

**Returns**

- `dict`: ``state`` (``ok``, ``differs``, ``missing``, ``retracted``, ``unsure``), ``why`` and ``record``.

## check_references

```python
check_references(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Check that references exist and are written down right.

Say, for example: "check the references in thesis.docx".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request with a file (.bib, .txt, .docx, .pdf, .tex) or the references themselves.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: What is wrong.

**Raises**

- `ValueError`: When there are none.

## literature_matrix

```python
literature_matrix(at: Any, text: str, m: dict) -> tuple[str, dict]
```

What each paper of your library did, under which conditions, what came out and what it left out, as a spreadsheet.

Say, for example: "make a literature matrix on humidification".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``q``, a topic.

**Returns**

- `tuple[str, dict]`: The file. Every cell is a sentence from the paper with its page.

**Raises**

- `ValueError`: With an empty library.

## equation

```python
equation(at: Any, text: str, m: dict) -> tuple[str, dict]
```

An equation in LaTeX or MathML; Word takes both when pasted into an equation field.

Say, for example: "write the equation E = m*c^2 in latex".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``e`` and ``k``.

**Returns**

- `tuple[str, dict]`: The code.

## log_experiment

```python
log_experiment(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Write down an experiment so that it can be repeated: settings, files with fingerprints, and the software used.

Say, for example: "log experiment: polarization test with temperature=70, data in run3.csv".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request with a name, settings such as "current=0.6" and files.
- `m` (`dict`): ``what``.

**Returns**

- `tuple[str, dict]`: Its number.

## experiment_result

```python
experiment_result(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Add an outcome to an experiment.

Say, for example: "result of experiment 4: 0.62 V at 0.6 A/cm2".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` and ``r``.

**Returns**

- `tuple[str, dict]`: A confirmation.

**Raises**

- `ValueError`: When there is no such experiment.

## experiments

```python
experiments(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Your experiments, or one of them with a check that its files are unchanged.

Say, for example: "list my experiments".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``n``.

**Returns**

- `tuple[str, dict]`: The list or the record.

**Raises**

- `ValueError`: When there is none.

## venues

```python
venues(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Journals and conferences that publish most on a topic.

Say, for example: "where can i publish a paper on fuel cell cooling".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``q``.

**Returns**

- `tuple[str, dict]`: Journals and conferences that publish most on a topic.

**Raises**

- `ValueError`: When the catalogue finds none.

## finding_add

```python
finding_add(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep a finding with its source, and say which ones it agrees or clashes with.

Say, for example: "add finding: humidity raises power density from Rao 2019".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` and ``s``.

**Returns**

- `tuple[str, dict]`: A confirmation.

## findings

```python
findings(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Your saved findings.

Say, for example: "show my findings on humidity".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request.
- `m` (`dict`): ``q``.

**Returns**

- `tuple[str, dict]`: The findings with sources.
