# scripts/build_reference.py

[Source](../../../scripts/build_reference.py) · [Index](../README.md)

Write the code reference under ``docs/reference/`` from the docstrings, without running any of the code.

    python scripts/build_reference.py           # rewrite it
    python scripts/build_reference.py --check   # exit 1 if it is out of date

There is one page for each Python file, in the same folders, an index (``docs/reference/README.md``), and ``docs/reference/search.html``,
which finds any function by its name or by what it does. Open that file in a browser; it needs no internet and no server.
It also writes ``docs/MODULES.md``, which introduces every module: the text in ``docs/modules.yaml``, and the facts in each ``manifest.yaml``.
Run this after changing a docstring or a function's arguments.

## Entry

```python
class Entry
```

One class or function.

## Page

```python
class Page
```

One Python file.

### Page.target

```python
target() -> str
```

Where the page goes, below ``docs/reference``.

**Returns**

- `str`: Such as ``core/alexa.md``.

### Page.summary

```python
summary() -> str
```

What the file is for, in one sentence.

**Returns**

- `str`: The first sentence of its description that isn't its own name.

## signature

```python
signature(node: Function) -> str
```

Write a function's name with its arguments and what it returns.

**Arguments**

- `node` (`Function`): The function.

**Returns**

- `str`: One line, such as ``plural(n: int, one: str) -> str``.

## entries

```python
entries(body: Sequence[ast.stmt]) -> list[Entry]
```

Collect the classes and functions of a file or class. Functions inside functions are explained in the code only.

**Arguments**

- `body` (`Sequence[ast.stmt]`): The statements.

**Returns**

- `list[Entry]`: In the order of the file.

## pages

```python
pages(root: Path=ROOT) -> Iterator[Page]
```

Read every file of Hestia.

**Arguments**

- `root` (`Path`): The project's folder. Defaults to ``ROOT``.

**Yields**

- `Page`: One page for each file with anything in it.

## doc_lines

```python
doc_lines(doc: str) -> list[str]
```

Turn a Google-style docstring into Markdown.

**Arguments**

- `doc` (`str`): The docstring.

**Returns**

- `list[str]`: The text, and a list for arguments, results and errors.

## page_text

```python
page_text(page: Page) -> str
```

Write the page of one file.

**Arguments**

- `page` (`Page`): What was read from it.

**Returns**

- `str`: Markdown.

## index_text

```python
index_text(all_pages: Sequence[Page]) -> str
```

Write the index.

**Arguments**

- `all_pages` (`Sequence[Page]`): Every page.

**Returns**

- `str`: Markdown.

## search_text

```python
search_text(all_pages: Sequence[Page]) -> str
```

Write the page that finds functions.

**Arguments**

- `all_pages` (`Sequence[Page]`): Every page.

**Returns**

- `str`: HTML that needs nothing else.

## guide_text

```python
guide_text(all_pages: Sequence[Page], root: Path=ROOT) -> str
```

Write the page that introduces the modules.

**Arguments**

- `all_pages` (`Sequence[Page]`): Every page, for what each file is for.
- `root` (`Path`): The project's folder. Defaults to ``ROOT``.

**Returns**

- `str`: Markdown.

## render

```python
render(root: Path=ROOT) -> dict[str, str]
```

Write everything, in memory.

**Arguments**

- `root` (`Path`): The project's folder. Defaults to ``ROOT``.

**Returns**

- `dict[str, str]`: The text of each file by its place below ``docs/reference``.

## stale

```python
stale(files: dict[str, str], out: Path=OUT) -> list[str]
```

Name what doesn't match the code.

**Arguments**

- `files` (`dict[str, str]`): How the files should be.
- `out` (`Path`): Where they are. Defaults to ``OUT``.

**Returns**

- `list[str]`: Missing, outdated and superfluous files.

## main

```python
main(argv: Optional[Sequence[str]]=None) -> int
```

Rewrite or check the reference.

**Arguments**

- `argv` (`Optional[Sequence[str]]`): Command-line arguments; those of the program when left out.

**Returns**

- `int`: The exit code: 0 when all went well, 1 when ``--check`` finds something outdated.
