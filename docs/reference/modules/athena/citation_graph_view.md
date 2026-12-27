# modules/athena/citation_graph_view.py

[Source](../../../../modules/athena/citation_graph_view.py) · [Index](../../README.md)

Draws a citation graph. Three outputs, none needing a library:

* **HTML** - one self-contained file: inline SVG, inline CSS, inline JS. No CDN,
  no network, so it opens offline from the exports folder and inside the web
  UI's frame. Arrows run from the citing paper to the cited one; node size is
  how often a paper is cited by your other documents; colour is its subject.
  Hover or click a paper to see what it cites and what cites it, click an arrow
  to see the reference entry that produced it, search by title or author, and
  switch between a force layout and a by-year timeline.
* **DOT** - Graphviz source, for anyone who wants to lay it out themselves.
* **JSON** - the graph itself (what ``GET /api/athena/citation-graph`` returns).

The layout is a pure function (``LAYOUT_JS``) kept apart from the DOM code so
it can be unit-tested under Node without a browser.

## _json_for_script

```python
_json_for_script(obj: Any) -> str
```

JSON that is safe inside <script>: no raw '<' (so no '</script>' or '<!--') and no U+2028/9.

**Arguments**

- `obj` (`Any`): The value to turn into something simple.

**Returns**

- `str`: JSON that is safe inside <script>: no raw '<' (so no '</script>' or '<!--') and no
  U+2028/9.

## render_html

```python
render_html(graph: dict, focus_id: Optional[str]=None) -> str
```

The interactive page. *graph* is ``CitationGraph.to_dict()``; *focus_id* a node id to open on.

**Arguments**

- `graph` (`dict`): *graph* is ``CitationGraph.to_dict()``; *focus_id* a node id to open on.
- `focus_id` (`Optional[str]`): *graph* is ``CitationGraph.to_dict()``; *focus_id* a node id to open on.
  Optional.

**Returns**

- `str`: The interactive page.

## _esc

```python
_esc(text: str) -> str
```

Make a text safe for HTML.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text safe for HTML.

## _dot_label

```python
_dot_label(text: str, width: int=34) -> str
```

Break a label into at most four lines for a graph.

**Arguments**

- `text` (`str`): The text to work on.
- `width` (`int`): How many characters a line has. Defaults to ``34``.

**Returns**

- `str`: The text.

## to_dot

```python
to_dot(graph: dict, include_isolated: bool=False) -> str
```

Graphviz source; an arrow runs from the citing paper to the cited one.

**Arguments**

- `graph` (`dict`): The graph to work on.
- `include_isolated` (`bool`): Whether to draw documents without any connection. Defaults to
  ``False``.

**Returns**

- `str`: Graphviz source; an arrow runs from the citing paper to the cited one.

## write_graph_files

```python
write_graph_files(graph: dict, out_dir: str, stem: str, date: str, formats: tuple[str, ...]=('html', 'json'), focus_id: Optional[str]=None) -> list[str]
```

Write the requested renderings to *out_dir*; returns the paths. Raises OSError if it cannot write.

**Arguments**

- `graph` (`dict`): The graph to work on.
- `out_dir` (`str`): The folder for the result.
- `stem` (`str`): The name without its ending.
- `date` (`str`): The date to use.
- `formats` (`tuple[str, ...]`): The kinds of file to write. Defaults to ``('html', 'json')``.
- `focus_id` (`Optional[str]`): Identifier of the focus. Optional.

**Returns**

- `list[str]`: The paths.
