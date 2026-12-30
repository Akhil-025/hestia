# modules/hephaestus/mech/designs.py

[Source](../../../../../modules/hephaestus/mech/designs.py) · [Index](../../../README.md)

Design versions. Every part Hephaestus generates is kept as a numbered
version of a named design ("pump mount", or the kind of part when you don't
name it): what you asked for, the description, the files and the volume.
You can list a design's versions, compare two (which numbers changed, and by
how much the volume moved), and go back to an earlier one, which writes its
OpenSCAD source out again as a new file so nothing is overwritten.

Kept in ``designs.json`` in the engineering output folder.

## design_name

```python
design_name(text: str, part: str) -> str
```

The design a request belongs to: "for the pump mount" names it; otherwise the kind of part.

**Arguments**

- `text` (`str`): The request.
- `part` (`str`): The generated part's name (``bracket_40x40x30``).

**Returns**

- `str`: The design name, lower case.

## numbers

```python
numbers(version: dict) -> dict[str, float]
```

The named numbers in a version's OpenSCAD source (``t=4; a=40`` and ``d=``/``h=`` arguments).

**Arguments**

- `version` (`dict`): A stored version.

**Returns**

- `dict[str, float]`: Name to value; repeated names are numbered (``d``, ``d2`` ...).

## DesignBook

```python
class DesignBook
```

All designs and their versions, as JSON.

### DesignBook.__init__

```python
__init__(path: str | Path) -> None
```

Open the book.

**Arguments**

- `path` (`str | Path`): The JSON file.

### DesignBook._save

```python
_save() -> None
```

Write the book to disk.

### DesignBook.add

```python
add(design: str, request: str, desc: str, files: list[str], scad: str, volume_mm3: Optional[float]=None) -> int
```

Record a new version of *design*.

**Arguments**

- `design` (`str`): Design name.
- `request` (`str`): What you asked for.
- `desc` (`str`): The description Hephaestus gave.
- `files` (`list[str]`): Files written.
- `scad` (`str`): The OpenSCAD source.
- `volume_mm3` (`Optional[float]`): Volume, when known. Optional.

**Returns**

- `int`: The version number.

### DesignBook.names

```python
names() -> list[str]
```

Return the design names, most recently changed first.

**Returns**

- `list[str]`: The design names.

### DesignBook.versions

```python
versions(design: str) -> list[dict]
```

Return a design's versions, oldest first.

**Arguments**

- `design` (`str`): Design name.

**Returns**

- `list[dict]`: A design's versions.

### DesignBook.find

```python
find(words: str) -> Optional[str]
```

The design a phrase names ("the pump mount" -> ``pump mount``), or the most recent when none is named.

**Arguments**

- `words` (`str`): What you said.

**Returns**

- `Optional[str]`: The design name, or None when there are none.

### DesignBook.unknown

```python
unknown(words: str) -> str
```

What to say when ``find`` gives None.

**Arguments**

- `words` (`str`): What you said.

**Returns**

- `str`: A sentence.

## compare

```python
compare(a: dict, b: dict) -> list[str]
```

What changed between two versions.

**Arguments**

- `a` (`dict`): The earlier version.
- `b` (`dict`): The later version.

**Returns**

- `list[str]`: One line per changed number, the two descriptions when they differ, and the volume change.
