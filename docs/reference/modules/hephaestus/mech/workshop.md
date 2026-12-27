# modules/hephaestus/mech/workshop.py

[Source](../../../../../modules/hephaestus/mech/workshop.py) · [Index](../../../README.md)

The workshop: turns a Hestia request into an engineering result. One method per intent; each returns
``{"response", "data", "confidence"}`` (plus ``needs_clarification`` when it asks a question).

Files: a path in the request ("check ~/cad/bracket.stl", quoted paths with spaces, OpenFOAM's log.simpleFoam), else
the last file of that kind used in this session ("now slice it"). Relative names are looked for in the configured
engineering folders. When ``engineering.roots`` (or Hephaestus' ``repo_roots``) is set, only files inside them are read.
Outputs are written next to the input (or to ``engineering.output_dir``) and never overwrite an existing file.

## _ok

```python
_ok(text: str, data: Optional[dict]=None, confidence: float=0.9) -> dict
```

Build a normal answer.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.9``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _ask

```python
_ask(text: str, data: Optional[dict]=None) -> dict
```

Build a question back to you.

**Arguments**

- `text` (`str`): The text to work on.
- `data` (`Optional[dict]`): Input data. Optional.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _jsonable

```python
_jsonable(x)
```

Turn arrays and the like into values that JSON can hold.

**Arguments**

- `x`: The value.

**Returns**

- The simple value.

## Workshop

```python
class Workshop
```

The engineering workshop: calculations, models, meshes, simulations and prints.

### Workshop.__init__

```python
__init__(config: Optional[dict]=None, repo_roots: Optional[list[str]]=None)
```

Initialise the ``Workshop``.

**Arguments**

- `config` (`Optional[dict]`): Configuration mapping. Optional.
- `repo_roots` (`Optional[list[str]]`): The folders with your designs. Optional.

### Workshop._allowed

```python
_allowed(p: Path) -> bool
```

Whether a file lies in a folder that may be read.

**Arguments**

- `p` (`Path`): The file.

**Returns**

- `bool`: True if a file lies in a folder that may be read, otherwise False.

### Workshop.find_file

```python
find_file(entities: dict, raw: str, kinds: tuple) -> tuple[Optional[Path], Optional[str]]
```

Find the file that a request means, or the last one used.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.
- `kinds` (`tuple`): Which kinds to include.

**Returns**

- `tuple[Optional[Path], Optional[str]]`: The file that a request means.

### Workshop._out_path

```python
_out_path(near: Optional[Path], name: str) -> Path
```

Choose a free place for a new file, next to the original where possible.

**Arguments**

- `near` (`Optional[Path]`): A file beside which the new one goes.
- `name` (`str`): Name to use.

**Returns**

- `Path`: A free place for a new file.

### Workshop.calc

```python
calc(entities: dict, raw: str, domain: Optional[str]=None) -> dict
```

Compute the result.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.
- `domain` (`Optional[str]`): The field, such as ``fluids``; None looks in all.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop._changed

```python
_changed(text: str) -> Optional[tuple[str, str]]
```

The last calculation with one value changed, for "what if it is 60 mm wide".

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[tuple[str, str]]`: The new request and what changed in words; None when this isn't such a question.

### Workshop._text

```python
_text(entities: dict, raw: str) -> str
```

Take your own words, as they are more complete than what was read out of them.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `str`: Your own words.

### Workshop._convert

```python
_convert(text: str) -> Optional[dict]
```

Convert a quantity; None when the text names none.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[dict]`: Response dict with the reply text under ``response``.

### Workshop.convert

```python
convert(entities: dict, raw: str) -> dict
```

Convert a quantity into another unit.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.material

```python
material(entities: dict, raw: str) -> dict
```

Answer requests about materials, also comparing two.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.fem

```python
fem(entities: dict, raw: str) -> dict
```

Solve a truss or frame that is described in words.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.cad_inspect

```python
cad_inspect(entities: dict, raw: str) -> dict
```

Check a CAD file.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop._mesh_report

```python
_mesh_report(path: Path, tris: np.ndarray, text: str, origin: str='') -> dict
```

Say how large, heavy and sound a model is.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `tris` (`np.ndarray`): The triangles of the shape.
- `text` (`str`): The text to work on.
- `origin` (`str`): Where the shape came from. Defaults to ``''``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop._step

```python
_step(path: Path, text: str) -> dict
```

Say what is in a STEP file.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `text` (`str`): The text to work on.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.cad_generate

```python
cad_generate(entities: dict, raw: str) -> dict
```

Make a simple part from words and save it.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.designs

```python
designs()
```

The design book (``designs.json`` in the output folder), opened on first use.

**Returns**

- `DesignBook`: The book.

### Workshop.design_history

```python
design_history(entities: dict, raw: str) -> dict
```

List a design's versions ("show the versions of the pump mount"), or every design.

**Arguments**

- `entities` (`dict`): ``design``. Optional.
- `raw` (`str`): The user's words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.design_compare

```python
design_compare(entities: dict, raw: str) -> dict
```

What changed between two versions of a design (the last two when none are named).

**Arguments**

- `entities` (`dict`): ``design``, ``from_version`` and ``to_version``. Optional.
- `raw` (`str`): The user's words ("compare v1 and v3 of the bracket").

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.design_revert

```python
design_revert(entities: dict, raw: str) -> dict
```

Go back to an earlier version: its OpenSCAD source is written out again as a new file.

**Arguments**

- `entities` (`dict`): ``design`` and ``version``. Optional.
- `raw` (`str`): The user's words ("go back to v2 of the pump mount").

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.mesh

```python
mesh(entities: dict, raw: str) -> dict
```

Mesh a part, estimate the elements, or judge the convergence of several meshes.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop._gmsh

```python
_gmsh(path: Path, size: float, text: str, _unused) -> dict
```

Mesh a part with Gmsh.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `size` (`float`): How large it is.
- `text` (`str`): The text to work on.
- `_unused`: Not used; there because every tool is called in the same way.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop._gci

```python
_gci(text: str) -> dict
```

Judge from results on three meshes how exact they are.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.cfd_check

```python
cfd_check(entities: dict, raw: str) -> dict
```

Read the log of a CFD run.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.print_part

```python
print_part(entities: dict, raw: str) -> dict
```

Estimate or slice a print.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.gcode

```python
gcode(entities: dict, raw: str) -> dict
```

Check a G-code file.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### Workshop.tools

```python
tools(entities: dict, raw: str) -> dict
```

Say which engineering programs are there and what they allow.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

## _gcode_text

```python
_gcode_text(g: dict, base: pr.PrintSettings) -> str
```

Say what a G-code file will do.

**Arguments**

- `g` (`dict`): What the print file holds.
- `base` (`pr.PrintSettings`): What to start from.

**Returns**

- `str`: The finished text.

## _scad_gear

```python
_scad_gear(m: float, z: int, width: float, bore: float, pa: float) -> str
```

Write a gear as an OpenSCAD script.

**Arguments**

- `m` (`float`): The size of the teeth (the module) in millimetres.
- `z` (`int`): How many teeth.
- `width` (`float`): The width of the gear in millimetres.
- `bore` (`float`): The width of the hole in millimetres.
- `pa` (`float`): The angle of the teeth in degrees.

**Returns**

- `str`: A gear as an OpenSCAD script.
