# modules/hephaestus/mech/objects.py

[Source](../../../../../modules/hephaestus/mech/objects.py) · [Index](../../../README.md)

Hephaestus: calculate everything about an object Iris has identified in a photo.

From what Iris saw (part type, material guess, outline size, holes, gear teeth, markings) this builds a part
description, fills what it can from standards (ISO metric threads, deep-groove ball bearing sizes, standard gear
modules), and runs every calculation that applies:

* geometry: volume, surface area, mass and weight in the material, a CAD model (STL + OpenSCAD) of the simplified part
* strength: what it can carry (bolt preload and tightening torque; shaft torque and power; rod tension and buckling;
  plate/bracket bending as a cantilever; tube pressure; gear geometry and tooth strength)
* making it: 3D-print time, filament and cost; CNC stock, material removal, rough machining time and material cost;
  the usual process for that kind of part
* what was assumed, and how to correct it ("it's 6 mm thick", "it's 6061", "20 teeth") so the numbers are redone.

Every number says where its inputs came from (photo, you, markings, a standard, an assumption), because a photo can't
show thickness or alloy and sizes from a photo are approximate.

## material_from

```python
material_from(text: str) -> Optional[mats.Material]
```

Specific grade if named ('7075'), else the usual grade for a generic word ('aluminium' -> 6061-T6).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[mats.Material]`: Specific grade if named ('7075'), else the usual grade for a
  generic word ('aluminium' -> 6061-T6).

## _family

```python
_family(m: Optional[mats.Material]) -> str
```

Sort a material into a family such as steel or plastic.

**Arguments**

- `m` (`Optional[mats.Material]`): The material.

**Returns**

- `str`: The group it belongs to.

## ObjectSpec

```python
class ObjectSpec
```

Object spec record.

### ObjectSpec.set

```python
set(key: str, value: float, source: str) -> None
```

Set a size of the part, and note where it came from.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`float`): The value to work on.
- `source` (`str`): Where the data came from.

### ObjectSpec.d

```python
d(key: str) -> Optional[float]
```

One dimension of the object.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[float]`: One dimension of the object.

## spec_from_identification

```python
spec_from_identification(ident: dict) -> ObjectSpec
```

*ident* is Iris's Identification.to_dict().

**Arguments**

- `ident` (`dict`): *ident* is Iris's Identification.to_dict().

**Returns**

- `ObjectSpec`: The ``ObjectSpec``.

## _from_markings

```python
_from_markings(spec: ObjectSpec) -> None
```

Build an instance from markings.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

## apply_text

```python
apply_text(spec: ObjectSpec, text: str) -> list[str]
```

Corrections in plain words: '6 mm thick', 'it's 7075', '40 mm across', '20 teeth', 'M10', 'class 10.9'.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.
- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: Corrections in plain words: '6 mm thick', 'it's 7075', '40 mm across', '20
  teeth', 'M10', 'class 10.9'.

## _nearest

```python
_nearest(value: float, options) -> float
```

The option that is closest to a value.

**Arguments**

- `value` (`float`): The value to work on.
- `options`: Settings.

**Returns**

- `float`: The option that is closest to a value.

## _scad

```python
_scad(spec: ObjectSpec) -> Optional[str]
```

Write a simple part as an OpenSCAD script.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

**Returns**

- `Optional[str]`: A simple part as an OpenSCAD script. None when there is nothing to give.

## _module

```python
_module(spec: ObjectSpec) -> float
```

The standard module nearest to a measured gear.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

**Returns**

- `float`: The standard module nearest to a measured gear.

## solid

```python
solid(spec: ObjectSpec) -> tuple[Optional[np.ndarray], Optional[float], str]
```

(triangles for printing estimates, volume mm³, how it was modelled).

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

**Returns**

- `tuple[Optional[np.ndarray], Optional[float], str]`: (triangles for printing estimates, volume
  mm³, how it was modelled).

## _fmt

```python
_fmt(x: float, unit: str='', n: int=3) -> str
```

Write a value with its unit.

**Arguments**

- `x` (`float`): The value.
- `unit` (`str`): The unit. Defaults to ``''``.
- `n` (`int`): How many items to return. Defaults to ``3``.

**Returns**

- `str`: The formatted text.

## missing

```python
missing(spec: ObjectSpec) -> list[str]
```

Name what must still be known about an object before it can be calculated.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

**Returns**

- `list[str]`: What must still be known about an object before it can be calculated.

## analyse

```python
analyse(spec: ObjectSpec, out_dir: Optional[Path]=None, print_base: Optional[pr.PrintSettings]=None, costs: Optional[dict]=None) -> dict
```

Everything Hephaestus can work out about *spec*. Returns {'text', 'data', 'files', 'missing'}.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.
- `out_dir` (`Optional[Path]`): Path of the out folder. Optional.
- `print_base` (`Optional[pr.PrintSettings]`): The print settings to start from. Optional.
- `costs` (`Optional[dict]`): What material and machine time cost. Optional.

**Returns**

- `dict`: A dictionary with ``text``, ``data``, ``files`` and ``missing``.

## configure

```python
configure(out_dir: Optional[Path]=None, print_base: Optional[pr.PrintSettings]=None, costs: Optional[dict]=None) -> None
```

Set where results are saved and what printing costs.

**Arguments**

- `out_dir` (`Optional[Path]`): Path of the out folder. Optional.
- `print_base` (`Optional[pr.PrintSettings]`): The print settings to start from. Optional.
- `costs` (`Optional[dict]`): What material and machine time cost. Optional.

## remember

```python
remember(spec: ObjectSpec) -> None
```

Remember the object that is being talked about.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

## last

```python
last() -> Optional[ObjectSpec]
```

The object that was talked about last.

**Returns**

- `Optional[ObjectSpec]`: The object that was talked about last.

## _configure_from_file

```python
_configure_from_file(path: str='config/laptop_config.yaml') -> None
```

When Iris asks before Hephaestus has, use Hephaestus's engineering settings (printer, prices, output folder).

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``'config/laptop_config.yaml'``.

## run

```python
run(spec: ObjectSpec) -> dict
```

Work out everything that can be known about an object.

**Arguments**

- `spec` (`ObjectSpec`): What the part should look like.

**Returns**

- `dict`: A dictionary with the details.
