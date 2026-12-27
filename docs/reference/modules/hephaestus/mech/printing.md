# modules/hephaestus/mech/printing.py

[Source](../../../../../modules/hephaestus/mech/printing.py) · [Index](../../../README.md)

3D printing: filament guide and choice by requirement, print estimate straight from an STL (layer-by-layer slice:
filament, weight, cost, time, supports, bed fit, adhesion risk), G-code analysis (time, filament, layers, temperatures,
bounds, problems), and slicing through PrusaSlicer / SuperSlicer when one is installed.

## Filament

```python
class Filament
```

Filament record.

## filament

```python
filament(text: str) -> Optional[Filament]
```

Find the filament that a text names.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[Filament]`: The filament that a text names. None when there is nothing to give.

## describe_filament

```python
describe_filament(f: Filament) -> str
```

Say how a filament is printed and what it is good for.

**Arguments**

- `f` (`Filament`): Open file handle.

**Returns**

- `str`: The text.

## recommend

```python
recommend(text: str) -> str
```

Suggest filaments for what a part must stand.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

## PrintSettings

```python
class PrintSettings
```

Print settings record.

## settings_from_text

```python
settings_from_text(text: str, base: Optional[PrintSettings]=None) -> PrintSettings
```

Read print settings such as layer height and infill from words.

**Arguments**

- `text` (`str`): The text to work on.
- `base` (`Optional[PrintSettings]`): The settings to start from. Optional.

**Returns**

- `PrintSettings`: The ``PrintSettings``.

## estimate

```python
estimate(tris: np.ndarray, s: PrintSettings, fil: Optional[Filament]=None) -> dict
```

Estimate time, material and cost of a print.

**Arguments**

- `tris` (`np.ndarray`): The triangles of the shape.
- `s` (`PrintSettings`): The print settings.
- `fil` (`Optional[Filament]`): The filament to use; a usual one when left out.

**Returns**

- `dict`: The computed value.

## fmt_time

```python
fmt_time(seconds: float) -> str
```

Write how long a print takes.

**Arguments**

- `seconds` (`float`): Duration in seconds.

**Returns**

- `str`: The formatted time.

## analyse_gcode

```python
analyse_gcode(path, bed: Optional[tuple]=None) -> dict
```

Read a G-code file: time, filament, size and mistakes.

**Arguments**

- `path`: Filesystem path to work on.
- `bed` (`Optional[tuple]`): The size of the print bed in millimetres. Optional.

**Returns**

- `dict`: A dictionary; the first of its keys are ``lines``, ``extruded_mm``, ``filament_m``,
  ``print_mm``, ``travel_mm``, ``time_s``, ``time_from``, ``layers``, ``hotend`` and
  ``bed``.

**Raises**

- `ValueError`: If ``lines == 0 or extruded <= 0``.

## slicer_command

```python
slicer_command(exe: str, model: Path, out: Path, s: PrintSettings, fil: Optional[Filament], profile: Optional[str]) -> list[str]
```

Build the command that slices a model.

**Arguments**

- `exe` (`str`): The program to start.
- `model` (`Path`): Name of the model to use.
- `out` (`Path`): Where to write the output.
- `s` (`PrintSettings`): The print settings.
- `fil` (`Optional[Filament]`): The filament to use; a usual one when left out.
- `profile` (`Optional[str]`): The settings file of the slicing program.

**Returns**

- `list[str]`: The command that slices a model.
