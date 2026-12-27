# modules/hephaestus/mech/calcs_mfg.py

[Source](../../../../../modules/hephaestus/mech/calcs_mfg.py) · [Index](../../../README.md)

Manufacturing: cutting speeds and feeds (milling, drilling, turning) with power, threads (tap drills, clearance and
counterbore holes), ISO 286 limits and fits, tolerance stack-ups, sheet-metal bend allowance, surface roughness,
GD&T (symbols, true position and bonus tolerance), injection-moulding clamp force and cooling time.

## workpiece

```python
workpiece(text: str)
```

Find the kind of material that is being machined.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- The kind of material that is being machined. None when there is nothing to give.

## _feeds

```python
_feeds(ctx: Ctx) -> dict
```

Work out spindle speed, feed and power for a cut.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``D is None``.

## _threads

```python
_threads(ctx: Ctx) -> dict
```

Give drill size and details of a thread.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not parsed``.

## _idx

```python
_idx(size_mm)
```

Find the size range of the ISO tables.

**Arguments**

- `size_mm`: The size in millimetres.

**Returns**

- The size range of the ISO tables.

**Raises**

- `ValueError`: With the message "ISO 286 tables here cover up to 500 mm".

## tol_shaft

```python
tol_shaft(letter, grade, size)
```

The upper and lower limit of a shaft.

**Arguments**

- `letter`: The letter of the fit, such as the H in H7.
- `grade`: The tolerance grade, such as 7 in H7.
- `size`: How large it is.

**Returns**

- The upper and lower limit of a shaft.

**Raises**

- `ValueError`: If ``letter in FD_RS``.

## tol_hole

```python
tol_hole(letter, grade, size)
```

The upper and lower limit of a hole.

**Arguments**

- `letter`: The letter of the fit, such as the H in H7.
- `grade`: The tolerance grade, such as 7 in H7.
- `size`: How large it is.

**Returns**

- The upper and lower limit of a hole.

**Raises**

- `ValueError`: When nothing above fits.

## _fits

```python
_fits(ctx: Ctx) -> dict
```

Work out a fit such as ``H7/g6``: limits, play or interference.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``size is None``.
- `ValueError`: If ``grade not in IT``.

## _stack

```python
_stack(ctx: Ctx) -> dict
```

Add up a chain of tolerances, at worst and by probability.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``len(items) < 2``.

## _sheet

```python
_sheet(ctx: Ctx) -> dict
```

Work out bend allowance and flat length of sheet metal.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

## _roughness

```python
_roughness(ctx: Ctx) -> dict
```

Explain a surface roughness and how it is made.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not uin``.
- `ValueError`: If ``not row``.

## _gdt

```python
_gdt(ctx: Ctx) -> dict
```

Explain symbols of geometric tolerances, and work out a true position.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

## _moulding

```python
_moulding(ctx: Ctx) -> dict
```

Give wall thickness, draft and cooling time for moulded parts.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``key is None``.
