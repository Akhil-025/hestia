# modules/hephaestus/mech/calcs_mech.py

[Source](../../../../../modules/hephaestus/mech/calcs_mech.py) · [Index](../../../README.md)

Strength of materials and machine elements. Standard closed-form results (Roark, Shigley, Budynas):
beams, axial members, shafts, columns, pressure vessels, combined stress, fatigue, bolts, press fits, thermal stress,
springs, spur gears, rolling bearings, fillet welds.

## section

```python
section(ctx: Ctx, need_c: bool=True) -> dict
```

Second moment I, extreme fibre c, area A, shear factor, polar J (round only) and a label.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).
- `need_c` (`bool`): Whether the distance to the outer fibre is needed. Defaults to ``True``.

**Returns**

- `dict`: Second moment I, extreme fibre c, area A, shear factor, polar J (round only) and a
  label.

**Raises**

- `MissingInput`: With the message "the cross-section (e.g. '50x100 mm', 'Ø40 mm round',
  '60x60x4 mm box' or 'I = 8e6 mm4')".
- `ValueError`: If ``2 * tw >= min(b, h)``.

## _round

```python
_round(D, di, label)
```

The section values of a round bar or tube.

**Arguments**

- `D`: The inner width in metres.
- `di`: The inner width in millimetres.
- `label`: Label text.

**Returns**

- A dictionary with ``I``, ``c``, ``A``, ``shear``, ``J``, ``label``, ``D`` and ``di``.

## _E

```python
_E(ctx)
```

Take the stiffness from the request or the material; ask when neither is there.

**Arguments**

- `ctx`: Conversation context (recent turns, user details and similar).

**Returns**

- Response dict with the reply text under ``response``.

## _fos

```python
_fos(ctx, stress, note='yield')
```

Say how far a stress is from the yield strength.

**Arguments**

- `ctx`: Conversation context (recent turns, user details and similar).
- `stress`: The load on the material in MPa.
- `note` (`str`): Note text. Defaults to ``'yield'``.

**Returns**

- The sentence.

## _beam

```python
_beam(ctx: Ctx) -> dict
```

Work out stress and deflection of a beam.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``P is None and w is None``.

## _axial

```python
_axial(ctx: Ctx) -> dict
```

Work out stress and elongation of a pulled or pressed bar.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not A``.

## _shaft

```python
_shaft(ctx: Ctx) -> dict
```

Work out the stress and twist of a shaft, or the diameter it needs.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: Unless ``p.get('Pw') and p.get('n')``.

## _column

```python
_column(ctx: Ctx) -> dict
```

Work out the load at which a column buckles.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

## _vessel

```python
_vessel(ctx: Ctx) -> dict
```

Work out the stresses of a pressure vessel, or the wall it needs.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``D is None``.

## _vonmises

```python
_vonmises(ctx: Ctx) -> dict
```

Combine stresses in several directions into one that can be compared.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not any((sx, sy_, sz, txy, tyz, tzx))``.

## _fatigue

```python
_fatigue(ctx: Ctx) -> dict
```

Work out the safety against fatigue.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``ctx.material and ctx.material.category != 'metal'``.

## parse_metric

```python
parse_metric(text: str)
```

Read a metric thread such as ``M8x1.25``.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- The parsed metric.

## _bolt

```python
_bolt(ctx: Ctx) -> dict
```

Work out preload, torque and safety of a bolt.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not parsed``.

## _mat_near

```python
_mat_near(text: str, word: str)
```

Find the material that is named before a word such as "shaft".

**Arguments**

- `text` (`str`): The text to work on.
- `word` (`str`): The word to work on.

**Returns**

- The material that is named before a word such as "shaft".

## _pressfit

```python
_pressfit(ctx: Ctx) -> dict
```

Work out pressure, stresses and holding torque of a press fit.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``ms is None or mh is None``.

## _thermal

```python
_thermal(ctx: Ctx) -> dict
```

Work out expansion and stress from heat.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``alpha is None``.

## _spring

```python
_spring(ctx: Ctx) -> dict
```

Work out rate, stress and travel of a coil spring.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not N``.

## lewis_y

```python
lewis_y(z: float) -> float
```

The shape factor of a gear tooth.

**Arguments**

- `z` (`float`): How many teeth.

**Returns**

- `float`: The shape factor of a gear tooth.

## _gear

```python
_gear(ctx: Ctx) -> dict
```

Work out the bending stress of a gear tooth.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not zs``.

## _bearing

```python
_bearing(ctx: Ctx) -> dict
```

Work out the life of a bearing, or the rating it needs.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``not (Lh and n)``.

## _weld

```python
_weld(ctx: Ctx) -> dict
```

Work out the stress of a fillet weld.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.
