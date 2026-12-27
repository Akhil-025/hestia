# modules/hephaestus/mech/calcs_fuelcell.py

[Source](../../../../../modules/hephaestus/mech/calcs_fuelcell.py) · [Index](../../../README.md)

PEM fuel cell calculators: the cell voltage at a current density, and the hydrogen, air, water and heat of a stack.

The flows follow from Faraday's law and are exact for the current given. The voltage comes from the usual lumped model
(reversible voltage minus activation, ohmic and concentration loss) with typical parameters, which are printed with the
answer; fit them to your own polarization curve before you rely on it.

## _find

```python
_find(text: str, *patterns: str) -> Optional[float]
```

The first number one of the patterns catches.

**Arguments**

- `text` (`str`): The request.
- `*patterns` (`str`): Each with ``#`` where the number stands.

**Returns**

- `Optional[float]`: The number.

## _density

```python
_density(text: str) -> Optional[float]
```

The current density in A/cm2.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `Optional[float]`: The current density in A/cm2. None if ``not m``.

## _cell_voltage

```python
_cell_voltage(i: float, t: float, p_h2: float, p_air: float, alpha: float, i0: float, r: float, lim: float) -> dict[str, float]
```

The lumped polarization model.

**Arguments**

- `i` (`float`): Current density in A/cm2.
- `t` (`float`): Temperature in K.
- `p_h2` (`float`): Hydrogen pressure in atm.
- `p_air` (`float`): Air pressure in atm.
- `alpha` (`float`): Charge transfer coefficient.
- `i0` (`float`): Exchange current density in A/cm2.
- `r` (`float`): Area resistance in ohm cm2.
- `lim` (`float`): Limiting current density in A/cm2.

**Returns**

- `dict[str, float]`: The reversible voltage, the three losses and the cell voltage.

## _voltage

```python
_voltage(ctx: Ctx) -> dict
```

Cell voltage, efficiency and power density at a current density.

**Arguments**

- `ctx` (`Ctx`): The request.

**Returns**

- `dict`: ``text`` and ``data``.

**Raises**

- `MissingInput`: Without a current density.
- `ValueError`: At or above the limiting current.

## _flows

```python
_flows(ctx: Ctx) -> dict
```

What a stack takes in and gives off at a power and cell voltage.

**Arguments**

- `ctx` (`Ctx`): The request.

**Returns**

- `dict`: ``text`` and ``data``.

**Raises**

- `MissingInput`: Without the power or the voltage.
- `ValueError`: When the voltage isn't one of a single cell.
