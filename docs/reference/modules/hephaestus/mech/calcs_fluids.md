# modules/hephaestus/mech/calcs_fluids.py

[Source](../../../../../modules/hephaestus/mech/calcs_fluids.py) · [Index](../../../README.md)

Fluids, heat transfer and CFD set-up: Reynolds number, pipe pressure drop (Darcy-Weisbach / Colebrook), first-cell
height for a target y+, turbulence inlet values (k, epsilon, omega, nut), CFL time step, drag, convection
coefficients, Mach number.

## fluid

```python
fluid(ctx: Ctx)
```

Find the fluid that the request names, with its properties.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- The fluid that the request names.

## colebrook

```python
colebrook(Re: float, rel: float) -> float
```

Work out the friction factor of a pipe; laminar flow has a simple formula.

**Arguments**

- `Re` (`float`): How turbulent the flow is (the Reynolds number).
- `rel` (`float`): How rough the pipe is against its width.

**Returns**

- `float`: The friction factor of a pipe.

## regime

```python
regime(Re: float, external: bool=False) -> str
```

Name the flow laminar, transitional or turbulent.

**Arguments**

- `Re` (`float`): How turbulent the flow is (the Reynolds number).
- `external` (`bool`): Whether the flow goes around a body, not through a pipe. Defaults to
  ``False``.

**Returns**

- `str`: The flow laminar.

## _velocity

```python
_velocity(ctx: Ctx, D)
```

Take the velocity from the request, or from flow rate and diameter.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).
- `D`: The inner width in metres.

**Returns**

- The velocity from the request. None if ``p.get('mdot') and D``.

**Raises**

- `MissingInput`: With the message "the velocity or the flow rate".

## _reynolds

```python
_reynolds(ctx: Ctx) -> dict
```

Work out the Reynolds number.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``D is None``.

## _pipe

```python
_pipe(ctx: Ctx) -> dict
```

Work out the pressure loss and pumping power of a pipe.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

## _yplus

```python
_yplus(ctx: Ctx) -> dict
```

Work out how thick the first cell of a mesh at a wall must be.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``L is None``.

## _turb

```python
_turb(ctx: Ctx) -> dict
```

Work out the turbulence values for the inlet of a simulation.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``ell is None``.

## _cfl

```python
_cfl(ctx: Ctx) -> dict
```

Work out the time step or the Courant number of a simulation.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

## _drag

```python
_drag(ctx: Ctx) -> dict
```

Work out the drag and the power against it.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``A is None``.

## _htc

```python
_htc(ctx: Ctx) -> dict
```

Work out the heat transfer in a pipe.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

## _conduction

```python
_conduction(ctx: Ctx) -> dict
```

Work out the heat flow through a wall.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.

**Raises**

- `MissingInput`: If ``k is None``.

## _mach

```python
_mach(ctx: Ctx) -> dict
```

Work out the Mach number and the temperature at the stagnation point.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: A dictionary with ``text`` and ``data``.
