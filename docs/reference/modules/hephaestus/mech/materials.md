# modules/hephaestus/mech/materials.py

[Source](../../../../../modules/hephaestus/mech/materials.py) · [Index](../../../README.md)

Engineering materials: typical room-temperature properties, lookup by name, and selection by requirement.

Values are typical handbook figures (MatWeb / ASM / supplier datasheets). They are good for first-pass design;
use your supplier's certified values for anything that matters. ``yield_`` is None for brittle materials.

## Material

```python
class Material
```

Material record.

### Material.G

```python
G() -> float
```

The shear modulus.

**Returns**

- `float`: The shear modulus.

## _m

```python
_m(key, name, cat, rho, E_gpa, nu, sy, su, alpha_u, k, cp, tmax, aliases='', note='')
```

Write a material of the table in basic units.

**Arguments**

- `key`: Lookup key.
- `name`: Name to use.
- `cat`: The group of the material, such as steel.
- `rho`: The density in kilograms per cubic metre.
- `E_gpa`: Young's modulus in GPa.
- `nu`: How much it gets thinner when stretched (Poisson's ratio).
- `sy`: The load at which it bends for good, in MPa.
- `su`: The load at which it breaks, in MPa.
- `alpha_u`: Thermal expansion in micrometres per metre and kelvin.
- `k`: How many items to return.
- `cp`: The heat it stores, in joules per kilogram and kelvin.
- `tmax`: The highest temperature at which it can be used, in degrees Celsius.
- `aliases` (`str`): Other names of the material. Defaults to ``''``.
- `note` (`str`): Note text. Defaults to ``''``.

**Returns**

- A material of the table in basic units.

## find

```python
find(text: str) -> Optional[Material]
```

The material named in *text*. A specific grade ('4140', '7075', 'ss316') beats a generic word ('steel'),
then the longer name wins.

**Arguments**

- `text` (`str`): The material named in *text*.

**Returns**

- `Optional[Material]`: The material named in *text*.

## get

```python
get(key: str) -> Optional[Material]
```

Find a material by one of its names.

**Arguments**

- `key` (`str`): Lookup key.

**Returns**

- `Optional[Material]`: A material by one of its names.

## describe

```python
describe(m: Material) -> str
```

Say the main values of a material.

**Arguments**

- `m` (`Material`): The material.

**Returns**

- `str`: The text.

## select

```python
select(text: str, top: int=5) -> tuple[list[Material], str]
```

'lightest metal with yield over 300 MPa', 'stiffest polymer', 'best strength to weight above 150 °C'.

**Arguments**

- `text` (`str`): The text to work on.
- `top` (`int`): How many to name. Defaults to ``5``.

**Returns**

- `tuple[list[Material], str]`: The values, in a fixed order: ``list[Material]``, ``str``.
