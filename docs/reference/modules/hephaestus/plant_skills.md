# modules/hephaestus/plant_skills.py

[Source](../../../../modules/hephaestus/plant_skills.py) · [Index](../../README.md)

Advanced power cycles with real fluids: organic Rankine cycles on a stream of waste heat, supercritical CO2 cycles (recuperated and with
recompression), and a gas turbine whose exhaust drives both. The free pressures, splits and temperatures are chosen for the most work,
and no heat exchanger is allowed to bring its streams closer than the pinch, also not in the middle.

## closest

```python
closest(hot: Callable[[float], float], cold: Callable[[float], float], points: int=15) -> float
```

The smallest temperature difference along a counter-flow heat exchanger.

**Arguments**

- `hot` (`Callable[[float], float]`): Temperature of the hot stream at a share of the heat, from its cold end (0) to its hot end (1).
- `cold` (`Callable[[float], float]`): The same for the cold stream.
- `points` (`int`): How many places to look at. Defaults to ``15``.

**Returns**

- `float`: Kelvin.

## _find

```python
_find(f: Callable[[float], float], lo: float, hi: float, n: int=13, rounds: int=3) -> tuple[float, float]
```

The place of a function's highest value, by looking at a row of points and then closer around the best.

**Arguments**

- `f` (`Callable[[float], float]`): The function; it may jump and may be minus infinity.
- `lo` (`float`): From here.
- `hi` (`float`): To here.
- `n` (`int`): Points in a row. Defaults to ``13``.
- `rounds` (`int`): How often to look closer. Defaults to ``3``.

**Returns**

- `tuple[float, float]`: The place and the value.

## orc_at

```python
orc_at(fluid: str, t_evap: float, t_cond: float, et: float=0.8, ep: float=0.7, t_in: Optional[float]=None) -> dict
```

One organic Rankine cycle, per kilogram of its fluid.

**Arguments**

- `fluid` (`str`): CoolProp's name.
- `t_evap` (`float`): Boiling temperature in kelvin.
- `t_cond` (`float`): Condensing temperature in kelvin.
- `et` (`float`): Efficiency of the turbine. Defaults to ``0.8``.
- `ep` (`float`): Efficiency of the pump. Defaults to ``0.7``.
- `t_in` (`Optional[float]`): Temperature before the turbine; as little above boiling as keeps the turbine dry when left out. Optional.

**Returns**

- `dict`: ``efficiency``, ``net``, ``h2`` to ``h4`` (J/kg), ``hf`` (boiling liquid), ``t2``, ``t3``, ``t4``, ``p_hi``, ``p_lo``, ``quality``.

**Raises**

- `ValueError`: When the fluid can't do that.

## orc_on

```python
orc_on(fluid: str, source: str, t_hot: float, t_cond: float, pinch: float=8.0, et: float=0.8, ep: float=0.7, coldest: float=0.0) -> Optional[dict]
```

The boiling temperature that gets the most work out of one kilogram a second of a hot stream.

**Arguments**

- `fluid` (`str`): CoolProp's name of the cycle's fluid.
- `source` (`str`): ``Water`` (kept under pressure) or ``Air``.
- `t_hot` (`float`): Its temperature in kelvin.
- `t_cond` (`float`): Condensing temperature in kelvin.
- `pinch` (`float`): The closest the streams may come, in kelvin. Defaults to ``8.0``.
- `et` (`float`): Efficiency of the turbine. Defaults to ``0.8``.
- `ep` (`float`): Efficiency of the pump. Defaults to ``0.7``.
- `coldest` (`float`): The stream may not leave colder than this, in kelvin. Defaults to ``0.0``.

**Returns**

- `Optional[dict]`: As ``orc_at``, with ``t_evap``, ``flow`` (kg of fluid per kg of the stream), ``work`` and ``heat`` (J per kg of the stream), ``t_out`` and ``use`` (share of the exergy that became work); None when nothing works.

## orc

```python
orc(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The best organic Rankine cycle for a stream of waste heat, with ten fluids compared or one that you name.

Say, for example: "orc for a 120 C heat source condensing at 35 C".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "orc for a 120 C heat source condensing at 35 C".
- `m` (`dict`): ``w`` holds the numbers.

**Returns**

- `tuple[str, dict]`: The cycle.

**Raises**

- `ValueError`: When a value is missing or no fluid fits.

## co2_cycle

```python
co2_cycle(t3: float, hi: float, lo: float, t1: float, split: float=1.0, et: float=0.9, ec: float=0.89, pinch: float=5.0) -> Optional[dict]
```

A supercritical CO2 cycle, per kilogram through the turbine.

**Arguments**

- `t3` (`float`): Turbine inlet in kelvin.
- `hi` (`float`): High pressure in pascal.
- `lo` (`float`): Low pressure in pascal.
- `t1` (`float`): Compressor inlet in kelvin.
- `split` (`float`): Share that goes through the cooler; 1 is the plain recuperated cycle, less is recompression. Defaults to ``1.0``.
- `et` (`float`): Efficiency of the turbine. Defaults to ``0.9``.
- `ec` (`float`): Efficiency of the compressors. Defaults to ``0.89``.
- `pinch` (`float`): The closest the streams may come in a recuperator, in kelvin. Defaults to ``5.0``.

**Returns**

- `Optional[dict]`: ``efficiency``, ``net``, ``heat``, ``cooler`` (J/kg), ``t2``, ``t4`` (after the turbine), ``t5`` (into the heater), ``t8`` (into the cooler), ``back`` (share of the turbine's work that compresses), ``gap`` (smallest difference); None when it can't be built.

## best_co2

```python
best_co2(t3: float, hi: float, t1: float=305.15, recompress: bool=True, **more: float) -> Optional[dict]
```

The low pressure, and with recompression the split, that give the highest efficiency.

**Arguments**

- `t3` (`float`): Turbine inlet in kelvin.
- `hi` (`float`): High pressure in pascal.
- `t1` (`float`): Compressor inlet in kelvin. Defaults to ``305.15``.
- `recompress` (`bool`): Whether to split the flow. Defaults to ``True``.
- `**more` (`float`): ``et``, ``ec`` and ``pinch``. Optional.

**Returns**

- `Optional[dict]`: As ``co2_cycle``, or None.

## sco2

```python
sco2(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The best supercritical CO2 cycle for a turbine inlet, plain and with recompression.

Say, for example: "sco2 brayton cycle 200 bar 700 C".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "sco2 brayton cycle 200 bar 700 C".
- `m` (`dict`): ``w`` holds the numbers.

**Returns**

- `tuple[str, dict]`: Both cycles.

**Raises**

- `ValueError`: When a value is missing or nothing works.

## below

```python
below(t_gas: float, hi: float, t_cold: float, pinch: float=15.0, fine: bool=True) -> Optional[dict]
```

The CO2 cycle that gets the most work out of exhaust gas; what it leaves is for another.

**Arguments**

- `t_gas` (`float`): Kelvin.
- `hi` (`float`): High pressure in pascal.
- `t_cold` (`float`): Compressor inlet in kelvin.
- `pinch` (`float`): Kelvin between gas and CO2. Defaults to ``15.0``.
- `fine` (`bool`): Look at many choices, or quickly at a few. Defaults to ``True``.

**Returns**

- `Optional[dict]`: As ``co2_cycle``, with ``flow``, ``work`` (J per kg of gas), ``t3`` and ``t_out``; None when nothing works.

## combined

```python
combined(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A gas turbine with a CO2 cycle on its exhaust and an organic Rankine cycle on what that leaves, tuned together.

Say, for example: "optimise a combined brayton sco2 orc cycle at 1200 C".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "optimise a combined brayton sco2 orc cycle at 1200 C pressure ratio 14".
- `m` (`dict`): Nothing more.

**Returns**

- `tuple[str, dict]`: The plant.

**Raises**

- `ValueError`: When it can't run.
