# modules/hephaestus/bench_skills.py

[Source](../../../../modules/hephaestus/bench_skills.py) · [Index](../../README.md)

The workbench: circuits, resistors, gear trains, drawings of parts, the 3D printer and boards on the serial port.

## si

```python
si(text: str) -> float
```

A value as electronics people write it.

**Arguments**

- `text` (`str`): "4.7k", "4k7", "100n", "10uF", "2.2MΩ".

**Returns**

- `float`: The number.

**Raises**

- `ValueError`: When it is none.

## eng

```python
eng(x: float, unit: str) -> str
```

A value with a fitting prefix.

**Arguments**

- `x` (`float`): The value.
- `unit` (`str`): Its unit.

**Returns**

- `str`: Such as "4.7 kΩ".

## solve_circuit

```python
solve_circuit(parts: list[tuple[str, str, str, float]], w: float=0.0) -> tuple[dict[str, complex], dict[str, complex]]
```

Modified nodal analysis of resistors, capacitors, coils and sources.

**Arguments**

- `parts` (`list[tuple[str, str, str, float]]`): Name, two nodes, value. The first letter of the name is its kind.
- `w` (`float`): Angular frequency; 0 for direct current. Defaults to 0.

**Returns**

- `tuple[dict[str, complex], dict[str, complex]]`: Voltage of each node and current through each part, from its first node to its second.

**Raises**

- `ValueError`: When it has no single answer.

## circuit

```python
circuit(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Voltages, currents and power in a circuit, direct or alternating.

Say, for example: "solve the circuit: V1 a 0 12; R1 a b 1k; R2 b 0 2k".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "solve the circuit: V1 a 0 12; R1 a b 1k; R2 b 0 2k".
- `m` (`dict`): ``c`` is the list of parts.

**Returns**

- `tuple[str, dict]`: Every node and part.

**Raises**

- `ValueError`: When a line can't be read.

## resistor

```python
resistor(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Colour bands to a value and back, and the closest standard resistors.

Say, for example: "colour code of 4.7k".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` are colours, ``v`` or ``n`` a value.

**Returns**

- `tuple[str, dict]`: The other form.

**Raises**

- `ValueError`: When the bands make no value.

## gear_train

```python
gear_train(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Tooth numbers that make a ratio, in one to three stages, or a planetary set.

Say, for example: "gear train for ratio 12.5".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "gear train for ratio 12.5".
- `m` (`dict`): ``r`` is the ratio.

**Returns**

- `tuple[str, dict]`: The best sets.

**Raises**

- `ValueError`: When no set reaches it.

## edges

```python
edges(tris: np.ndarray, look: np.ndarray, sharp: float=25.0) -> tuple[np.ndarray, np.ndarray]
```

The lines of a body seen from one side: sharp edges and outlines, each visible or hidden.

**Arguments**

- `tris` (`np.ndarray`): Triangles, n × 3 × 3.
- `look` (`np.ndarray`): Direction from the body to the eye.
- `sharp` (`float`): Smallest angle between two faces that counts as an edge, in degrees. Defaults to 25.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: Lines as m × 2 × 3, and whether each can be seen.

## drawing

```python
drawing(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A sheet with front, top and side view in first-angle projection, a view from the corner, and the overall sizes.

Say, for example: "make a drawing of bracket.stl".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "make a drawing of bracket.stl".
- `m` (`dict`): ``f`` names the part.

**Returns**

- `tuple[str, dict]`: The PDF and SVG.

**Raises**

- `ValueError`: When the part is too fine or can't be read.

## printer

```python
printer(engine: Any, text: str, m: dict) -> Any
```

State of a 3D printer in your network with Klipper (Moonraker) or OctoPrint; pausing and cancelling after a yes.

Say, for example: "how is my 3d print doing".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``do`` is something to change.

**Returns**

- `Any`: How far it is.

**Raises**

- `ValueError`: When no printer is set up or it doesn't answer.

## serial_port

```python
serial_port(engine: Any, text: str, m: dict) -> Any
```

Boards on USB: list them, record what they say into a table, or send them a line after a yes.

Say, for example: "read the arduino COM3 at 115200 for 20 seconds".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "read the arduino COM3 at 115200 for 20 seconds".
- `m` (`dict`): ``p`` is the port, ``s`` what to send.

**Returns**

- `Any`: The ports, or what came.

**Raises**

- `ValueError`: When there is no board or it is silent.
