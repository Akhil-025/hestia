# modules/hephaestus/dynamics_skills.py

[Source](../../../../modules/hephaestus/dynamics_skills.py) · [Index](../../README.md)

Things that move: control loops and their tuning, simulation of differential equations, vibration measurements, linkages and
robot arms.

## named

```python
named(text: str, *names: str, default: Optional[float]=None, unit: bool=False) -> Optional[float]
```

A number that follows or precedes one of some words: "crank 30", "crank=30 mm", "30 mm crank".

**Arguments**

- `text` (`str`): The request.
- `*names` (`str`): Regular expressions for the words.
- `default` (`Optional[float]`): What to give when it isn't there. Optional.
- `unit` (`bool`): Whether the words are units, which stand right behind their number. Defaults to ``False``.

**Returns**

- `Optional[float]`: The number.

## transfer

```python
transfer(text: str) -> tuple[np.ndarray, np.ndarray]
```

A transfer function in s as two polynomials, highest power first.

**Arguments**

- `text` (`str`): Such as ``10/(s^2+2s+10)``.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: Numerator and denominator.

**Raises**

- `ValueError`: When it is something else.

## _delay

```python
_delay(t: float) -> tuple[np.ndarray, np.ndarray]
```

A dead time as a ratio of polynomials (Padé, third order).

**Arguments**

- `t` (`float`): Seconds.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: Numerator and denominator.

## _span

```python
_span(den: np.ndarray) -> float
```

How long to look at a system.

**Arguments**

- `den` (`np.ndarray`): Its denominator.

**Returns**

- `float`: Seconds.

## step

```python
step(num: np.ndarray, den: np.ndarray, until: float, n: int=1200) -> tuple[np.ndarray, np.ndarray]
```

Its answer to a step.

**Arguments**

- `num` (`np.ndarray`): Numerator.
- `den` (`np.ndarray`): Denominator.
- `until` (`float`): Seconds.
- `n` (`int`): Points. Defaults to 1200.

**Returns**

- `tuple[np.ndarray, np.ndarray]`: Time and output.

## shape

```python
shape(t: np.ndarray, y: np.ndarray, final: float) -> dict[str, float]
```

Rise, overshoot and settling of a step answer.

**Arguments**

- `t` (`np.ndarray`): Time.
- `y` (`np.ndarray`): Output.
- `final` (`float`): Where it ends.

**Returns**

- `dict[str, float]`: ``rise``, ``overshoot`` in percent and ``settle``.

## margins

```python
margins(num: np.ndarray, den: np.ndarray) -> dict[str, float]
```

How far an open loop is from oscillating.

**Arguments**

- `num` (`np.ndarray`): Numerator.
- `den` (`np.ndarray`): Denominator.

**Returns**

- `dict[str, float]`: ``gain`` in dB, ``phase`` in degrees, ``at`` in rad/s and ``peak``, the largest sensitivity.

## tune

```python
tune(num: np.ndarray, den: np.ndarray, kind: str='pid') -> dict[str, Any]
```

Controller gains with the smallest time-weighted error that still keep a safe distance from oscillation.

**Arguments**

- `num` (`np.ndarray`): Numerator of the plant, dead time included.
- `den` (`np.ndarray`): Denominator.
- `kind` (`str`): ``pi`` or ``pid``. Defaults to ``'pid'``.

**Returns**

- `dict[str, Any]`: ``kp``, ``ki``, ``kd``, ``tf``, and ``open`` and ``closed`` loops.

**Raises**

- `ValueError`: When no gains hold it.

## control

```python
control(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Behaviour of a transfer function, or controller gains for it, with a picture.

Say, for example: "tune a pid for 1/(s^2+3s+2)".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``g`` is the function, ``k`` the controller.

**Returns**

- `tuple[str, dict]`: The numbers and the picture.

**Raises**

- `ValueError`: When there is no transfer function.

## simulate

```python
simulate(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Differential equations in time: your own, a mass on a spring, a pendulum.

Say, for example: "simulate x'' = -4x - 0.5x' from x=1 for 20 s".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "simulate x'' = -4x - 0.5x' from x=1 for 20 s".
- `m` (`dict`): The equations.

**Returns**

- `tuple[str, dict]`: Extremes, frequency and the picture.

**Raises**

- `ValueError`: When something is missing or it runs away.

## bearing_tones

```python
bearing_tones(n: int, d: float, pitch: float, angle: float, rpm: float) -> dict[str, float]
```

The frequencies at which damage of a rolling bearing knocks.

**Arguments**

- `n` (`int`): Balls or rollers.
- `d` (`float`): Their diameter.
- `pitch` (`float`): The circle through their centres.
- `angle` (`float`): Contact angle in degrees.
- `rpm` (`float`): Speed of the shaft.

**Returns**

- `dict[str, float]`: Hertz for ``outer ring``, ``inner ring``, ``ball`` (it hits both rings in each of its turns) and ``cage``.

## _tones

```python
_tones(text: str, rpm: Optional[float]) -> Optional[dict[str, float]]
```

The bearing's frequencies if a request says enough.

**Arguments**

- `text` (`str`): The request.
- `rpm` (`Optional[float]`): The speed.

**Returns**

- `Optional[dict[str, float]]`: Hertz, or None.

## vibration

```python
vibration(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What a vibration measurement says about a machine, or at which frequencies a damaged bearing would knock.

Say, for example: "analyse the vibration in run.csv at 1500 rpm".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request, with the speed in rpm if you know it.
- `m` (`dict`): ``f`` is a file, ``b`` a bearing.

**Returns**

- `tuple[str, dict]`: Peaks, severity and what they point to.

**Raises**

- `ValueError`: When the file has no usable signal.

## linkage

```python
linkage(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

How a four-bar linkage or a slider-crank moves, with a moving picture.

Say, for example: "four bar ground 100 crank 30 coupler 90 rocker 70".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "four bar ground 100 crank 30 coupler 90 rocker 70".
- `m` (`dict`): The lengths.

**Returns**

- `tuple[str, dict]`: Type, range, transmission angle, picture.

**Raises**

- `ValueError`: When lengths are missing or don't close.

## robot_arm

```python
robot_arm(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Joint angles that bring a two-link arm to a point, and the torque its motors need.

Say, for example: "robot arm 300 and 250 mm to reach 400, 100 with 1 kg".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "robot arm 300 and 250 mm to reach 400, 100 with 1 kg".
- `m` (`dict`): The numbers.

**Returns**

- `tuple[str, dict]`: Both solutions and the holding torque.

**Raises**

- `ValueError`: When the point is out of reach or numbers are missing.
