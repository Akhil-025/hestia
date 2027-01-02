# modules/hephaestus/locus_skills.py

[Source](../../../../modules/hephaestus/locus_skills.py) · [Index](../../README.md)

Two drawings of control engineering: the root locus, with the gain at which a loop starts to swing, and the Nyquist plot.

## crossings

```python
crossings(num: np.ndarray, den: np.ndarray) -> list[tuple[float, float]]
```

The gains at which a pole of the closed loop stands on the imaginary axis.

**Arguments**

- `num` (`np.ndarray`): Numerator of the open loop, highest power first.
- `den` (`np.ndarray`): Denominator.

**Returns**

- `list[tuple[float, float]]`: Gain and frequency in rad/s, smallest gain first.

## stable_gains

```python
stable_gains(num: np.ndarray, den: np.ndarray) -> list[tuple[float, float]]
```

The ranges of positive gain for which the closed loop is stable.

**Arguments**

- `num` (`np.ndarray`): Numerator of the open loop.
- `den` (`np.ndarray`): Denominator.

**Returns**

- `list[tuple[float, float]]`: From and to; the end may be infinite.

## damped_gain

```python
damped_gain(num: np.ndarray, den: np.ndarray, zeta: float=0.707) -> Optional[float]
```

The largest gain at which every swinging pole still has some damping.

**Arguments**

- `num` (`np.ndarray`): Numerator of the open loop.
- `den` (`np.ndarray`): Denominator.
- `zeta` (`float`): The damping ratio. Defaults to ``0.707``.

**Returns**

- `Optional[float]`: The gain; None when there is none or no end.

## locus

```python
locus(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The root locus or the Nyquist plot of an open loop, and the gains for which the closed loop is stable.

Say, for example: "root locus of 1/(s(s+2)(s+4))".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): "root locus of 1/(s(s+2)(s+4))".
- `m` (`dict`): ``g`` is the open loop, ``a`` the drawing.

**Returns**

- `tuple[str, dict]`: The gains and the picture.

**Raises**

- `ValueError`: When there is no transfer function.
