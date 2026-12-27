# core/part_observation.py

[Source](../../../core/part_observation.py) · [Index](../README.md)

The typed hand-off from Iris (what is in the photo) to Hephaestus (what it can
do). Iris fills it in from its identification; Hephaestus turns it into an
engineering spec. Iris never estimates strength or cost, and Hephaestus never
looks at pixels.

Dimensions are in millimetres. ``uncertainty_mm`` is the likely error of the
measured sizes (half a pixel at the photo's scale, or None when unscaled).

## PartObservation

```python
class PartObservation
```

One part seen in one photo.

### PartObservation.from_identification

```python
from_identification(ident: dict) -> 'PartObservation'
```

Build an observation from Iris's identification dict.

**Arguments**

- `ident` (`dict`): ``Identification.to_dict()`` output.

**Returns**

- `PartObservation`: The observation.

### PartObservation.from_dict

```python
from_dict(d: dict) -> 'PartObservation'
```

Rebuild an observation from :meth:`to_dict` output, ignoring unknown keys.

**Arguments**

- `d` (`dict`): The dict.

**Returns**

- `PartObservation`: The observation.

### PartObservation.to_dict

```python
to_dict() -> dict
```

Return the observation as plain data.

**Returns**

- `dict`: All fields.

### PartObservation.to_identification

```python
to_identification() -> dict
```

Return the identification-shaped dict Hephaestus's spec builder reads.

**Returns**

- `dict`: Keys as in Iris's ``Identification.to_dict()``.

### PartObservation.summary

```python
summary() -> dict[str, Any]
```

Return the few fields an event payload carries.

**Returns**

- `dict[str, Any]`: ``object``, ``part_type``, ``photo`` and ``confidence``.
