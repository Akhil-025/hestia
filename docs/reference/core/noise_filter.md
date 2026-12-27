# core/noise_filter.py

[Source](../../../core/noise_filter.py) · [Index](../README.md)

Take steady noise, such as a fan, out of a recording before it is turned into text.

Needs the package noisereduce; without it the sound passes unchanged.

## NoiseFilter

```python
class NoiseFilter
```

Stationary noise reduction for int16 PCM audio normalized to float32 [-1.0, 1.0].
Uses noisereduce.reduce_noise with stationary=True.

### NoiseFilter.__init__

```python
__init__(enabled: bool=True)
```

Initialize the noise filter.

**Arguments**

- `enabled`: If False, filter() becomes a passthrough. Also a passthrough when noisereduce isn't installed.

### NoiseFilter.is_enabled

```python
is_enabled() -> bool
```

Read-only property indicating whether filtering is active.

**Returns**

- `bool`: True for yes, False for no.

### NoiseFilter.enable

```python
enable() -> None
```

Enable noise reduction (stays off if noisereduce isn't installed).

### NoiseFilter.disable

```python
disable() -> None
```

Disable noise reduction (passthrough mode).

### NoiseFilter.filter

```python
filter(audio: np.ndarray, sample_rate: int=16000) -> np.ndarray
```

Apply stationary noise reduction to the audio array.

**Arguments**

- `audio`: Input audio as float32 numpy array, values in [-1.0, 1.0].
- `sample_rate`: Sample rate in Hz (default 16000).

**Returns**

- Filtered audio (same shape and dtype). If disabled or on error,
- returns the original audio unchanged.

**Raises**

- No exceptions; errors are caught, logged to stderr, and original audio returned.
