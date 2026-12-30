# core/voice_model.py

[Source](../../../core/voice_model.py) · [Index](../README.md)

Tells voices apart with a small neural network. It ships with Hestia (``voice_model.npz``, 2.5 MB) and runs on numpy alone, so nothing is
downloaded and no voice leaves this computer.

The network is the speaker encoder of Resemblyzer by Resemble AI (Apache License 2.0, github.com/resemble-ai/Resemblyzer): three LSTM
layers and one linear layer, after "Generalized End-to-End Loss for Speaker Verification" (Wan et al., 2018). Its weights are the original
ones, stored with half precision.

## _weights

```python
_weights() -> dict[str, np.ndarray]
```

The network's numbers.

**Returns**

- `dict[str, np.ndarray]`: By their names in the original model.

## _filters

```python
_filters() -> np.ndarray
```

Forty bands of pitch, narrow for low tones and wide for high ones (Slaney's scale).

**Returns**

- `np.ndarray`: One row for each band, over the 201 frequencies of a window.

## _bands

```python
_bands(x: np.ndarray) -> np.ndarray
```

How strong each band is over time.

**Arguments**

- `x` (`np.ndarray`): Sound at 16 kHz.

**Returns**

- `np.ndarray`: One row for each hundredth of a second.

## _speech

```python
_speech(x: np.ndarray) -> np.ndarray
```

The sound without its pauses.

**Arguments**

- `x` (`np.ndarray`): Sound at 16 kHz.

**Returns**

- `np.ndarray`: Only the parts with speech, with a little room around them.

## _run

```python
_run(mels: np.ndarray) -> np.ndarray
```

Send pieces through the network.

**Arguments**

- `mels` (`np.ndarray`): Pieces, times and bands.

**Returns**

- `np.ndarray`: 256 numbers for each piece, of length one.

## voiceprint

```python
voiceprint(audio: np.ndarray, rate: int=RATE) -> Optional[np.ndarray]
```

256 numbers that are alike for the same voice, whatever it says.

**Arguments**

- `audio` (`np.ndarray`): Sound, one channel, -1 to 1.
- `rate` (`int`): Its sample rate. Defaults to ``16000``.

**Returns**

- `Optional[np.ndarray]`: A vector of length one; None with too little speech.

## ready

```python
ready() -> bool
```

Whether the network is here.

**Returns**

- `bool`: True if so.
