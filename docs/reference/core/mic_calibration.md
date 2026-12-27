# core/mic_calibration.py

[Source](../../../core/mic_calibration.py) · [Index](../README.md)

Per-device microphone calibration.

``barge_in.min_rms`` and the VAD aggressiveness settings used to be tuned by
hand ("raise this if Hestia interrupts herself, lower it if she misses you").
This module measures the device instead, in three short steps:

1. **Quiet** — record a few seconds of the room with nobody talking, which
   gives the ambient noise floor.
2. **Speech** — you say a sentence at normal volume, which gives the level a
   real interruption has to clear.
3. **Echo** (optional, when a TTS engine is supplied) — Hestia speaks a test
   phrase while the mic records, which measures how loudly her own voice
   bleeds back in on *this* speaker/mic pair. This is the number that matters
   for the self-interruption problem.

From those it recommends ``barge_in.min_rms``, ``barge_in.vad_aggressiveness``
and ``wake_word.sensitivity`` and saves them to ``data/mic_calibration.json``
together with the input device's name. ``main.py`` reads that file at startup
and uses the values for any setting you have NOT pinned in the config, so an
explicit config value always wins, and a calibration made on a different mic
(different device name) is ignored rather than misapplied.

Run it with ``python main.py --calibrate-mic`` (or
``python -m core.mic_calibration``).

The recommendation maths (``recommend_settings``) is pure and unit-tested; the
recording helpers are thin wrappers over sounddevice and take an injectable
recorder so the whole flow can be tested without a microphone.

## CalibrationResult

```python
class CalibrationResult
```

Calibration result record.

### CalibrationResult.suggested

```python
suggested() -> dict
```

The settings to put into the config.

**Returns**

- `dict`: A dictionary with ``min_rms``, ``vad_aggressiveness`` and ``wake_sensitivity``.

## frame_rms_values

```python
frame_rms_values(audio: np.ndarray, frame: int=FRAME) -> list[float]
```

Per-frame RMS of an int16-scale mono array.

**Arguments**

- `audio` (`np.ndarray`): Audio samples.
- `frame` (`int`): One frame of image or audio data. Defaults to ``FRAME``.

**Returns**

- `list[float]`: The entries, each a ``float``.

## _pct

```python
_pct(values: Sequence[float], q: float) -> float
```

Read a percentile, such as the loudness below which 95 % of the room noise lies.

**Arguments**

- `values` (`Sequence[float]`): The values.
- `q` (`float`): The search query.

**Returns**

- `float`: A percentile.

## _speech_active_p25

```python
_speech_active_p25(speech: Sequence[float], noise_p95: float) -> Optional[float]
```

25th percentile of the frames that are actually speech. The speech
recording includes pauses and tails, so frames near the noise floor are
excluded before taking the percentile.

**Arguments**

- `speech` (`Sequence[float]`): How loud it was while you spoke.
- `noise_p95` (`float`): How loud the room is when nobody speaks.

**Returns**

- `Optional[float]`: The number. None if ``len(active) < 3``.

## recommend_settings

```python
recommend_settings(noise_rms: Sequence[float], speech_rms: Optional[Sequence[float]]=None, echo_rms: Optional[Sequence[float]]=None, device: str='') -> CalibrationResult
```

Turn measured per-frame RMS lists into recommended settings.

*noise_rms* is required; *speech_rms* and *echo_rms* sharpen the answer
when available. Never raises on odd input — an empty noise list falls
back to defaults with a note.

**Arguments**

- `noise_rms` (`Sequence[float]`): *noise_rms* is required; *speech_rms* and *echo_rms* sharpen the answer
  when available.
- `speech_rms` (`Optional[Sequence[float]]`): *noise_rms* is required; *speech_rms* and *echo_rms* sharpen
  the answer when available. Optional.
- `echo_rms` (`Optional[Sequence[float]]`): *noise_rms* is required; *speech_rms* and *echo_rms* sharpen the
  answer when available. Optional.
- `device` (`str`): The microphone. Defaults to ``''``.

**Returns**

- `CalibrationResult`: The ``CalibrationResult``.

## current_input_device_name

```python
current_input_device_name() -> str
```

Name of the default input device, or "" if it can't be determined.

**Returns**

- `str`: Name of the default input device, or "" if it can't be determined.

## save_calibration

```python
save_calibration(result: CalibrationResult, path: str=DEFAULT_PATH) -> str
```

Save the measured microphone settings.

**Arguments**

- `result` (`CalibrationResult`): Result to inspect.
- `path` (`str`): Filesystem path to work on. Defaults to ``DEFAULT_PATH``.

**Returns**

- `str`: The text.

## load_calibration

```python
load_calibration(path: str=DEFAULT_PATH, device: Optional[str]=None) -> Optional[dict]
```

Load saved suggestions, or None if there's no usable calibration.

If *device* is given and the saved calibration was made on a different
(non-empty) device name, it is ignored — thresholds measured on a laptop
mic say nothing about a USB headset. Never raises.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``DEFAULT_PATH``.
- `device` (`Optional[str]`): The microphone. Optional.

**Returns**

- `Optional[dict]`: A dictionary with ``min_rms``, ``vad_aggressiveness`` and
  ``wake_sensitivity``.

## format_report

```python
format_report(result: CalibrationResult) -> str
```

Write the result of the microphone test.

**Arguments**

- `result` (`CalibrationResult`): Result to inspect.

**Returns**

- `str`: The formatted report.

## record_rms

```python
record_rms(seconds: float, samplerate: int=SAMPLERATE) -> list[float]
```

Record *seconds* from the default mic and return per-frame RMS.

**Arguments**

- `seconds` (`float`): How many seconds to record.
- `samplerate` (`int`): How many samples a second. Defaults to ``SAMPLERATE``.

**Returns**

- `list[float]`: The entries, each a ``float``.

## run_calibration

```python
run_calibration(tts=None, recorder: Recorder=record_rms, say: Callable[[str], None]=print, wait: Callable[[str], object]=input, quiet_seconds: float=3.0, speech_seconds: float=4.0, echo_seconds: float=4.0, echo_phrase: str='This is a short test of my voice, played through the speakers.', device: Optional[str]=None) -> CalibrationResult
```

Interactive three-step calibration. Returns the recommendation (not
saved — the caller decides). *recorder*, *say* and *wait* are injectable
so tests can drive it without hardware or a terminal.

**Arguments**

- `tts`: Turns text into speech. Optional.
- `recorder` (`Recorder`): *recorder*, *say* and *wait* are injectable so tests can drive it without
  hardware or a terminal. Defaults to ``record_rms``.
- `say` (`Callable[[str], None]`): *recorder*, *say* and *wait* are injectable so tests can drive it without
  hardware or a terminal. Defaults to ``print``.
- `wait` (`Callable[[str], object]`): *recorder*, *say* and *wait* are injectable so tests can drive it
  without hardware or a terminal. Defaults to ``input``.
- `quiet_seconds` (`float`): How long to listen to the quiet room. Defaults to ``3.0``.
- `speech_seconds` (`float`): How long to listen to you. Defaults to ``4.0``.
- `echo_seconds` (`float`): How long the echo test lasts, in seconds. Defaults to ``4.0``.
- `echo_phrase` (`str`): What Hestia says for the echo test.
- `device` (`Optional[str]`): The microphone. Optional.

**Returns**

- `CalibrationResult`: The recommendation.

## main

```python
main(argv: Optional[list]=None) -> int
```

Standalone entry point: ``python -m core.mic_calibration``.

**Arguments**

- `argv` (`Optional[list]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
