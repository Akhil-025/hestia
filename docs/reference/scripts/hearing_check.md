# scripts/hearing_check.py

[Source](../../../scripts/hearing_check.py) · [Index](../README.md)

Finds the speech model that understands YOUR voice best on this computer. You read twelve sentences aloud once; each model then listens to
the same recordings, and the table shows how many words it got right and how long it took. The recordings stay in data/hearing_check.

    python scripts/hearing_check.py                 record (the first time), then compare
    python scripts/hearing_check.py --apply         also change stt.model_size when another model is clearly better
    python scripts/hearing_check.py --mend          read only those sentences again that weren't recorded well
    python scripts/hearing_check.py --again         record anew
    python scripts/hearing_check.py --undo          put the earlier model back
    python scripts/hearing_check.py --delete        delete the recordings

## words

```python
words(text: str) -> list[str]
```

The words by their sound, so that "subah" and "subha" count as the same.

**Arguments**

- `text` (`str`): A sentence.

**Returns**

- `list[str]`: One key for each word.

## wrong

```python
wrong(meant: str, heard: str) -> int
```

How many words are missing, extra or different.

**Arguments**

- `meant` (`str`): What was to be read.
- `heard` (`str`): What was understood.

**Returns**

- `int`: The number.

## best

```python
best(rows: list[dict], now: str) -> tuple[str, str]
```

Which model to use.

**Arguments**

- `rows` (`list[dict]`): The measurements.
- `now` (`str`): The present model.

**Returns**

- `tuple[str, str]`: The model and the reason.

## _save

```python
_save(path: Path, audio: np.ndarray) -> None
```

Write a recording.

**Arguments**

- `path` (`Path`): Where to.
- `audio` (`np.ndarray`): The samples.

## _load

```python
_load(path: Path) -> np.ndarray
```

Read a recording.

**Arguments**

- `path` (`Path`): The file.

**Returns**

- `np.ndarray`: The samples.

## _ear

```python
_ear(cfg: dict, model: str) -> Any
```

Hestia's own speech recognition with one model.

**Arguments**

- `cfg` (`dict`): The ``stt`` settings.
- `model` (`str`): The model.

**Returns**

- `Any`: The ``HestiaSTT``.

## record

```python
record(cfg: dict, which: list[int]) -> bool
```

Let you read the sentences.

**Arguments**

- `cfg` (`dict`): The ``stt`` settings.
- `which` (`list[int]`): The numbers of the sentences.

**Returns**

- `bool`: False when the microphone gives nothing.

## measure

```python
measure(cfg: dict, model: str, which: list[int]) -> Optional[dict]
```

Let one model listen to every recording.

**Arguments**

- `cfg` (`dict`): The ``stt`` settings.
- `model` (`str`): The model.
- `which` (`list[int]`): The numbers of the sentences.

**Returns**

- `Optional[dict]`: Wrong words, seconds for the middle sentence, and what it heard; None when it can't run.

## unusable

```python
unusable(rows: list[dict], which: list[int]) -> list[int]
```

The recordings that don't hold their sentence: no model got even a third of its words.

**Arguments**

- `rows` (`list[dict]`): The measurements.
- `which` (`list[int]`): The numbers of the sentences.

**Returns**

- `list[int]`: Their numbers.

## _set

```python
_set(path: Path, model: str) -> None
```

Write the model into the settings.

**Arguments**

- `path` (`Path`): The settings file.
- `model` (`str`): The model.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

The command line.

**Arguments**

- `argv` (`Optional[list[str]]`): The arguments. Optional.

**Returns**

- `int`: 0 when it worked.
