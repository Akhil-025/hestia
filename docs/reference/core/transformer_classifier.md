# core/transformer_classifier.py

[Source](../../../core/transformer_classifier.py) · [Index](../README.md)

A fine-tuned distilbert-sized intent classifier.

Training happens in ``scripts/finetune_classifier.py``, never inside Hestia: a
fine-tune takes minutes to an hour, wants a GPU (an RTX 4050 is plenty; the
script also runs on CPU, slowly) and downloads a base model. Hestia only LOADS
what the script saved:

    <model_dir>/labels.json     classes, thresholds, base model, scores
    <model_dir>/config.json, model.safetensors, tokenizer files   (transformers)

``torch`` and ``transformers`` are imported only when a model is trained or
loaded, so nothing else in Hestia needs them. Like the other backends it
classifies the INTENT only and declines via ``intent_classifier.decide``.

Honest expectation: with ~800 examples across ~230 intents, many with a single
example, a fine-tuned transformer is not guaranteed to beat the TF-IDF model.
That is what the promotion gate in the script is for: it keeps the fine-tune
out unless it measurably wins on the held-out golden prompts.

## TransformerIntentClassifier

```python
class TransformerIntentClassifier
```

Wraps a ``scorer`` (texts -> logits) and the class list that goes with it.

### TransformerIntentClassifier.__init__

```python
__init__(scorer: Scorer, classes: Sequence[str], thresholds: Optional[tuple[float, float]]=None, stats: Optional[TrainStats]=None) -> None
```

Initialise the ``TransformerIntentClassifier``.

**Arguments**

- `scorer` (`Scorer`): Wraps a ``scorer`` (texts -> logits) and the class list that goes with it.
- `classes` (`Sequence[str]`): The intents that can be told apart.
- `thresholds` (`Optional[tuple[float, float]]`): From which certainty to answer, and from
  which to ask back. Optional.
- `stats` (`Optional[TrainStats]`): The figures. Optional.

### TransformerIntentClassifier.trained

```python
trained() -> bool
```

Whether a trained model is loaded.

**Returns**

- `bool`: True if a trained model is loaded, otherwise False.

### TransformerIntentClassifier.classes

```python
classes() -> list[str]
```

The intents the model knows.

**Returns**

- `list[str]`: The intents the model knows.

### TransformerIntentClassifier.default_thresholds

```python
default_thresholds() -> tuple[float, float]
```

The limits below which a guess isn't trusted, measured where possible.

**Returns**

- `tuple[float, float]`: The limits below which a guess isn't trusted, measured where
  possible.

### TransformerIntentClassifier.predict

```python
predict(text: str, k: int=3) -> list[tuple[str, float]]
```

Name the most likely intents of a sentence.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many items to return. Defaults to ``3``.

**Returns**

- `list[tuple[str, float]]`: The most likely intents of a sentence.

**Raises**

- `ValueError`: If ``logits.shape[0] != len(self._classes)``.

### TransformerIntentClassifier.classify

```python
classify(text: str, min_prob: Optional[float]=None, min_margin: Optional[float]=None) -> Optional[Prediction]
```

Name the intent of a sentence, unless the model isn't sure enough.

**Arguments**

- `text` (`str`): The text to work on.
- `min_prob` (`Optional[float]`): How sure the best guess must be, from 0 to 1; the measured
  limit when left out.
- `min_margin` (`Optional[float]`): How far the best guess must lead the second; the measured
  limit when left out.

**Returns**

- `Optional[Prediction]`: The intent of a sentence.

### TransformerIntentClassifier.load

```python
load(model_dir: 'str | Path', device: str='cpu', scorer: Optional[Scorer]=None, **_ignored) -> 'TransformerIntentClassifier'
```

Raises on a missing/odd directory or when torch/transformers are not
installed (the service catches and reports).

**Arguments**

- `model_dir` (`'str | Path'`): Path of the model folder.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `scorer` (`Optional[Scorer]`): Judges a sentence; for tests. Optional.
- `**_ignored`: Anything else; not used.

**Returns**

- `'TransformerIntentClassifier'`: What was read.

**Raises**

- `ValueError`: If ``meta.get('version') != LABELS_VERSION``.

## write_labels

```python
write_labels(model_dir: 'str | Path', classes: Sequence[str], thresholds: Optional[tuple[float, float]], base_model: str, stats: TrainStats, extra: Optional[dict]=None) -> None
```

Save the intents and limits next to a trained model.

**Arguments**

- `model_dir` (`'str | Path'`): Path of the model folder.
- `classes` (`Sequence[str]`): The intents that can be told apart.
- `thresholds` (`Optional[tuple[float, float]]`): From which certainty to answer, and from which
  to ask back.
- `base_model` (`str`): The language model to train further.
- `stats` (`TrainStats`): The figures.
- `extra` (`Optional[dict]`): Anything else to keep with it. Optional.

## resolve_device

```python
resolve_device(requested: str='auto') -> str
```

Choose where the model runs, and complain when the wanted graphics card isn't there.

**Arguments**

- `requested` (`str`): The device you asked for. Defaults to ``'auto'``.

**Returns**

- `str`: The text.

**Raises**

- `RuntimeError`: If ``requested.startswith('cuda') and (not torch.cuda.is_available())``.

## load_torch_scorer

```python
load_torch_scorer(model_dir: 'str | Path', device: str='cpu', max_length: int=MAX_LENGTH) -> Scorer
```

Load a trained model and return a function that rates requests.

**Arguments**

- `model_dir` (`'str | Path'`): Path of the model folder.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `max_length` (`int`): Maximum length. Defaults to ``MAX_LENGTH``.

**Returns**

- `Scorer`: The function that rates requests.

## train_transformer

```python
train_transformer(train: Sequence[Example], val: Sequence[Example], out_dir: 'str | Path', base_model: str=DEFAULT_BASE_MODEL, epochs: int=15, batch_size: int=16, lr: float=5e-05, head_lr: float=0.001, device: str='auto', seed: int=0, log: Callable[[str], None]=print) -> dict
```

Fine-tune *base_model* on *train*, keep the epoch that did best on *val*,
and save model + tokenizer into *out_dir* (the caller writes ``labels.json``
after calibrating thresholds on *val*).

The classification head starts random with ~230 outputs, so it gets its own,
larger learning rate. Per-example weights scale the loss, so hand labels
count for more and augmented variants for less. Plain PyTorch, no Trainer.

Returns ``{"classes", "best_val_accuracy", "epochs_run", "device", "seconds"}``.
NOT covered by automated tests (needs torch and a model download); the first
real run is the test, which is why the script gates what it keeps.

**Arguments**

- `train` (`Sequence[Example]`): The examples to learn from.
- `val` (`Sequence[Example]`): The examples to test with.
- `out_dir` (`'str | Path'`): Path of the out folder.
- `base_model` (`str`): The language model to train further. Defaults to ``DEFAULT_BASE_MODEL``.
- `epochs` (`int`): How many times the examples are gone through. Defaults to ``15``.
- `batch_size` (`int`): How many examples are learned from at once. Defaults to ``16``.
- `lr` (`float`): How fast the model learns. Defaults to ``5e-05``.
- `head_lr` (`float`): How fast the last layer learns. Defaults to ``0.001``.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'auto'``.
- `seed` (`int`): Random seed. Defaults to ``0``.
- `log` (`Callable[[str], None]`): Logger to write to. Defaults to ``print``.

**Returns**

- `dict`: A dictionary with ``classes``, ``best_val_accuracy``, ``epochs_run``, ``device`` and
  ``seconds``.
