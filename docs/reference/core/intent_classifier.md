# core/intent_classifier.py

[Source](../../../core/intent_classifier.py) · [Index](../README.md)

A small trained intent classifier that can be retrained from your own logs.

What it is
----------
Multinomial logistic regression over TF-IDF features of the query's words,
word pairs and character n-grams (the character n-grams are what make it
tolerant of typos and of Hinglish spellings). It is trained here, on this
machine, in a few seconds, from labelled queries; there is no pre-trained
model and no GPU. Saved as one ``.npz`` file (plain arrays plus JSON; no
pickle, so loading a model file can't run code).

What it is not
--------------
It is **not** a fine-tuned distilbert. suggested one; that needs
torch, a GPU-class training run and a model download, none of which fits a
"retrain in the background after you correct it" workflow. This is the
smallest thing that removes the dependence on Ollama's JSON-mode
reliability for the common case, and it is a deliberate swap point: anything
with ``fit(examples)`` / ``predict(text, k)`` / ``save`` / ``load`` can
replace it without touching Hecate or the NLU.

It classifies the INTENT only. It does not extract entities ("500", "mom",
"tomorrow"), so where it stands in for the LLM the NLU hands back an empty
entity dict and the modules' own slot-filling asks for what is missing, which
is the path aliases (``config/intent_aliases.yaml``) already use.

Honest accuracy
---------------
On the held-out golden prompts (``hestia_test_prompts.md``, removed from the
training set) it answers a little over half of them (~58%) and is right on
~95% of the ones it answers; the rest it declines, and those follow the normal
routing tiers. Measured with ``python main.py --train-classifier``, which
reproduces the numbers on your own data and lists the misses. A small training
set (a few hundred examples across ~230 intents) is the real limit, which is
why logged traffic and your hand labels (``--label``) feed back in.

## _np

```python
_np()
```

numpy, or None. The classifier degrades to 'unavailable', never raises.

**Returns**

- The package numpy.

## normalise

```python
normalise(text: str) -> str
```

Lower-case, NFKC, numbers collapsed to '0' so "log 500" and "log 20" match.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## featurize

```python
featurize(text: str) -> list[str]
```

Feature names for one query: words, word pairs, char 2-5-grams per word.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[str]`: Feature names for one query: words, word pairs, char 2-5-grams per word.

## _term_counts

```python
_term_counts(text: str) -> dict[str, int]
```

Count the words and word pieces of a request.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict[str, int]`: What was collected, with ``str`` keys.

## risky_for_guessing

```python
risky_for_guessing(intent: str) -> bool
```

True for intents a classifier guess must never trigger on its own: ones that delete data (DESTRUCTIVE) or act
outside Hestia (EXTERNAL: send an email, create an event, sync a broker). The classifier sees no entities and has
no LLM check behind it, so for these a wrong guess costs too much; the user is asked to say it again instead.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True for yes, False for no.

## Example

```python
class Example
```

Example record.

## Prediction

```python
class Prediction
```

Prediction record.

## TrainStats

```python
class TrainStats
```

Train stats record.

## decide

```python
decide(top: Sequence[tuple[str, float]], min_prob: float, min_margin: float) -> Optional[Prediction]
```

The shared answer-or-decline rule: the best intent, or None when its
probability or its lead over the runner-up is too small. Every backend
uses this one function so they all decline the same way.

**Arguments**

- `top` (`Sequence[tuple[str, float]]`): The best guesses with their certainty.
- `min_prob` (`float`): How sure the best guess must be, from 0 to 1; the measured limit when left
  out.
- `min_margin` (`float`): How far the best guess must lead the second; the measured limit when
  left out.

**Returns**

- `Optional[Prediction]`: The shared answer-or-decline rule: the best intent, or None when its
  probability or its lead over the runner-up is too small.

## IntentClassifier

```python
class IntentClassifier
```

Softmax regression over TF-IDF features. Thread-safe once fitted
(prediction only reads arrays; ``fit`` builds new ones and swaps them in).

### IntentClassifier.__init__

```python
__init__(l2: float=3e-05, epochs: int=160, learning_rate: float=0.25, min_count: int=1, seed: int=0) -> None
```

Initialise the ``IntentClassifier``.

**Arguments**

- `l2` (`float`): How strongly large weights are held back. Defaults to ``3e-05``.
- `epochs` (`int`): How many times the examples are gone through. Defaults to ``160``.
- `learning_rate` (`float`): How fast the classifier learns. Defaults to ``0.25``.
- `min_count` (`int`): Minimum count. Defaults to ``1``.
- `seed` (`int`): Random seed. Defaults to ``0``.

### IntentClassifier.trained

```python
trained() -> bool
```

Whether the model has learned from any examples yet.

**Returns**

- `bool`: True if the model has learned from any examples yet, otherwise False.

### IntentClassifier.classes

```python
classes() -> list[str]
```

The intents the model knows.

**Returns**

- `list[str]`: The intents the model knows.

### IntentClassifier.default_thresholds

```python
default_thresholds() -> tuple[float, float]
```

The limits below which a guess isn't trusted.

**Returns**

- `tuple[float, float]`: In this order: ``DEFAULT_MIN_PROB`` and ``DEFAULT_MIN_MARGIN``.

### IntentClassifier._vectorise

```python
_vectorise(text: str)
```

``(indices, values)`` of one L2-normalised TF-IDF row.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- The places and values of the numbers that are not zero.

### IntentClassifier.fit

```python
fit(examples: Sequence[Example]) -> TrainStats
```

Train from scratch on *examples* and replace the current model.

Raises ``ValueError`` for fewer than two classes or no usable text, and
``RuntimeError`` if numpy is missing; callers (the service below) catch
and report these rather than letting a bad log poison routing.

**Arguments**

- `examples` (`Sequence[Example]`): Example sentences with the right intent.

**Returns**

- `TrainStats`: The ``TrainStats``.

**Raises**

- `ValueError`: If ``len(classes) < 2``.
- `RuntimeError`: If ``np is None``.

### IntentClassifier.predict

```python
predict(text: str, k: int=3) -> list[tuple[str, float]]
```

The *k* most likely ``(intent, probability)`` pairs, best first.
Empty if untrained or the text shares no features with the training set.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many to give. Defaults to ``3``.

**Returns**

- `list[tuple[str, float]]`: The *k* most likely ``(intent, probability)`` pairs, best
  first.

### IntentClassifier.classify

```python
classify(text: str, min_prob: Optional[float]=None, min_margin: Optional[float]=None) -> Optional[Prediction]
```

The best intent, or None when it isn't sure enough to answer.
Declining is the point: a wrong confident answer is worse than none.

**Arguments**

- `text` (`str`): The text to work on.
- `min_prob` (`Optional[float]`): How sure the best guess must be, from 0 to 1; the measured
  limit when left out.
- `min_margin` (`Optional[float]`): How far the best guess must lead the second; the measured
  limit when left out.

**Returns**

- `Optional[Prediction]`: The best intent, or None when it isn't sure enough to answer.

### IntentClassifier.save

```python
save(path: 'str | Path') -> None
```

Save what was learned as a file, never leaving half a file.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Raises**

- `RuntimeError`: If ``not self.trained``.

### IntentClassifier.load

```python
load(path: 'str | Path') -> 'IntentClassifier'
```

Raises on a missing, corrupt or wrong-version file (the service catches).

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Returns**

- `'IntentClassifier'`: What was read.

**Raises**

- `ValueError`: If ``clf._W.shape != (len(clf._vocab), len(clf._classes))``.
- `RuntimeError`: If ``np is None``.

## _csr

```python
_csr(np, indptr, indices, data, shape)
```

A CSR matrix with ``.dot`` and ``.T.dot``: scipy's if available, else a
small numpy stand-in (slower, same results).

**Arguments**

- `np`: The package numpy, passed in so that it is only loaded when needed.
- `indptr`: Part of a table that only stores what isn't zero.
- `indices`: Part of a table that only stores what isn't zero.
- `data`: Input data.
- `shape`: Part of a table that only stores what isn't zero.

**Returns**

- A CSR matrix with ``.dot`` and ``.T.dot``: scipy's if available, else a small numpy stand-in
  (slower, same results).

## _DenseFallback

```python
class _DenseFallback
```

Dense stand-in used only when scipy is missing.

### _DenseFallback.__init__

```python
__init__(np, indptr, indices, data, shape)
```

Initialise the ``_DenseFallback``.

**Arguments**

- `np`: The package numpy, passed in so that it is only loaded when needed.
- `indptr`: Part of a table that only stores what isn't zero.
- `indices`: Part of a table that only stores what isn't zero.
- `data`: Input data.
- `shape`: Part of a table that only stores what isn't zero.

### _DenseFallback.dot

```python
dot(other)
```

Multiply with another matrix.

**Arguments**

- `other`: The object to compare with.

**Returns**

- The value of ``self.A.dot(other)``.

### _DenseFallback.T

```python
T()
```

The matrix with rows and columns exchanged.

**Returns**

- The matrix with rows and columns exchanged.

## ClassifierService

```python
class ClassifierService
```

Owns the model file, loads or trains it (never blocking startup), and
hands out confident predictions to Hecate and the NLU.

``mode``:
  * ``off``      never consulted.
  * ``assist``   (default) consulted only where Hestia would otherwise
                 give up: Hecate's last-resort tiers, and the NLU when the
                 LLM is unreachable or fails.
  * ``primary``  Hecate also asks it BEFORE the hand-written text-trigger
                 tiers whenever the NLU said "chat"/something unroutable
                 or was unsure. Those tiers remain the backstop.

``backend``, see ``core/classifier_backends.py``:
  * ``tfidf``       word/char TF-IDF model (default; no downloads).
  * ``embedding``   sentence-embedding nearest neighbours.
  * ``ensemble``    both, averaged.
  * ``transformer`` a fine-tuned distilbert-sized model made by
                    ``scripts/finetune_classifier.py``. Never trained
                    here (too heavy for a background retrain): ``model_path``
                    is its directory; without one the classifier is simply
                    unavailable.

``min_prob`` / ``min_margin`` left as ``None`` use the loaded model's own
thresholds (fixed for tfidf, cross-validated for the others).

### ClassifierService.__init__

```python
__init__(model_path: 'str | Path'='data/intent_classifier.npz', mode: str='assist', min_prob: Optional[float]=None, min_margin: Optional[float]=None, examples_fn=None, valid_intents: Optional[Iterable[str]]=None, backend: str='tfidf', embedding_model: Optional[str]=None, device: str='cpu', embedder=None) -> None
```

Initialise the ``ClassifierService``.

**Arguments**

- `model_path` (`'str | Path'`): Never trained here (too heavy for a background retrain): ``model_path``
  is its directory; without one the classifier is simply unavailable. Defaults to
  ``'data/intent_classifier.npz'``.
- `mode` (`str`): ``mode``: * ``off``      never consulted. Defaults to ``'assist'``.
- `min_prob` (`Optional[float]`): ``min_prob`` / ``min_margin`` left as ``None`` use the loaded model's
  own thresholds (fixed for tfidf, cross-validated for the others).
- `min_margin` (`Optional[float]`): ``min_prob`` / ``min_margin`` left as ``None`` use the loaded
  model's own thresholds (fixed for tfidf, cross-validated for the others).
- `examples_fn`: Gives the example sentences. Optional.
- `valid_intents` (`Optional[Iterable[str]]`): The intents that exist. Optional.
- `backend` (`str`): ``backend``, see ``core/classifier_backends.py``: * ``tfidf``       word/char
  TF-IDF model (default; no downloads).
- `embedding_model` (`Optional[str]`): The model that turns text into numbers. Optional.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `embedder`: Turns text into numbers that carry its meaning; loaded when left out.

### ClassifierService.enabled

```python
enabled() -> bool
```

Whether the classifier is switched on.

**Returns**

- `bool`: True if the classifier is switched on, otherwise False.

### ClassifierService.ready

```python
ready() -> bool
```

Whether the classifier has finished training.

**Returns**

- `bool`: True if the classifier has finished training, otherwise False.

### ClassifierService.trainable

```python
trainable() -> bool
```

False for the fine-tuned backend: it is produced by its own script.

**Returns**

- `bool`: True for yes, False for no.

### ClassifierService.load

```python
load() -> bool
```

Load the saved model if there is a good one. Never raises.

**Returns**

- `bool`: True if that was done, otherwise False.

### ClassifierService.train

```python
train() -> dict
```

(Re)train from the configured examples, save, and swap the new model
in. Returns a status dict; never raises (a failed retrain leaves the
previous model serving).

**Returns**

- `dict`: A dictionary with ``ok`` and ``error``.

### ClassifierService.retrain_if_needed

```python
retrain_if_needed(min_new: int=20) -> dict
```

Retrain when the training data has grown by at least *min_new*
examples since the loaded model was fitted. Cheap to call. Never raises.

**Arguments**

- `min_new` (`int`): How many new examples are worth a new training. Defaults to ``20``.

**Returns**

- `dict`: A dictionary with the details.

### ClassifierService.ensure_ready

```python
ensure_ready(background: bool=True) -> None
```

Load a saved model, or train one. Training runs on a daemon thread
by default so a slow first run can never delay startup.

**Arguments**

- `background` (`bool`): Whether to work in the background and return at once. Defaults to
  ``True``.

### ClassifierService.classify

```python
classify(text: str) -> Optional[Prediction]
```

A confident prediction for a registered intent, or None. Never raises.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[Prediction]`: A confident prediction for a registered intent, or None.

### ClassifierService.predict

```python
predict(text: str, k: int=5) -> list[tuple[str, float]]
```

The likeliest intents, however unsure, to narrow the language model's choice.

**Arguments**

- `text` (`str`): The request.
- `k` (`int`): How many. Defaults to ``5``.

**Returns**

- `list[tuple[str, float]]`: Intent and probability; empty when no model is ready.

### ClassifierService.status

```python
status() -> dict
```

Report the mode, the kind of model and its training, for the status page.

**Returns**

- `dict`: A dictionary with ``mode``, ``backend``, ``ready``, ``training``, ``model_path``,
  ``last_error``, ``examples``, ``classes``, ``train_accuracy``, ``sources`` and
  ``thresholds``.

## stable_hash

```python
stable_hash(text: str) -> int
```

Process-independent hash (``hash()`` is salted per process).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `int`: The number.
