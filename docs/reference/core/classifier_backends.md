# core/classifier_backends.py

[Source](../../../core/classifier_backends.py) · [Index](../README.md)

Alternative intent classifiers behind the same interface as the TF-IDF model in
``core/intent_classifier.py``, plus the machinery to calibrate
their decision thresholds without touching the held-out golden prompts.

Backends (``classifier.backend`` in the config):

  tfidf       the original model. Default. No downloads.
  embedding   sentence-embedding nearest neighbours (all-MiniLM-L6-v2, the model
              the rest of Hestia already uses). Understands paraphrase the
              word/character model cannot. Needs ``sentence-transformers``.
  ensemble    the two, probabilities averaged.
  transformer a fine-tuned distilbert-sized model (``core/transformer_classifier.py``,
              produced by ``scripts/finetune_classifier.py``).

All classify the INTENT only (no entity extraction) and decline rather than
guess, through the one shared rule ``intent_classifier.decide``.

Embedding model
---------------
Every training example is embedded once and stored. A query's cosine similarity
to every example becomes weights via a softmax (temperature 0.05, so near
matches dominate), summed per intent: a probability over intents, no training
loop to tune.

Thresholds
----------
The TF-IDF cut-offs (0.30 / 0.12) mean something different on this probability
scale, so ``fit`` picks its own: k-fold cross-validation over the TRAINING
examples (an example is scored by a model that has not seen it, nor any
augmented variant of it), then the loosest cut-offs that still reach
``target_precision`` (0.95). The golden prompts are never used to choose
anything, so scoring on them stays an honest test.

Limits: cross-validation on this data is optimistic (many alias lines are
near-duplicates), so expect real precision a little under the target; and
intents with a single example cannot be validated at all.

## SentenceTransformerEmbedder

```python
class SentenceTransformerEmbedder
```

``sentence-transformers`` behind the ``Embedder`` call signature.
Loads eagerly so a missing library fails at load time, not mid-query.

### SentenceTransformerEmbedder.__init__

```python
__init__(model_name: str=DEFAULT_EMBEDDING_MODEL, device: str='cpu') -> None
```

Initialise the ``SentenceTransformerEmbedder``.

**Arguments**

- `model_name` (`str`): The name of the model. Defaults to ``DEFAULT_EMBEDDING_MODEL``.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.

### SentenceTransformerEmbedder.__call__

```python
__call__(texts: Sequence[str])
```

Turn texts into numbers that carry their meaning.

**Arguments**

- `texts` (`Sequence[str]`): The texts.

**Returns**

- The numbers for each text.

## _key

```python
_key(text: str) -> str
```

Reduce a text to the form in which two spellings of the same request are equal.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The text.

## _group

```python
_group(e: Example) -> str
```

Name the family an example belongs to, so that variants of one sentence never end up in
training and test at once.

**Arguments**

- `e` (`Example`): The exception that was raised.

**Returns**

- `str`: The family an example belongs to.

## cv_predictions

```python
cv_predictions(examples: Sequence[Example], predict_fold: Callable[[list, list], list], folds: int=5, seed: int=0) -> list[tuple[str, list]]
```

``[(true_intent, top_list), ...]`` for held-out examples.

``predict_fold(train_idx, test_idx)`` returns one ``[(intent, p), ...]`` per
test index, using a model built from ``train_idx`` only. An augmented
variant always lands in the fold of the example it came from, and only real
(non-augmented) examples are scored, so a variant of a test example is never
in its training set. Examples of an intent with no other example outside
their fold are skipped: nothing could have predicted them.

**Arguments**

- `examples` (`Sequence[Example]`): Example sentences with the right intent.
- `predict_fold` (`Callable[[list, list], list]`): Learns from one part of the examples and judges
  the other.
- `folds` (`int`): Into how many parts the examples are divided for the test. Defaults to ``5``.
- `seed` (`int`): Random seed. Defaults to ``0``.

**Returns**

- `list[tuple[str, list]]`: The entries, each a ``tuple``.

## choose_thresholds

```python
choose_thresholds(preds: Sequence[tuple[str, list]], target_precision: float=0.95, min_answered: int=5) -> dict
```

The loosest ``(min_prob, min_margin)`` whose answers are right at least
*target_precision* of the time, judged on cross-validated predictions. Ties
go to the stricter pair. If nothing qualifies, the strictest pair is
returned and ``met_target`` is False (it will then almost never answer).

**Arguments**

- `preds` (`Sequence[tuple[str, list]]`): The right intent and the guesses for each sentence.
- `target_precision` (`float`): What share of the answers must be right. Defaults to ``0.95``.
- `min_answered` (`int`): Minimum answered. Defaults to ``5``.

**Returns**

- `dict`: A dictionary with ``min_prob``, ``min_margin``, ``met_target``, ``scored``,
  ``coverage``, ``precision`` and ``target_precision``.

## _top

```python
_top(probs: dict, k: int) -> list[tuple[str, float]]
```

Pick the most likely intents.

**Arguments**

- `probs` (`dict`): How sure the classifier is of each intent.
- `k` (`int`): How many items to return.

**Returns**

- `list[tuple[str, float]]`: The most likely intents.

## EmbeddingIntentClassifier

```python
class EmbeddingIntentClassifier
```

Softmax-weighted nearest neighbours over sentence embeddings.

### EmbeddingIntentClassifier.__init__

```python
__init__(embedder: Optional[Embedder]=None, model_name: str=DEFAULT_EMBEDDING_MODEL, device: str='cpu', temperature: float=0.05, folds: int=5, target_precision: float=0.95, seed: int=0) -> None
```

Initialise the ``EmbeddingIntentClassifier``.

**Arguments**

- `embedder` (`Optional[Embedder]`): Turns text into numbers that carry its meaning; loaded
  when left out.
- `model_name` (`str`): The name of the model. Defaults to ``DEFAULT_EMBEDDING_MODEL``.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `temperature` (`float`): How strongly differences count. Defaults to ``0.05``.
- `folds` (`int`): Into how many parts the examples are divided for the test. Defaults to
  ``5``.
- `target_precision` (`float`): What share of the answers must be right. Defaults to ``0.95``.
- `seed` (`int`): Random seed. Defaults to ``0``.

### EmbeddingIntentClassifier.trained

```python
trained() -> bool
```

Whether the model has learned from any examples yet.

**Returns**

- `bool`: True if the model has learned from any examples yet, otherwise False.

### EmbeddingIntentClassifier.classes

```python
classes() -> list[str]
```

The intents the model knows.

**Returns**

- `list[str]`: The intents the model knows.

### EmbeddingIntentClassifier.default_thresholds

```python
default_thresholds() -> tuple[float, float]
```

The limits below which a guess isn't trusted, measured where possible.

**Returns**

- `tuple[float, float]`: The limits below which a guess isn't trusted, measured where
  possible.

### EmbeddingIntentClassifier.usable

```python
usable(examples: Sequence[Example]) -> list[Example]
```

Keep the examples that have both a text and an intent.

**Arguments**

- `examples` (`Sequence[Example]`): Example sentences with the right intent.

**Returns**

- `list[Example]`: The entries, each a ``Example``.

### EmbeddingIntentClassifier._embed

```python
_embed(texts: Sequence[str])
```

Turn texts into numbers that carry their meaning, all of the same length.

**Arguments**

- `texts` (`Sequence[str]`): The texts.

**Returns**

- The value of ``arr / np.maximum(norms, 1e-09)``.

**Raises**

- `ValueError`: If ``arr.ndim != 2 or arr.shape[0] != len(texts)``.

### EmbeddingIntentClassifier._embed_query

```python
_embed_query(text: str)
```

Turn a request into a vector; the latest ones are remembered.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- The numbers that carry the meaning.

### EmbeddingIntentClassifier._probs

```python
_probs(Q, X, y, w, n_classes: int)
```

(len(Q), n_classes) probabilities from query rows Q against stored rows X.

**Arguments**

- `Q`: The word-based certainty, which the result is compared with.
- `X`: The numbers that carry the meaning of each sentence.
- `y`: The right intent of each example.
- `w`: How much the meaning-based part counts.
- `n_classes` (`int`): Number of classes.

**Returns**

- (len(Q), n_classes) probabilities from query rows Q against stored rows X.

### EmbeddingIntentClassifier.class_probabilities

```python
class_probabilities(text: str) -> dict[str, float]
```

Probability for EVERY class (what the ensemble averages).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict[str, float]`: Probability for EVERY class (what the ensemble averages).

### EmbeddingIntentClassifier.predict

```python
predict(text: str, k: int=3) -> list[tuple[str, float]]
```

Name the most likely intents of a sentence.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many items to return. Defaults to ``3``.

**Returns**

- `list[tuple[str, float]]`: The most likely intents of a sentence.

### EmbeddingIntentClassifier.classify

```python
classify(text: str, min_prob: Optional[float]=None, min_margin: Optional[float]=None) -> Optional[Prediction]
```

Name the intent of a sentence, unless the classifier isn't sure enough.

**Arguments**

- `text` (`str`): The text to work on.
- `min_prob` (`Optional[float]`): How sure the best guess must be, from 0 to 1; the measured
  limit when left out.
- `min_margin` (`Optional[float]`): How far the best guess must lead the second; the measured
  limit when left out.

**Returns**

- `Optional[Prediction]`: The intent of a sentence.

### EmbeddingIntentClassifier._set

```python
_set(usable: Sequence[Example], X) -> None
```

Keep the learned examples and their meaning for later comparisons.

**Arguments**

- `usable` (`Sequence[Example]`): The examples to learn from.
- `X`: The numbers that carry the meaning of each example.

### EmbeddingIntentClassifier.fit

```python
fit(examples: Sequence[Example], calibrate: bool=True) -> TrainStats
```

Learn from examples, and measure how good the result is.

**Arguments**

- `examples` (`Sequence[Example]`): Example sentences with the right intent.
- `calibrate` (`bool`): Whether to measure how sure a guess must be before it counts. Defaults
  to ``True``.

**Returns**

- `TrainStats`: The ``TrainStats``.

**Raises**

- `ValueError`: If ``len({e.intent for e in usable}) < 2``.
- `RuntimeError`: If ``np is None``.

### EmbeddingIntentClassifier.save

```python
save(path: 'str | Path') -> None
```

Save what was learned as a file, never leaving half a file.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Raises**

- `RuntimeError`: If ``not self.trained``.

### EmbeddingIntentClassifier.load

```python
load(path: 'str | Path', embedder: Optional[Embedder]=None, device: str='cpu', **_ignored) -> 'EmbeddingIntentClassifier'
```

The model name is taken from the file: queries must be embedded by the
same model the stored vectors came from. Raises on a bad file or when
the embedding library is missing (the service catches).

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.
- `embedder` (`Optional[Embedder]`): Turns text into numbers that carry its meaning; loaded
  when left out.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `**_ignored`: Anything else; not used.

**Returns**

- `'EmbeddingIntentClassifier'`: What was read.

**Raises**

- `ValueError`: If ``X.shape[0] != y.shape[0] or X.shape[0] != w.shape[0]``.

## _siblings

```python
_siblings(path: Path) -> tuple[Path, Path]
```

Name the two files that are kept next to a model: its vectors and its ensemble settings.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `tuple[Path, Path]`: The two files that are kept next to a model.

## EnsembleClassifier

```python
class EnsembleClassifier
```

TF-IDF and embedding probabilities, averaged. Saved as three files next
to ``model_path``: the TF-IDF model itself, ``*.emb.npz`` and ``*.ensemble.json``.

### EnsembleClassifier.__init__

```python
__init__(embedding: Optional[EmbeddingIntentClassifier]=None, tfidf: Optional[IntentClassifier]=None, weights: tuple[float, float]=(0.5, 0.5), folds: int=5, target_precision: float=0.95, tfidf_kwargs: Optional[dict]=None, seed: int=0) -> None
```

Initialise the ``EnsembleClassifier``.

**Arguments**

- `embedding` (`Optional[EmbeddingIntentClassifier]`): Embedding vector. Optional.
- `tfidf` (`Optional[IntentClassifier]`): The word-based classifier. Optional.
- `weights` (`tuple[float, float]`): How much each part counts. Defaults to ``(0.5, 0.5)``.
- `folds` (`int`): Into how many parts the examples are divided for the test. Defaults to
  ``5``.
- `target_precision` (`float`): What share of the answers must be right. Defaults to ``0.95``.
- `tfidf_kwargs` (`Optional[dict]`): The settings of the word-based classifier. Optional.
- `seed` (`int`): Random seed. Defaults to ``0``.

### EnsembleClassifier.trained

```python
trained() -> bool
```

Whether both models of the pair are trained.

**Returns**

- `bool`: True if both models of the pair are trained, otherwise False.

### EnsembleClassifier.classes

```python
classes() -> list[str]
```

The intents both models know.

**Returns**

- `list[str]`: The intents both models know.

### EnsembleClassifier.default_thresholds

```python
default_thresholds() -> tuple[float, float]
```

The limits below which the pair's guess isn't trusted, measured where possible.

**Returns**

- `tuple[float, float]`: The limits below which the pair's guess isn't trusted, measured
  where possible.

### EnsembleClassifier._combine

```python
_combine(emb: dict, tf: dict) -> dict
```

Mix the certainties of both classifiers.

**Arguments**

- `emb` (`dict`): The meaning-based classifier's certainty for each intent.
- `tf` (`dict`): The word-based classifier's certainty for each intent.

**Returns**

- `dict`: A dictionary with the details.

### EnsembleClassifier.predict

```python
predict(text: str, k: int=3) -> list[tuple[str, float]]
```

Name the most likely intents of a sentence, by both classifiers together.

**Arguments**

- `text` (`str`): The text to work on.
- `k` (`int`): How many items to return. Defaults to ``3``.

**Returns**

- `list[tuple[str, float]]`: The most likely intents of a sentence.

### EnsembleClassifier.classify

```python
classify(text: str, min_prob: Optional[float]=None, min_margin: Optional[float]=None) -> Optional[Prediction]
```

Name the intent of a sentence, unless both classifiers together aren't sure enough.

**Arguments**

- `text` (`str`): The text to work on.
- `min_prob` (`Optional[float]`): How sure the best guess must be, from 0 to 1; the measured
  limit when left out.
- `min_margin` (`Optional[float]`): How far the best guess must lead the second; the measured
  limit when left out.

**Returns**

- `Optional[Prediction]`: The intent of a sentence.

### EnsembleClassifier.fit

```python
fit(examples: Sequence[Example], calibrate: bool=True) -> TrainStats
```

Teach both classifiers, and measure them together.

**Arguments**

- `examples` (`Sequence[Example]`): Example sentences with the right intent.
- `calibrate` (`bool`): Whether to measure how sure a guess must be before it counts. Defaults
  to ``True``.

**Returns**

- `TrainStats`: The ``TrainStats``.

### EnsembleClassifier.save

```python
save(path: 'str | Path') -> None
```

Save both classifiers.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.

**Raises**

- `RuntimeError`: If ``not self.trained``.

### EnsembleClassifier.load

```python
load(path: 'str | Path', embedder: Optional[Embedder]=None, device: str='cpu', **_ignored) -> 'EnsembleClassifier'
```

Read both classifiers from their files.

**Arguments**

- `path` (`'str | Path'`): Filesystem path to work on.
- `embedder` (`Optional[Embedder]`): Turns text into numbers that carry its meaning; loaded
  when left out.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `**_ignored`: Anything else; not used.

**Returns**

- `'EnsembleClassifier'`: What was read.

**Raises**

- `ValueError`: If ``meta.get('version') != ENSEMBLE_VERSION``.

## make_classifier

```python
make_classifier(backend: str, embedding_model: Optional[str]=None, device: str='cpu', embedder: Optional[Embedder]=None, **_ignored)
```

An untrained classifier for *backend* (never the transformer: that one is
produced by its own script).

**Arguments**

- `backend` (`str`): The kind of classifier, such as ``tfidf`` or ``embedding``.
- `embedding_model` (`Optional[str]`): The model that turns text into numbers. Optional.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `embedder` (`Optional[Embedder]`): Turns text into numbers that carry its meaning; loaded when
  left out.
- `**_ignored`: Anything else; not used.

**Returns**

- An untrained classifier for *backend* (never the transformer: that one is produced by its
  own script).

**Raises**

- `ValueError`: When nothing above fits.

## load_classifier

```python
load_classifier(backend: str, path: 'str | Path', embedding_model: Optional[str]=None, device: str='cpu', embedder: Optional[Embedder]=None, **_ignored)
```

Load a saved model for *backend*. Raises if the file is bad or a needed
library is missing; ``ClassifierService.load`` catches and reports.

**Arguments**

- `backend` (`str`): The kind of classifier, such as ``tfidf`` or ``embedding``.
- `path` (`'str | Path'`): Filesystem path to work on.
- `embedding_model` (`Optional[str]`): The model that turns text into numbers. Optional.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
  ``'cpu'``.
- `embedder` (`Optional[Embedder]`): Turns text into numbers that carry its meaning; loaded when
  left out.
- `**_ignored`: Anything else; not used.

**Returns**

- What came out of it.

**Raises**

- `ValueError`: When nothing above fits.
