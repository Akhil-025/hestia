# scripts/finetune_classifier.py

[Source](../../../scripts/finetune_classifier.py) · [Index](../README.md)

scripts/finetune_classifier.py - fine-tune a distilbert-sized intent classifier,
and keep it only if it earns its place.

    python scripts/finetune_classifier.py                       # distilbert-base-uncased, GPU if there is one
    python scripts/finetune_classifier.py --augment --epochs 20
    python scripts/finetune_classifier.py --base distilbert-base-multilingual-cased   # for Hinglish
    python scripts/finetune_classifier.py --device cpu          # works, just slow

What it does
  1. Builds the same training set the classifier uses (prompt examples, aliases,
     your --label corrections, confident log lines; golden prompts held out;
     optional --augment variants) and sets ~12% aside as a validation split.
  2. Trains the base model; the epoch with the best validation accuracy is kept.
  3. Calibrates the answer/decline thresholds on the validation split.
  4. Scores it on the held-out golden prompts next to the TF-IDF baseline trained
     on exactly the same data.
  5. Promotion gate (core/classifier_data.gate_decision): the model replaces
     ``--out`` only if it answers at least 5 points more of the golden prompts
     without losing more than 2 points of precision (and stays above 90%).
     Otherwise it is left as ``<out>.candidate`` for you to inspect and exit
     code 3 says it was rejected. ``--no-promote`` never installs. A promoted
     model's predecessor is kept as ``<out>.previous``.
  Even a promoted model does nothing until the config says
  ``classifier.backend: transformer``; the swap stays a manual decision.

Requirements: ``pip install torch transformers``. For the RTX 4050 install a CUDA
build of torch (pytorch.org); the default CPU build trains on CPU. The first run
downloads the base model (~260 MB). The training loop itself has NOT been run
by the author (no torch or network where this was written); the gate exists
because of that.

## split_train_val

```python
split_train_val(examples, frac: float=VAL_FRACTION, seed: int=0)
```

``(train, val)``. Validation holds only real (non-augmented) examples of
intents that keep at least two other examples in training, and every
augmented variant of a validation example is dropped from training, so
validation never sees a near-copy of what it is judging.

**Arguments**

- `examples`: Example sentences with the right intent.
- `frac` (`float`): The share of examples to keep for the test. Defaults to ``VAL_FRACTION``.
- `seed` (`int`): Random seed. Defaults to ``0``.

**Returns**

- In this order: ``train`` and ``val``.

## check_dependencies

```python
check_dependencies() -> Optional[str]
```

Name the packages that training needs and that are missing.

**Returns**

- `Optional[str]`: The packages that training needs and that are missing.

## run_finetune

```python
run_finetune(*, base_model: str, epochs: int, batch_size: int, device: str, out_dir: Path, augment: bool, promote: bool, report_path: Path=REPORT_PATH, out: Callable[[str], None]=print, train_fn=None, scorer_fn=None, examples=None, cases=None) -> int
```

The whole pipeline. ``train_fn`` / ``scorer_fn`` / ``examples`` / ``cases``
exist so tests can run it without torch; the real ones are the defaults.

**Arguments**

- `base_model` (`str`): The language model to train further.
- `epochs` (`int`): How many times the examples are gone through.
- `batch_size` (`int`): How many examples are learned from at once.
- `device` (`str`): The device that calculates: ``cpu``, ``cuda`` or ``auto``.
- `out_dir` (`Path`): Path of the out folder.
- `augment` (`bool`): Whether to train with made-up variants too.
- `promote` (`bool`): Whether to use the new model if it is better.
- `report_path` (`Path`): The file with the report. Defaults to ``REPORT_PATH``.
- `out` (`Callable[[str], None]`): Where to write the output. Defaults to ``print``.
- `train_fn`: ``train_fn`` / ``scorer_fn`` / ``examples`` / ``cases`` exist so tests can run it without
  torch; the real ones are the defaults.
- `scorer_fn`: ``train_fn`` / ``scorer_fn`` / ``examples`` / ``cases`` exist so tests can run it without
  torch; the real ones are the defaults.
- `examples`: ``train_fn`` / ``scorer_fn`` / ``examples`` / ``cases`` exist so tests can run it without
  torch; the real ones are the defaults.
- `cases`: ``train_fn`` / ``scorer_fn`` / ``examples`` / ``cases`` exist so tests can run it without
  torch; the real ones are the defaults.

**Returns**

- `int`: The whole pipeline.

## main

```python
main(argv: Optional[list[str]]=None, **injected) -> int
```

Train a small model on Hestia's requests, from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).
- `**injected`: Extra keyword arguments, passed through.

**Returns**

- `int`: The exit code: 0 when all went well.
