"""
core/transformer_classifier.py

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
"""
from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from core.intent_classifier import (
    DEFAULT_MIN_MARGIN, DEFAULT_MIN_PROB, Example, Prediction, TrainStats, decide,
)

logger = logging.getLogger(__name__)

LABELS_FILE = "labels.json"
LABELS_VERSION = 1
DEFAULT_BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 48                      # queries are short; this keeps batches small

Scorer = Callable[[Sequence[str]], "object"]    # texts -> (n, n_classes) logits


class TransformerIntentClassifier:
    """Wraps a ``scorer`` (texts -> logits) and the class list that goes with it."""

    def __init__(self, scorer: Scorer, classes: Sequence[str],
                 thresholds: Optional[tuple[float, float]] = None,
                 stats: Optional[TrainStats] = None) -> None:
        """Initialise the ``TransformerIntentClassifier``.

        Args:
            scorer (Scorer): Wraps a ``scorer`` (texts -> logits) and the class list that goes with it.
            classes (Sequence[str]): The intents that can be told apart.
            thresholds (Optional[tuple[float, float]]): From which certainty to answer, and from
                which to ask back. Optional.
            stats (Optional[TrainStats]): The figures. Optional.
        """
        self._scorer = scorer
        self._classes = list(classes)
        self.thresholds = thresholds
        self.stats = stats or TrainStats(backend="transformer", classes=len(self._classes))

    @property
    def trained(self) -> bool:
        """Whether a trained model is loaded.

        Returns:
            bool: True if a trained model is loaded, otherwise False.
        """
        return self._scorer is not None and bool(self._classes)

    @property
    def classes(self) -> list[str]:
        """The intents the model knows.

        Returns:
            list[str]: The intents the model knows.
        """
        return list(self._classes)

    @property
    def default_thresholds(self) -> tuple[float, float]:
        """The limits below which a guess isn't trusted, measured where possible.

        Returns:
            tuple[float, float]: The limits below which a guess isn't trusted, measured where
                possible.
        """
        return self.thresholds or (DEFAULT_MIN_PROB, DEFAULT_MIN_MARGIN)

    def predict(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        """Name the most likely intents of a sentence.

        Args:
            text (str): The text to work on.
            k (int): How many items to return. Defaults to ``3``.

        Returns:
            list[tuple[str, float]]: The most likely intents of a sentence.

        Raises:
            ValueError: If ``logits.shape[0] != len(self._classes)``.
        """
        if not self.trained or not (text or "").strip():
            return []
        import numpy as np
        logits = np.asarray(self._scorer([text]), dtype=np.float64)[0]
        if logits.shape[0] != len(self._classes):
            raise ValueError("the model's output size does not match its class list")
        p = np.exp(logits - logits.max())
        p = p / p.sum()
        order = np.argsort(-p)[: max(1, k)]
        return [(self._classes[i], float(p[i])) for i in order]

    def classify(self, text: str, min_prob: Optional[float] = None,
                 min_margin: Optional[float] = None) -> Optional[Prediction]:
        """Name the intent of a sentence, unless the model isn't sure enough.

        Args:
            text (str): The text to work on.
            min_prob (Optional[float]): How sure the best guess must be, from 0 to 1; the measured
                limit when left out.
            min_margin (Optional[float]): How far the best guess must lead the second; the measured
                limit when left out.

        Returns:
            Optional[Prediction]: The intent of a sentence.
        """
        d_prob, d_margin = self.default_thresholds
        return decide(self.predict(text, k=3),
                      d_prob if min_prob is None else min_prob,
                      d_margin if min_margin is None else min_margin)

    @classmethod
    def load(cls, model_dir: "str | Path", device: str = "cpu",
             scorer: Optional[Scorer] = None, **_ignored) -> "TransformerIntentClassifier":
        """Raises on a missing/odd directory or when torch/transformers are not
        installed (the service catches and reports).

        Args:
            model_dir ('str | Path'): Path of the model folder.
            device (str): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
                ``'cpu'``.
            scorer (Optional[Scorer]): Judges a sentence; for tests. Optional.
            **_ignored: Anything else; not used.

        Returns:
            'TransformerIntentClassifier': What was read.

        Raises:
            ValueError: If ``meta.get('version') != LABELS_VERSION``.
        """
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / LABELS_FILE).read_text(encoding="utf-8"))
        if meta.get("version") != LABELS_VERSION:
            raise ValueError(f"unsupported fine-tuned model version {meta.get('version')!r}")
        th = meta.get("thresholds")
        st = meta.get("stats") or {}
        stats = TrainStats(**{k: st[k] for k in TrainStats.__dataclass_fields__ if k in st})
        stats.backend = "transformer"
        return cls(scorer or load_torch_scorer(model_dir, device),
                   meta["classes"], (float(th[0]), float(th[1])) if th else None, stats)


def write_labels(model_dir: "str | Path", classes: Sequence[str],
                 thresholds: Optional[tuple[float, float]], base_model: str,
                 stats: TrainStats, extra: Optional[dict] = None) -> None:
    """Save the intents and limits next to a trained model.

    Args:
        model_dir ('str | Path'): Path of the model folder.
        classes (Sequence[str]): The intents that can be told apart.
        thresholds (Optional[tuple[float, float]]): From which certainty to answer, and from which
            to ask back.
        base_model (str): The language model to train further.
        stats (TrainStats): The figures.
        extra (Optional[dict]): Anything else to keep with it. Optional.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    payload = {"version": LABELS_VERSION, "classes": list(classes), "base_model": base_model,
               "thresholds": list(thresholds) if thresholds else None,
               "stats": stats.__dict__, **(extra or {})}
    tmp = model_dir / (LABELS_FILE + ".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(model_dir / LABELS_FILE)


# ---------------------------------------------------------------------------
# torch-dependent parts (not exercised by the unit tests: no torch in CI)
# ---------------------------------------------------------------------------

def resolve_device(requested: str = "auto") -> str:
    """Choose where the model runs, and complain when the wanted graphics card isn't there.

    Args:
        requested (str): The device you asked for. Defaults to ``'auto'``.

    Returns:
        str: The text.

    Raises:
        RuntimeError: If ``requested.startswith('cuda') and (not torch.cuda.is_available())``.
    """
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was asked for but torch can't see a GPU "
                           "(is this the CPU-only torch build?)")
    return requested


def load_torch_scorer(model_dir: "str | Path", device: str = "cpu", max_length: int = MAX_LENGTH) -> Scorer:
    """Load a trained model and return a function that rates requests.

    Args:
        model_dir ('str | Path'): Path of the model folder.
        device (str): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
            ``'cpu'``.
        max_length (int): Maximum length. Defaults to ``MAX_LENGTH``.

    Returns:
        Scorer: The function that rates requests.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.to(device).eval()

    def scorer(texts: Sequence[str]):
        """Rate some requests for every intent.

        Args:
            texts (Sequence[str]): The texts.

        Returns:
            The rating.
        """
        with torch.no_grad():
            enc = tok(list(texts), padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
            return model(**enc).logits.float().cpu().numpy()
    return scorer


def train_transformer(
    train: Sequence[Example],
    val: Sequence[Example],
    out_dir: "str | Path",
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 5e-5,
    head_lr: float = 1e-3,
    device: str = "auto",
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> dict:
    """Fine-tune *base_model* on *train*, keep the epoch that did best on *val*,
    and save model + tokenizer into *out_dir* (the caller writes ``labels.json``
    after calibrating thresholds on *val*).

    The classification head starts random with ~230 outputs, so it gets its own,
    larger learning rate. Per-example weights scale the loss, so hand labels
    count for more and augmented variants for less. Plain PyTorch, no Trainer.

    Returns ``{"classes", "best_val_accuracy", "epochs_run", "device", "seconds"}``.
    NOT covered by automated tests (needs torch and a model download); the first
    real run is the test, which is why the script gates what it keeps.

    Args:
        train (Sequence[Example]): The examples to learn from.
        val (Sequence[Example]): The examples to test with.
        out_dir ('str | Path'): Path of the out folder.
        base_model (str): The language model to train further. Defaults to ``DEFAULT_BASE_MODEL``.
        epochs (int): How many times the examples are gone through. Defaults to ``15``.
        batch_size (int): How many examples are learned from at once. Defaults to ``16``.
        lr (float): How fast the model learns. Defaults to ``5e-05``.
        head_lr (float): How fast the last layer learns. Defaults to ``0.001``.
        device (str): The device that calculates: ``cpu``, ``cuda`` or ``auto``. Defaults to
            ``'auto'``.
        seed (int): Random seed. Defaults to ``0``.
        log (Callable[[str], None]): Logger to write to. Defaults to ``print``.

    Returns:
        dict: A dictionary with ``classes``, ``best_val_accuracy``, ``epochs_run``, ``device`` and
            ``seconds``.
    """
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    t0 = time.perf_counter()
    device = resolve_device(device)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    classes = sorted({e.intent for e in train})
    index = {c: i for i, c in enumerate(classes)}
    tok = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=len(classes))
    model.to(device)

    head = [p for n, p in model.named_parameters() if "classifier" in n]
    body = [p for n, p in model.named_parameters() if "classifier" not in n]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": head_lr}], weight_decay=0.01)
    steps = max(1, math.ceil(len(train) / batch_size) * epochs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    def batches(items, shuffle):
        """Hand out the examples in small groups.

        Args:
            items: Items to work on.
            shuffle: Whether to mix the examples.

        Yields:
            Each item in turn.
        """
        order = list(range(len(items)))
        if shuffle:
            random.shuffle(order)
        for s in range(0, len(order), batch_size):
            yield [items[i] for i in order[s:s + batch_size]]

    def encode(batch):
        """Turn a group of examples into the numbers that the model reads.

        Args:
            batch: The examples to prepare together.

        Returns:
            The value of ``{k: v.to(device) for k, v in enc.items()}``.
        """
        enc = tok([e.text for e in batch], padding=True, truncation=True,
                  max_length=MAX_LENGTH, return_tensors="pt")
        return {k: v.to(device) for k, v in enc.items()}

    def val_accuracy():
        """Measure how many of the held-back examples are recognised.

        Returns:
            What was measured.
        """
        scored = [e for e in val if e.intent in index]
        if not scored:
            return 0.0
        model.eval()
        hit = 0
        with torch.no_grad():
            for b in batches(scored, False):
                pred = model(**encode(b)).logits.argmax(dim=-1).cpu().tolist()
                hit += sum(index[e.intent] == p for e, p in zip(b, pred))
        return hit / len(scored)

    best_acc, best_state, ran = -1.0, None, 0
    n_batches = max(1, math.ceil(len(train) / batch_size))
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for b in batches(list(train), True):
            y = torch.tensor([index[e.intent] for e in b], device=device)
            w = torch.tensor([float(e.weight) for e in b], device=device)
            loss = (loss_fn(model(**encode(b)).logits, y) * w).sum() / w.sum()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += float(loss)
        acc = val_accuracy()
        ran = epoch
        log(f"  epoch {epoch}/{epochs}  loss {total / n_batches:.3f}  val accuracy {acc:.3f}")
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tok.save_pretrained(str(out_dir))
    return {"classes": classes, "best_val_accuracy": round(best_acc, 4), "epochs_run": ran,
            "device": device, "seconds": round(time.perf_counter() - t0, 1)}
