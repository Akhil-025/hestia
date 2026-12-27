"""
core/self_check.py - Hestia checks itself, fixes what is safe to fix, and reports the rest

Run daily by the heartbeat (off-peak) and on demand ("run a self check"). Each finding says whether it was fixed.
Unfixed problems go to the Hestia inbox; nothing is spoken unless you ask.

Checks, and what is fixed automatically:

* **Routing regression**: the deterministic part of the golden eval (tests/golden/eval_set.yaml) must stay at 100%.
  Reported, never "fixed" (a regression needs a human).
* **Learned shortcuts** (core/self_improve.py): ones that now clash with your own aliases, point to an intent that
  no longer exists, or were corrected again after being learned are **removed**.
* **Intents no module answers**: registered to a module that is loaded but whose ``can_handle`` refuses it.
  Reported.
* **Classifier freshness**: missing, or older than the correction labels: **retrained** (in the background).
* **System health** (core/status.py, no network probe) and **modules failing often** (core/metrics.py). Reported.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = Path("data") / "self_check.json"


@dataclass
class Finding:
    """Finding record."""
    area: str
    severity: str            # "info" | "warn" | "error"
    text: str
    fixed: bool = False


@dataclass
class Report:
    """Report record."""
    ran_at: str
    seconds: float
    findings: list[Finding] = field(default_factory=list)

    @property
    def problems(self) -> list[Finding]:
        """The findings that still need attention.

        Returns:
            list[Finding]: The findings that still need attention.
        """
        return [f for f in self.findings if f.severity != "info" and not f.fixed]

    @property
    def fixes(self) -> list[Finding]:
        """The findings that were repaired.

        Returns:
            list[Finding]: The findings that were repaired.
        """
        return [f for f in self.findings if f.fixed]

    def summary(self) -> str:
        """Say in a few sentences what was found and repaired.

        Returns:
            str: The finished text.
        """
        fixed, probs = self.fixes, self.problems
        if not fixed and not probs:
            return "Self-check passed: routing, learned shortcuts, modules, classifier and system health all fine."
        parts = []
        if fixed:
            parts.append(f"I fixed {len(fixed)} thing{'s' if len(fixed) != 1 else ''}: "
                         + "; ".join(f.text for f in fixed[:4]) + ".")
        if probs:
            parts.append(f"{len(probs)} need{'s' if len(probs) == 1 else ''} you: "
                         + "; ".join(f.text for f in probs[:4]) + ".")
        return "Self-check: " + " ".join(parts)

    def to_dict(self) -> dict:
        """Write it as a plain dictionary, so that it can be saved or sent.

        Returns:
            dict: The fields by name.
        """
        return {"ran_at": self.ran_at, "seconds": self.seconds, "findings": [asdict(f) for f in self.findings]}


def check_routing() -> list[Finding]:
    """The deterministic golden cases (no Ollama) must all still route correctly.

    Returns:
        list[Finding]: The deterministic golden cases (no Ollama) must all still route correctly.
    """
    import contextlib
    import io
    import sys
    import yaml
    sys.path.insert(0, str(PROJECT_ROOT))
    try:
        from scripts import eval_golden
    except Exception as exc:
        return [Finding("routing", "warn", f"the routing eval couldn't load ({type(exc).__name__})")]
    path = PROJECT_ROOT / "tests" / "golden" / "eval_set.yaml"
    if not path.exists():
        return [Finding("routing", "info", "no golden eval set to check against")]
    cases = [c for c in (yaml.safe_load(path.read_text(encoding="utf-8")) or []) if c.get("layer") == "deterministic"]
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        rows = eval_golden.run(cases, eval_golden.build_nlu(False), False)
        s = eval_golden.summarise(rows)
    acc = float(s.get("accuracy") or 0.0)
    if acc >= 1.0 and not s.get("false_write_rate"):
        return [Finding("routing", "info", f"{s.get('cases', len(cases))} routing cases all correct")]
    bad = [r for r in rows if not r.get("ok") and not r.get("unresolved")][:3]
    examples = ", ".join(f"\"{r.get('utterance')}\" went to {r.get('got') or r.get('intent_got') or '?'}" for r in bad)
    return [Finding("routing", "error", f"routing accuracy dropped to {acc:.0%}" + (f" ({examples})" if examples else ""))]


def check_learned(rectifier: Any) -> list[Finding]:
    """Remove learned shortcuts that clash with your aliases, point nowhere, or were corrected again since.

    Args:
        rectifier (Any): Corrects what was understood, from your corrections.

    Returns:
        list[Finding]: The entries, each a ``Finding``.
    """
    if rectifier is None:
        return []
    from core.intent_aliases import IntentAliasResolver
    from modules.hecate.intent_registry import ALL_INTENTS
    from core.self_improve import normalise
    learned = rectifier.learned()
    if not learned:
        return [Finding("learning", "info", "no learned shortcuts yet")]
    user = IntentAliasResolver(learned_path=None)
    wrong = {(normalise(r.get("query", "")), r.get("intent")) for r in rectifier._read_jsonl(rectifier.feedback_path)}
    drop, reasons = [], []
    for phrase, intent in learned.items():
        owner = user.resolve_result(phrase)
        if intent not in ALL_INTENTS:
            drop.append(phrase); reasons.append(f"'{phrase}' pointed to {intent}, which no longer exists")
        elif owner and owner["intent"] != intent:
            drop.append(phrase); reasons.append(f"'{phrase}' clashed with your own alias for {owner['intent']}")
        elif (phrase, intent) in wrong:
            drop.append(phrase); reasons.append(f"'{phrase}' was corrected again after I learned it")
    if not drop:
        return [Finding("learning", "info", f"{len(learned)} learned shortcut(s) all consistent")]
    rectifier.remove_learned(drop)
    return [Finding("learning", "warn", "removed shortcut " + r, fixed=True) for r in reasons]


def check_modules(orchestrator: Any) -> list[Finding]:
    """Registered intents whose module is loaded but refuses them (they'd be silently rerouted).

    Args:
        orchestrator (Any): The Hestia orchestrator.

    Returns:
        list[Finding]: Registered intents whose module is loaded but refuses them (they'd be
            silently rerouted).
    """
    if orchestrator is None:
        return []
    from modules.hecate.intent_registry import INTENT_MODULE_MAP, strip_module_prefix
    mods = getattr(orchestrator, "_modules", {}) or {}
    refused: dict[str, list[str]] = {}
    for intent, name in INTENT_MODULE_MAP.items():
        mod = mods.get(name)
        if mod is None:
            continue
        try:
            ok = mod.can_handle(strip_module_prefix(intent)) or mod.can_handle(intent)
        except Exception:
            ok = False
        if not ok:
            refused.setdefault(name, []).append(intent)
    if not refused:
        return [Finding("modules", "info", f"all {len(mods)} loaded modules accept their intents")]
    return [Finding("modules", "error", f"{name} refuses {len(v)} intent(s) routed to it ({', '.join(v[:3])})")
            for name, v in refused.items()]


def check_classifier(classifier: Any, labels_path: Path) -> list[Finding]:
    """Retrain when the model is missing or older than the correction labels.

    Args:
        classifier (Any): The fast classifier.
        labels_path (Path): The file with sentences that a person labelled.

    Returns:
        list[Finding]: The entries, each a ``Finding``.
    """
    if classifier is None or not getattr(classifier, "enabled", False):
        return [Finding("classifier", "info", "classifier is off")]
    model = Path(getattr(classifier, "model_path", ""))
    labels_mtime = labels_path.stat().st_mtime if labels_path.exists() else 0
    stale = (not model.exists()) or (labels_mtime and model.stat().st_mtime < labels_mtime)
    if not stale and getattr(classifier, "ready", False):
        return [Finding("classifier", "info", "classifier is up to date")]
    train = getattr(classifier, "train", None)
    if not callable(train):
        return [Finding("classifier", "warn", "the classifier is out of date and can't be retrained here")]
    import threading
    threading.Thread(target=train, daemon=True, name="selfcheck-retrain").start()
    why = "was missing" if not model.exists() else "was older than your corrections"
    return [Finding("classifier", "warn", f"retraining the intent classifier (it {why})", fixed=True)]


def check_health() -> list[Finding]:
    """Turn problems on the status page into findings.

    Returns:
        list[Finding]: The entries, each a ``Finding``.
    """
    out: list[Finding] = []
    try:
        from core import status
        for c in status.collect(probe_network=False):
            if c.state in ("warn", "fail", "error", "bad"):
                out.append(Finding("health", "error" if c.state in ("fail", "error", "bad") else "warn",
                                    f"{c.name}: {c.detail}" + (f" ({c.fix})" if c.fix else "")))
    except Exception as exc:
        out.append(Finding("health", "warn", f"the health checks couldn't run ({type(exc).__name__})"))
    try:
        from core.metrics import METRICS
        for p in METRICS.problems():
            if any(str(p) in f.text for f in out):                        # the health checks already report it
                continue
            out.append(Finding("modules", "warn", str(p)))
    except Exception:
        logger.debug("self-check: metrics unavailable", exc_info=True)
    return out or [Finding("health", "info", "system health checks fine")]


def run(*, orchestrator: Any = None, classifier: Any = None, rectifier: Any = None, routing: bool = True,
        report_path: Optional[Path] = DEFAULT_REPORT) -> Report:
    """Check routing, learning, storage and health, repair what can be repaired, and write a report.

    Args:
        orchestrator (Any): The Hestia orchestrator. Optional.
        classifier (Any): The fast classifier. Optional.
        rectifier (Any): Corrects what was understood, from your corrections. Optional.
        routing (bool): Whether to test the routing as well. Defaults to ``True``.
        report_path (Optional[Path]): The file with the report. Defaults to ``DEFAULT_REPORT``.

    Returns:
        Report: What was found.
    """
    t0 = time.perf_counter()
    findings: list[Finding] = []
    steps = [("routing", check_routing) if routing else None,
             ("learning", lambda: check_learned(rectifier)),
             ("modules", lambda: check_modules(orchestrator)),
             ("classifier", lambda: check_classifier(
                 classifier, getattr(rectifier, "labels_path", Path("data") / "classifier_labels.jsonl"))),
             ("health", check_health)]
    for step in steps:
        if step is None:
            continue
        name, fn = step
        try:
            findings.extend(fn())
        except Exception as exc:
            logger.warning("self-check step %s failed", name, exc_info=True)
            findings.append(Finding(name, "warn", f"the {name} check failed to run ({type(exc).__name__})"))
    report = Report(datetime.now(timezone.utc).isoformat(timespec="seconds"), round(time.perf_counter() - t0, 2),
                    findings)
    if report_path is not None:
        try:
            Path(report_path).parent.mkdir(parents=True, exist_ok=True)
            Path(report_path).write_text(json.dumps(report.to_dict(), indent=1), encoding="utf-8")
        except OSError:
            logger.debug("self-check: couldn't save the report", exc_info=True)
    return report


def last_report(report_path: Path = DEFAULT_REPORT) -> Optional[dict]:
    """Read the report of the last self-check.

    Args:
        report_path (Path): The file with the report. Defaults to ``DEFAULT_REPORT``.

    Returns:
        Optional[dict]: The report of the last self-check. None if ``(OSError, ValueError)`` is
            caught.
    """
    try:
        return json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
