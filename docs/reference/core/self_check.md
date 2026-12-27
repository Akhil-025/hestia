# core/self_check.py

[Source](../../../core/self_check.py) · [Index](../README.md)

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

## Finding

```python
class Finding
```

Finding record.

## Report

```python
class Report
```

Report record.

### Report.problems

```python
problems() -> list[Finding]
```

The findings that still need attention.

**Returns**

- `list[Finding]`: The findings that still need attention.

### Report.fixes

```python
fixes() -> list[Finding]
```

The findings that were repaired.

**Returns**

- `list[Finding]`: The findings that were repaired.

### Report.summary

```python
summary() -> str
```

Say in a few sentences what was found and repaired.

**Returns**

- `str`: The finished text.

### Report.to_dict

```python
to_dict() -> dict
```

Write it as a plain dictionary, so that it can be saved or sent.

**Returns**

- `dict`: The fields by name.

## check_routing

```python
check_routing() -> list[Finding]
```

The deterministic golden cases (no Ollama) must all still route correctly.

**Returns**

- `list[Finding]`: The deterministic golden cases (no Ollama) must all still route correctly.

## check_learned

```python
check_learned(rectifier: Any) -> list[Finding]
```

Remove learned shortcuts that clash with your aliases, point nowhere, or were corrected again since.

**Arguments**

- `rectifier` (`Any`): Corrects what was understood, from your corrections.

**Returns**

- `list[Finding]`: The entries, each a ``Finding``.

## check_modules

```python
check_modules(orchestrator: Any) -> list[Finding]
```

Registered intents whose module is loaded but refuses them (they'd be silently rerouted).

**Arguments**

- `orchestrator` (`Any`): The Hestia orchestrator.

**Returns**

- `list[Finding]`: Registered intents whose module is loaded but refuses them (they'd be
  silently rerouted).

## check_classifier

```python
check_classifier(classifier: Any, labels_path: Path) -> list[Finding]
```

Retrain when the model is missing or older than the correction labels.

**Arguments**

- `classifier` (`Any`): The fast classifier.
- `labels_path` (`Path`): The file with sentences that a person labelled.

**Returns**

- `list[Finding]`: The entries, each a ``Finding``.

## check_health

```python
check_health() -> list[Finding]
```

Turn problems on the status page into findings.

**Returns**

- `list[Finding]`: The entries, each a ``Finding``.

## run

```python
run(*, orchestrator: Any=None, classifier: Any=None, rectifier: Any=None, routing: bool=True, report_path: Optional[Path]=DEFAULT_REPORT) -> Report
```

Check routing, learning, storage and health, repair what can be repaired, and write a report.

**Arguments**

- `orchestrator` (`Any`): The Hestia orchestrator. Optional.
- `classifier` (`Any`): The fast classifier. Optional.
- `rectifier` (`Any`): Corrects what was understood, from your corrections. Optional.
- `routing` (`bool`): Whether to test the routing as well. Defaults to ``True``.
- `report_path` (`Optional[Path]`): The file with the report. Defaults to ``DEFAULT_REPORT``.

**Returns**

- `Report`: What was found.

## last_report

```python
last_report(report_path: Path=DEFAULT_REPORT) -> Optional[dict]
```

Read the report of the last self-check.

**Arguments**

- `report_path` (`Path`): The file with the report. Defaults to ``DEFAULT_REPORT``.

**Returns**

- `Optional[dict]`: The report of the last self-check. None if ``(OSError, ValueError)`` is
  caught.
