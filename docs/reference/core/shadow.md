# core/shadow.py

[Source](../../../core/shadow.py) · [Index](../README.md)

Shadow mode for new intent handlers: route to the new handler
but also run the old path, log both outputs, and diff them before switching.

A rule names one NLU intent, the *candidate* handler (module + intent) that is
meant to replace whatever Hecate would have chosen (the *baseline*), and a mode:

``shadow``  The baseline answers you. The candidate runs in the background on
            the same input; only the comparison is recorded. (Start here.)
``canary``  The candidate answers you. The baseline runs in the background and
            is compared. (Next step, once ``shadow`` agrees.)
``live``    The candidate answers; nothing is compared. (Promoted.)

THE SAFETY RULE
---------------
Shadow and canary run BOTH handlers for one request. A handler that writes
(logs an expense, sends an email, sets a reminder) would do its work twice.
So a rule may only use ``shadow``/``canary`` if it declares ``read_only: true``,
asserting that both the baseline and the candidate only read. A rule that
doesn't is rejected at load time and listed in ``ShadowRules.rejected``; it is
never silently run unsafely. Nothing here can verify that claim for you.

What "agree" means
------------------
Replies are compared as normalised text with ``difflib``: identical, or a
similarity ratio at/above ``similarity`` (default 0.85), counts as agreement.
That is a text comparison, not a judgement that the two answers are equally
good: a candidate can agree with a wrong baseline. ``verdict`` therefore says
"ready to promote" only when enough comparisons exist, agreement is high and
the candidate never errored; a human still flips the mode.

Records go to ``logs/shadow.jsonl`` (rotating); ``python main.py
--shadow-report`` prints the summary.

Config::

    shadow:
      enabled: true
      rules:
        - name: weather_v2
          intent: get_weather
          candidate: {module: chronos, intent: get_weather_v2}
          mode: shadow
          read_only: true
          min_samples: 20
          agreement: 0.9

## _norm

```python
_norm(text: str) -> str
```

Write a text without capitals and double spaces, for comparing.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: A text without capitals and double spaces.

## compare_replies

```python
compare_replies(a: str, b: str, similarity: float=DEFAULT_SIMILARITY) -> dict
```

Compare two reply strings. ``agree`` is identical-or-similar.

**Arguments**

- `a` (`str`): The first answer.
- `b` (`str`): The second answer.
- `similarity` (`float`): From which likeness two answers count as equal. Defaults to
  ``DEFAULT_SIMILARITY``.

**Returns**

- `dict`: A dictionary with ``identical``, ``similarity`` and ``agree``.

## ShadowRule

```python
class ShadowRule
```

Shadow rule record.

## ShadowRules

```python
class ShadowRules
```

Validated rules from config; invalid ones are kept in ``rejected``.

### ShadowRules.__init__

```python
__init__(rules: Optional[list]=None, enabled: bool=True) -> None
```

Initialise the ``ShadowRules``.

**Arguments**

- `rules` (`Optional[list]`): Rules to apply. Optional.
- `enabled` (`bool`): Whether this is switched on. Defaults to ``True``.

### ShadowRules.from_config

```python
from_config(cfg: Optional[dict]) -> 'ShadowRules'
```

Build an instance from config.

**Arguments**

- `cfg` (`Optional[dict]`): Configuration mapping.

**Returns**

- `'ShadowRules'`: An instance from config.

### ShadowRules._add

```python
_add(raw: Any) -> None
```

Add a rule, and keep the reason when it can't be used.

**Arguments**

- `raw` (`Any`): The rule from the settings.

### ShadowRules.rule_for

```python
rule_for(intent: str) -> Optional[ShadowRule]
```

Find the comparison that is set up for an intent.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `Optional[ShadowRule]`: The comparison that is set up for an intent. None if ``not
  self.enabled``.

### ShadowRules.rules

```python
rules() -> list[ShadowRule]
```

All comparisons that are set up.

**Returns**

- `list[ShadowRule]`: All comparisons that are set up.

## ShadowRecorder

```python
class ShadowRecorder
```

Runs the off-path handler, compares, and writes one JSON line each.

### ShadowRecorder.__init__

```python
__init__(rules: ShadowRules, log_path: 'str | Path'='logs/shadow.jsonl', runner: Optional[Callable]=None, synchronous: bool=False) -> None
```

Initialise the ``ShadowRecorder``.

**Arguments**

- `rules` (`ShadowRules`): Rules to apply.
- `log_path` (`'str | Path'`): The file to write to. Defaults to ``'logs/shadow.jsonl'``.
- `runner` (`Optional[Callable]`): Runs the second method. Optional.
- `synchronous` (`bool`): Whether to compare at once instead of in the background; for tests.
  Defaults to ``False``.

### ShadowRecorder._open_log

```python
_open_log() -> None
```

Open the log of comparisons when the first one is written.

### ShadowRecorder.set_runner

```python
set_runner(runner: Callable) -> None
```

Set how a module is asked for its second answer.

**Arguments**

- `runner` (`Callable`): Runs the second method.

### ShadowRecorder.observe

```python
observe(rule: ShadowRule, *, query: str, entities: dict, context: dict, served_by: str, served_target: tuple, served_text: str, served_ms: float, other_target: tuple) -> None
```

Run *other_target* off-path and record how it compares to what was served.

**Arguments**

- `rule` (`ShadowRule`): The rule to apply.
- `query` (`str`): The user's query.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).
- `served_by` (`str`): What gave the answer.
- `served_target` (`tuple`): Where the request was sent.
- `served_text` (`str`): What was answered.
- `served_ms` (`float`): How long that took, in milliseconds.
- `other_target` (`tuple`): Where the second method would have sent it.

### ShadowRecorder._write

```python
_write(record: dict) -> None
```

Write one comparison to the log; a failure never stops Hestia.

**Arguments**

- `record` (`dict`): The record to work on.

### ShadowRecorder.records

```python
records() -> list[dict]
```

Read all comparisons that were made.

**Returns**

- `list[dict]`: All comparisons that were made.

### ShadowRecorder.report

```python
report() -> dict[str, dict]
```

Per-rule statistics from the log.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

### ShadowRecorder.disagreements

```python
disagreements(rule: Optional[str]=None, limit: int=10) -> list[dict]
```

List the latest cases in which the two answers differed.

**Arguments**

- `rule` (`Optional[str]`): The rule to apply. Optional.
- `limit` (`int`): Maximum number of items to return. Defaults to ``10``.

**Returns**

- `list[dict]`: The latest cases in which the two answers differed.

### ShadowRecorder.summary

```python
summary() -> str
```

Report each comparison: how often the answers agree and which was faster.

**Returns**

- `str`: The text.
