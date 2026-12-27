# core/consensus.py

[Source](../../../core/consensus.py) · [Index](../README.md)

core/consensus.py  (tension surfacing)

Sometimes two of Hestia's own modules would advise opposite things: Apollo's
data says "rest" (short sleep, low mood) while Artemis says "push" (a habit
streak about to break). Left alone, whichever module answers just answers, and
the user never learns the advice conflicts.

This layer notices that and *says so*. It never overrides or rewrites a
module's answer: it only appends a short note after it, explaining which
signals disagree and why. It is deliberately small:

- a fixed, weighted rule set (no LLM, so it is predictable and testable);
- it only runs on a short whitelist of intents where the conflict matters;
- it needs a real signal on *both* sides before it says anything;
- a config kill switch (``consensus.enabled: false``) stops it being attached.

## ConsensusEngine

```python
class ConsensusEngine
```

Detect and describe disagreement between Apollo and Artemis signals.

### ConsensusEngine.__init__

```python
__init__(apollo: Optional[Any]=None, artemis: Optional[Any]=None, intents: Optional[Iterable[str]]=None, enabled: bool=True, rest_threshold: float=REST_THRESHOLD, push_threshold: float=PUSH_THRESHOLD) -> None
```

Initialise the ``ConsensusEngine``.

**Arguments**

- `apollo` (`Optional[Any]`): The Apollo health engine. Optional.
- `artemis` (`Optional[Any]`): The Artemis habit engine. Optional.
- `intents` (`Optional[Iterable[str]]`): For which requests this is done. Optional.
- `enabled` (`bool`): Whether this is switched on. Defaults to ``True``.
- `rest_threshold` (`float`): Below which certainty nothing is said. Defaults to
  ``REST_THRESHOLD``.
- `push_threshold` (`float`): From which certainty Hestia speaks up by herself. Defaults to
  ``PUSH_THRESHOLD``.

### ConsensusEngine.rest_signals

```python
rest_signals(now: Optional[datetime]=None) -> list[dict[str, Any]]
```

Signs from Apollo that you need rest.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[dict[str, Any]]`: Signs from Apollo that you need rest.

### ConsensusEngine.push_signals

```python
push_signals(now: Optional[datetime]=None) -> list[dict[str, Any]]
```

Signs from Artemis that something needs doing.

**Arguments**

- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `list[dict[str, Any]]`: Signs from Artemis that something needs doing.

### ConsensusEngine.evaluate

```python
evaluate(signals: list[dict[str, Any]]) -> Optional[dict[str, Any]]
```

Weigh the signals for rest against those for effort, and say whether they disagree.

**Arguments**

- `signals` (`list[dict[str, Any]]`): What the modules say.

**Returns**

- `Optional[dict[str, Any]]`: A dictionary with ``rest``, ``push``, ``rest_weight`` and
  ``push_weight``. None if ``rest_w < self.rest_threshold or push_w <
  self.push_threshold``.

### ConsensusEngine.describe

```python
describe(tension: dict[str, Any]) -> str
```

Say in words what speaks for rest and what for effort.

**Arguments**

- `tension` (`dict[str, Any]`): Where the modules disagree.

**Returns**

- `str`: The text.

### ConsensusEngine.note_for

```python
note_for(intent: str, now: Optional[datetime]=None) -> Optional[str]
```

The disagreement note for *intent*, or None (disabled, not
whitelisted, or no genuine conflict).

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `Optional[str]`: The disagreement note for *intent*, or None (disabled, not whitelisted,
  or no genuine conflict).

### ConsensusEngine.annotate

```python
annotate(intent: str, text: str, now: Optional[datetime]=None) -> str
```

Append the note to *text* when there is one. Never alters *text*
itself, and never raises.

**Arguments**

- `intent` (`str`): Intent name.
- `text` (`str`): The text.
- `now` (`Optional[datetime]`): Current time (injectable for tests). Optional.

**Returns**

- `str`: The text.
