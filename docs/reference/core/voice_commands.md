# core/voice_commands.py

[Source](../../../core/voice_commands.py) · [Index](../README.md)

Local control phrases for the voice pipeline — handled before NLU.

These are commands *about the assistant's own voice behaviour* rather than
requests for any module, so they are matched here with strict, anchored
patterns instead of being routed through the LLM classifier (which would be
slow, and would occasionally decide "repeat that" is a chat message):

* ``repeat``          — "repeat that", "say it again", "what did you say"
* ``dnd_on``          — "do not disturb", "mute notifications for 30 minutes"
* ``dnd_off``         — "resume notifications", "turn off do not disturb"
* ``dnd_status``      — "is do not disturb on"
* ``set_sensitivity`` — "I'm in a noisy room", "wake word sensitivity quiet"

Matching is deliberately conservative: the *whole* utterance must be the
command (after lower-casing and stripping punctuation and a trailing
"please"). "Can you repeat that recipe for pancakes" is NOT a repeat
command; it goes to the normal pipeline.

## VoiceCommand

```python
class VoiceCommand
```

Voice command record.

## _normalise

```python
_normalise(text: str) -> str
```

Write what was said without marks and polite words, for comparing.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `str`: The cleaned value.

## parse_duration_minutes

```python
parse_duration_minutes(phrase: str) -> Optional[float]
```

Parse "30 minutes", "an hour", "half an hour", "1 hour 30 minutes",
"two hours" into minutes. Returns None if nothing usable is found.

**Arguments**

- `phrase` (`str`): What you said.

**Returns**

- `Optional[float]`: The parsed duration minutes.

## parse_voice_command

```python
parse_voice_command(text: str) -> Optional[VoiceCommand]
```

Return the VoiceCommand *text* is, or None if it's an ordinary query.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `Optional[VoiceCommand]`: The parsed voice command.
