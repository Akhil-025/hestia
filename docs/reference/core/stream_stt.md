# core/stream_stt.py

[Source](../../../core/stream_stt.py) · [Index](../README.md)

Shows what you say while you are still speaking. Whisper only reads whole recordings, so the growing recording is read again
and again; words that two readings in a row agree on are taken as certain, and the rest may still change.

## agreed

```python
agreed(a: list[str], b: list[str]) -> int
```

How many words two readings share from the start.

**Arguments**

- `a` (`list[str]`): One reading.
- `b` (`list[str]`): The next.

**Returns**

- `int`: The number; capitals and punctuation don't count.

## Stream

```python
class Stream
```

One sentence as it is spoken.

### Stream.__init__

```python
__init__(read: Callable[[Any], str]) -> None
```

Start listening.

**Arguments**

- `read` (`Callable[[Any], str]`): Turns the recording so far into words.

### Stream.feed

```python
feed(audio: Any) -> tuple[str, str]
```

Read the recording again.

**Arguments**

- `audio` (`Any`): Everything said so far.

**Returns**

- `tuple[str, str]`: The certain words and those that may still change.
