# core/timers.py

[Source](../../../core/timers.py) · [Index](../README.md)

Timers, stopwatches and countdowns.

Timers ring on the second (their own thread each, not the 30-second reminder poll) and are saved to disk, so a
timer still rings after a restart; one that ran out while Hestia was off is announced as such. A stopwatch keeps
laps. Countdowns are named dates ("my thesis defence, 20 January") you can ask about by name.

## say_duration

```python
say_duration(seconds: float) -> str
```

Write a duration in words, such as "2 minutes 30 seconds".

**Arguments**

- `seconds` (`float`): Duration in seconds.

**Returns**

- `str`: A duration in words.

## _atomic_write

```python
_atomic_write(path: Path, data) -> None
```

Save JSON without ever leaving half a file.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `data`: Input data.

## Timer

```python
class Timer
```

Timer record.

### Timer.left

```python
left(now: float) -> float
```

The seconds that are left; a paused timer stands still.

**Arguments**

- `now` (`float`): Current time (injectable for tests).

**Returns**

- `float`: The seconds that are left; a paused timer stands still.

## TimerBoard

```python
class TimerBoard
```

Running timers. *notify(text)* announces one that finished.

### TimerBoard.__init__

```python
__init__(path: Optional[str | Path], notify: Callable[[str], None], clock: Callable[[], float]=time.time, arm: bool=True) -> None
```

Initialise the ``TimerBoard``.

**Arguments**

- `path` (`Optional[str | Path]`): Filesystem path to work on.
- `notify` (`Callable[[str], None]`): Gets the messages.
- `clock` (`Callable[[], float]`): Clock function returning the current time. Defaults to ``time.time``.
- `arm` (`bool`): Whether timers ring by themselves; tests switch that off. Defaults to
  ``True``.

### TimerBoard._load

```python
_load() -> None
```

Read the timers, and note those that ended while Hestia was off.

### TimerBoard._save

```python
_save() -> None
```

Save the timers.

### TimerBoard._safe_notify

```python
_safe_notify(text: str) -> None
```

Announce something; an error in the voice doesn't stop the timers.

**Arguments**

- `text` (`str`): The text to work on.

### TimerBoard._arm

```python
_arm(t: Timer) -> None
```

Let a timer ring when its time is over.

**Arguments**

- `t` (`Timer`): The timer.

### TimerBoard._ring

```python
_ring(tid: int) -> None
```

Announce that a timer is over, and forget it.

**Arguments**

- `tid` (`int`): The number of the timer.

### TimerBoard.ring_due

```python
ring_due() -> list[Timer]
```

Ring every timer whose time has come (for callers that don't use threads, and for tests).

**Returns**

- `list[Timer]`: The entries, each a ``Timer``.

### TimerBoard.start

```python
start(seconds: float, label: str='') -> Timer
```

Start a timer.

**Arguments**

- `seconds` (`float`): Duration in seconds.
- `label` (`str`): Label text. Defaults to ``''``.

**Returns**

- `Timer`: The ``Timer``.

### TimerBoard.list

```python
list() -> list[Timer]
```

The timers, the next one first.

**Returns**

- `list[Timer]`: The timers, the next one first.

### TimerBoard.find

```python
find(hint: str='') -> list[Timer]
```

Find timers by the words you use for them.

**Arguments**

- `hint` (`str`): How you named the timer. Defaults to ``''``.

**Returns**

- `list[Timer]`: The entries, each a ``Timer``.

### TimerBoard.cancel

```python
cancel(t: Timer) -> None
```

Stop a timer.

**Arguments**

- `t` (`Timer`): The timer.

### TimerBoard.extend

```python
extend(t: Timer, seconds: float) -> Timer
```

Give a timer more time.

**Arguments**

- `t` (`Timer`): The timer.
- `seconds` (`float`): Duration in seconds.

**Returns**

- `Timer`: A timer more time.

### TimerBoard.pause

```python
pause(t: Timer) -> Timer
```

Halt a timer and keep the time that is left.

**Arguments**

- `t` (`Timer`): The timer.

**Returns**

- `Timer`: The ``Timer``.

### TimerBoard.resume

```python
resume(t: Timer) -> Timer
```

Let a halted timer go on.

**Arguments**

- `t` (`Timer`): The timer.

**Returns**

- `Timer`: The ``Timer``.

### TimerBoard.close

```python
close() -> None
```

Stop all timers without ringing.

## Stopwatch

```python
class Stopwatch
```

Stopwatch record.

### Stopwatch.running

```python
running() -> bool
```

Whether the stopwatch runs.

**Returns**

- `bool`: True if the stopwatch runs, otherwise False.

### Stopwatch.elapsed

```python
elapsed() -> float
```

The seconds measured so far, without the pauses.

**Returns**

- `float`: The seconds measured so far, without the pauses.

### Stopwatch.start

```python
start() -> None
```

Start the stopwatch; nothing happens when it runs already.

### Stopwatch.stop

```python
stop() -> float
```

Halt the stopwatch.

**Returns**

- `float`: The number.

### Stopwatch.lap

```python
lap() -> tuple[int, float, float]
```

Note a lap, with its own time and the total.

**Returns**

- `tuple[int, float, float]`: The values, in a fixed order: ``int``, ``float``, ``float``.

### Stopwatch.reset

```python
reset() -> None
```

Set the stopwatch back to zero.

## say_clock

```python
say_clock(seconds: float) -> str
```

Write a duration as on a stopwatch.

**Arguments**

- `seconds` (`float`): Duration in seconds.

**Returns**

- `str`: A duration as on a stopwatch.

## CountdownBoard

```python
class CountdownBoard
```

Named dates: 'count down to my thesis defence on 20 January'.

### CountdownBoard.__init__

```python
__init__(path: Optional[str | Path]) -> None
```

Initialise the ``CountdownBoard``.

**Arguments**

- `path` (`Optional[str | Path]`): Filesystem path to work on.

### CountdownBoard._key

```python
_key(name: str) -> str
```

Write the name of an occasion without "my" or "the", so that it is found again.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: The name of an occasion without "my" or "the", so that it is found again.

### CountdownBoard.add

```python
add(name: str, when: date) -> str
```

Save a day to count down to.

**Arguments**

- `name` (`str`): Name to use.
- `when` (`date`): When it should happen.

**Returns**

- `str`: The text.

### CountdownBoard.remove

```python
remove(name: str) -> Optional[str]
```

Remove a day to count down to.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[str]`: The finished text.

### CountdownBoard.match

```python
match(name: str) -> Optional[str]
```

Find the saved day that your words mean.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[str]`: The saved day that your words mean. None if ``not key``.

### CountdownBoard.date_of

```python
date_of(name: str) -> Optional[date]
```

The day of an occasion.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `Optional[date]`: The day of an occasion.

### CountdownBoard.items

```python
items() -> list[tuple[str, date]]
```

All occasions, the nearest first.

**Returns**

- `list[tuple[str, date]]`: All occasions, the nearest first.

### CountdownBoard._save

```python
_save() -> None
```

Save the days to count down to.
