# modules/soteria/sentry.py

[Source](../../../../modules/soteria/sentry.py) · [Index](../../README.md)

The guards that never sleep. None of them needs administrator rights, and none sends anything anywhere:

* false doors: ports that nobody has a reason to knock on. Whoever does is looking for a way in.
* false papers: documents that nobody has a reason to change. Ransomware changes them first or last.
* the seal: sensitive places of the system (accounts, certificates, proxy, hosts file, name servers), compared with before.
* the camera and the microphone: which program uses them, and since when.
* the way out: which programs talk to which addresses, and remote control programs that scammers like.

## Doors

```python
class Doors
```

Ports that nothing lives behind. A visitor gets no word, only a note.

### Doors.__init__

```python
__init__(tell: Callable[[str, int, int], None], clock: Callable[[], float]=time.time) -> None
```

Set up; nothing listens yet.

**Arguments**

- `tell` (`Callable[[str, int, int], None]`): Hears of a visitor: address, port, and how many of the doors it tried lately.
- `clock` (`Callable[[], float]`): The time; for tests. Defaults to ``time.time``.

### Doors.open

```python
open(addresses: Iterable[str], ports: Iterable[int]=tuple(DOORS)) -> list[int]
```

Open them.

**Arguments**

- `addresses` (`Iterable[str]`): This computer's own addresses at home.
- `ports` (`Iterable[int]`): The ports; those in use are left alone. Defaults to ``DOORS``.

**Returns**

- `list[int]`: Those that are open.

### Doors._wait

```python
_wait(s: socket.socket, own: str, port: int, stop: threading.Event) -> None
```

Wait behind one door.

**Arguments**

- `s` (`socket.socket`): It.
- `own` (`str`): This computer's address there.
- `port` (`int`): Its port.
- `stop` (`threading.Event`): Set when it closes.

### Doors.visit

```python
visit(address: str, port: int) -> None
```

Note a visitor, and speak up once an hour, or again when it tries many doors.

**Arguments**

- `address` (`str`): Who.
- `port` (`int`): Which door.

### Doors.close

```python
close() -> None
```

Close them all.

## _locked

```python
_locked(f: Callable) -> Callable
```

Run a method of the papers while holding their lock.

## Papers

```python
class Papers
```

Documents that nobody needs. When one changes, something is changing files that isn't you.

### Papers.__init__

```python
__init__(record: Any) -> None
```

Open the record of them.

**Arguments**

- `record` (`Any`): A JSON file.

### Papers.rows

```python
rows() -> dict[str, list]
```

Where they lie.

Say, for example: "show security changes" or "watch me@example.com for leaks".

**Returns**

- `dict[str, list]`: Path to size, time and fingerprint.

### Papers.lay

```python
lay(folders: Iterable[Path]) -> list[str]
```

Lay them out. A file of yours with the same name is never touched.

**Arguments**

- `folders` (`Iterable[Path]`): Where.

**Returns**

- `list[str]`: Their paths.

### Papers._keep

```python
_keep(rows: dict) -> None
```

Write the record.

**Arguments**

- `rows` (`dict`): It.

### Papers.look

```python
look() -> list[tuple[str, str]]
```

Which of them changed. Looking costs almost nothing: the content is only read when size or time differ.

**Returns**

- `list[tuple[str, str]]`: Path and "changed" or "gone".

### Papers.forget

```python
forget(paths: Iterable[str]) -> None
```

Leave some out of the record, after their alarm.

**Arguments**

- `paths` (`Iterable[str]`): They.

### Papers.remove

```python
remove() -> int
```

Take them away. One that was changed stays, for it may be evidence.

**Returns**

- `int`: How many are gone.

## Writers

```python
class Writers
```

Which programs write much, so that one that encrypts files can be found.

### Writers.__init__

```python
__init__() -> None
```

Begin with nothing.

### Writers.look

```python
look() -> None
```

Take the numbers; call it every few seconds.

### Writers.suspects

```python
suspects(least: float=1000000) -> list[dict]
```

Programs that write more than a megabyte a second and aren't known to do so.

**Arguments**

- `least` (`float`): Bytes a second. Defaults to a megabyte.

**Returns**

- `list[dict]`: ``pid``, ``name``, ``path``, ``rate`` and ``made``, the busiest first.

## freeze

```python
freeze(row: dict) -> bool
```

Stop a program where it stands. It loses nothing and can go on later.

**Arguments**

- `row` (`dict`): From ``Writers.suspects``.

**Returns**

- `bool`: Whether it stands still.

## thaw

```python
thaw(row: dict, end: bool=False) -> bool
```

Let a program go on, or end it.

**Arguments**

- `row` (`dict`): As for ``freeze``.
- `end` (`bool`): Whether to end it. Defaults to ``False``.

**Returns**

- `bool`: Whether that worked.

## seal

```python
seal(run: Optional[Callable[[str], dict]]=None, system: str='') -> dict[str, list[str]]
```

The sensitive places of the system as they are now.

**Arguments**

- `run` (`Optional[Callable[[str], dict]]`): Runs PowerShell; for tests. Optional.
- `system` (`str`): ``windows`` or another; found out when empty. Defaults to ``''``.

**Returns**

- `dict[str, list[str]]`: ``admins``, ``users``, ``roots``, ``proxy``, ``dns`` and ``hosts``.

## broken

```python
broken(before: dict, now: dict) -> list[tuple[str, bool]]
```

What was added to the sensitive places.

**Arguments**

- `before` (`dict`): The seal from before.
- `now` (`dict`): The seal now.

**Returns**

- `list[tuple[str, bool]]`: In words, and whether it is urgent.

## eyes

```python
eyes(run: Optional[Callable[[str], dict]]=None, system: str='') -> list[dict]
```

Which programs used the camera or the microphone, as Windows keeps it.

**Arguments**

- `run` (`Optional[Callable[[str], dict]]`): Runs PowerShell; for tests. Optional.
- `system` (`str`): ``windows`` or another; found out when empty. Defaults to ``''``.

**Returns**

- `list[dict]`: ``what``, ``app``, ``path``, ``now`` (it uses it right now) and ``at`` (when it last did), the latest first.

## remote_control

```python
remote_control() -> list[str]
```

Programs running now that let somebody else use this computer.

**Returns**

- `list[str]`: Their names.

## talking

```python
talking() -> list[dict]
```

Which programs hold connections to the internet right now.

**Returns**

- `list[dict]`: ``program``, ``path``, ``to`` (addresses) and ``ports``, the most talkative first.
