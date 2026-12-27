# modules/soteria/bubble.py

[Source](../../../../modules/soteria/bubble.py) · [Index](../../README.md)

A wall round this computer, in four strengths, made of the firewall that the system has already (Windows Firewall, or nftables
on Linux). Nothing of yours is changed for good: all rules carry one name, the state from before is kept, and "open the bubble"
puts it back.

* ``guard``: nobody gets in but your own devices to Hestia, and the ways worms and spies use are shut in both directions.
* ``tunnel``: nothing leaves except through an encrypted tunnel. When the tunnel breaks, the internet stops instead of leaking.
* ``lockdown``: everything is shut. Only programs you let through reach the internet.
* ``isolation``: no traffic at all, in or out, for a while.

The last three come on trial or for a time. The system itself takes them back when that is over, also if Hestia isn't running.

## _coded

```python
_coded(d: Any) -> str
```

Data for PowerShell that can't be read as code.

**Arguments**

- `d` (`Any`): It.

**Returns**

- `str`: An expression that gives the data back.

## own

```python
own() -> list[str]
```

The programs that Hestia runs as: Python, and the one behind it when it lives in an environment of its own.

**Returns**

- `list[str]`: Full paths.

## windows

```python
windows(level: str, before: list[dict], port: int, programs: Iterable[str]=(), tunnel: str='', adapter: str='', dns: bool=False, until: float=0.0) -> str
```

The PowerShell that raises a level, or takes the bubble away.

**Arguments**

- `level` (`str`): Of ``LEVELS``; "" opens the bubble.
- `before` (`list[dict]`): The firewall as it was before the first level; empty to read it now.
- `port` (`int`): Hestia's own port, which your home may reach.
- `programs` (`Iterable[str]`): Full paths that may go out in a lockdown. Defaults to none.
- `tunnel` (`str`): The folder of the tunnel's program. Defaults to ``''``.
- `adapter` (`str`): The name of its adapter. Defaults to ``''``.
- `dns` (`bool`): Whether questions for addresses may only go to your own network. Defaults to ``False``.
- `until` (`float`): When the system takes it back, in seconds since 1970; 0 for never. Defaults to ``0.0``.

**Returns**

- `str`: The script; it leaves ``before`` and ``error`` in ``$J``.

## linux

```python
linux(level: str, port: int, adapter: str='', endpoint: str='', dns: bool=False, until: float=0.0) -> str
```

The same as a shell script for nftables. A program can't be told apart there, so a lockdown lets the web and names through.

**Arguments**

- `level` (`str`): Of ``LEVELS``; "" opens the bubble.
- `port` (`int`): Hestia's own port.
- `adapter` (`str`): The tunnel's interface. Defaults to ``''``.
- `endpoint` (`str`): Address and port of the tunnel's other end, such as "1.2.3.4:51820". Defaults to ``''``.
- `dns` (`bool`): Whether questions for addresses stay at home. Defaults to ``False``.
- `until` (`float`): When the system takes it back; 0 for never. Defaults to ``0.0``.

**Returns**

- `str`: The script.

## Bubble

```python
class Bubble
```

Raises the wall, remembers how it was before, and opens it again.

### Bubble.__init__

```python
__init__(folder: Any, port: int=5000, system: str='', run: Optional[Callable[[str], dict]]=None, clock: Callable[[], float]=time.time) -> None
```

Open its record.

**Arguments**

- `folder` (`Any`): Where it is kept.
- `port` (`int`): Hestia's own port. Defaults to ``5000``.
- `system` (`str`): ``windows``, ``linux`` or ``mac``; found out when empty. Defaults to ``''``.
- `run` (`Optional[Callable[[str], dict]]`): Runs a script with administrator rights; for tests. Optional.
- `clock` (`Callable[[], float]`): The time; for tests. Defaults to ``time.time``.

### Bubble.state

```python
state() -> dict
```

The level and since when. A level whose time is over counts as gone, for the system has taken it back.

**Returns**

- `dict`: ``level`` ("" when open), ``at``, ``until``, ``trial``, ``before`` and ``programs``.

### Bubble._save

```python
_save(s: dict) -> None
```

Keep the record.

**Arguments**

- `s` (`dict`): It.

### Bubble.programs

```python
programs() -> list[str]
```

What may go out in a lockdown: Hestia, Ollama, the browsers here and what you added.

**Returns**

- `list[str]`: Full paths.

### Bubble.let

```python
let(program: str, out: bool=True) -> str
```

Put a program on the list for a lockdown, or take it off.

**Arguments**

- `program` (`str`): Its full path.
- `out` (`bool`): False takes it off. Defaults to ``True``.

**Returns**

- `str`: The path.

**Raises**

- `ValueError`: When it isn't a program.

### Bubble.tunnel

```python
tunnel() -> tuple[str, str, str]
```

The tunnel that is there.

**Returns**

- `tuple[str, str, str]`: Its name, the folder of its program (or the other end, on Linux) and its adapter; empty when there is none.

### Bubble.raise_to

```python
raise_to(level: str, minutes: float=0, trial: bool=False, dns: bool=False) -> dict
```

Raise a level. You said yes to this.

**Arguments**

- `level` (`str`): Of ``LEVELS``.
- `minutes` (`float`): How long; 0 for as long as you want. Defaults to ``0``.
- `trial` (`bool`): Whether it goes unless you say "keep it". Defaults to ``False``.
- `dns` (`bool`): Whether questions for addresses stay at home. Defaults to ``False``.

**Returns**

- `dict`: The state.

**Raises**

- `ValueError`: When it can't be done here; nothing is changed then.

### Bubble.keep

```python
keep() -> dict
```

Keep a level that was on trial.

**Returns**

- `dict`: The state.

**Raises**

- `ValueError`: When none is.

### Bubble.open

```python
open() -> None
```

Take the bubble away and put the firewall back as it was.

**Raises**

- `ValueError`: When the system refuses.

### Bubble._do

```python
_do(text: str) -> dict
```

Run a script.

**Arguments**

- `text` (`str`): It.

**Returns**

- `dict`: What it said.

**Raises**

- `ValueError`: When it failed.
