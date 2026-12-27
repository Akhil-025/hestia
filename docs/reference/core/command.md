# core/command.py

[Source](../../../core/command.py) · [Index](../README.md)

The command centre (``/command``): every device and how it is, what the phone measured, this computer, protection, the network,
the house, what Hestia is working on, your day and what needs your attention, on one page that keeps itself up to date.

It only gathers what the modules know already. A part that fails is left out and named; it never takes the page down.

## Centre

```python
class Centre
```

Gathers the page, and keeps the slow parts for a while.

### Centre.__init__

```python
__init__(ui: Any) -> None
```

Set up.

**Arguments**

- `ui` (`Any`): The web UI.

### Centre._slow

```python
_slow(name: str, seconds: float, fn: Callable[[], Any], first: Any=None) -> Any
```

Something that takes long: give the last answer and get a new one in the background.

**Arguments**

- `name` (`str`): Its name.
- `seconds` (`float`): How long an answer is good.
- `fn` (`Callable[[], Any]`): Gets it.
- `first` (`Any`): What to give before there is an answer. Optional.

**Returns**

- `Any`: The last answer.

### Centre.computer

```python
computer() -> dict
```

The computer Hestia runs on.

**Returns**

- `dict`: Processor, memory, disk, battery, temperature, graphics card and how long it has been on.

### Centre.devices

```python
devices() -> list[dict]
```

Every connected device with its state, its score and, for a phone, its day.

**Returns**

- `list[dict]`: Those in use first.

### Centre.modules

```python
modules() -> list[dict]
```

Which modules run.

**Returns**

- `list[dict]`: ``name``, ``about`` and ``on``.

### Centre.health

```python
health() -> list[dict]
```

Hestia's own checks that aren't fine.

**Returns**

- `list[dict]`: ``name``, ``status`` and ``detail``.

### Centre.day

```python
day() -> dict
```

Today's overview, as on the Today page.

**Returns**

- `dict`: See ``core.web_dashboard.build_today``.

### Centre.network

```python
network() -> Optional[dict]
```

The home network as Soteria last saw it. Nothing is scanned for this.

**Returns**

- `Optional[dict]`: How many devices were there lately and when, the filter's numbers and the private network.

### Centre.work

```python
work() -> Optional[dict]
```

What runs in the background.

**Returns**

- `Optional[dict]`: Jobs, workflows and whether everything is stopped.

### Centre.latest

```python
latest() -> list[dict]
```

The last things that happened.

**Returns**

- `list[dict]`: ``text``, ``module`` and ``at``.

### Centre.attention

```python
attention(d: dict) -> list[dict]
```

What you should look at, the worst first.

**Arguments**

- `d` (`dict`): The rest of the page.

**Returns**

- `list[dict]`: ``text``, ``level`` (``bad`` or ``look``) and ``href``.

### Centre.everything

```python
everything() -> dict
```

The whole page.

**Returns**

- `dict`: Its parts; ``errors`` names those that failed.

## register

```python
register(ui: Any) -> None
```

Add the page.

**Arguments**

- `ui` (`Any`): The web UI.
