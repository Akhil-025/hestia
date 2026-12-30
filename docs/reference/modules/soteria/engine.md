# modules/soteria/engine.py

[Source](../../../../modules/soteria/engine.py) · [Index](../../README.md)

Soteria keeps your devices, your network and your privacy safe.

The rules it never breaks:

* Looking changes nothing. Every change is shown first and made only after your yes, and it is written down so that it can
  be undone. What needs administrator rights is asked once more by the system itself.
* On another computer it can only name a check from the fixed list in ``core/shield.py``. The person at that computer has
  to allow it once (``allow security``) and is asked again before each change.
* A request from Telegram or another device can look, but not change this computer, the filter's switch or the private network.
* It protects; it has no way to attack. It only looks at devices in your own network.

## SoteriaEngine

```python
class SoteriaEngine(Fortress, BaseModule)
```

The security module.

### SoteriaEngine.__init__

```python
__init__(config: Optional[dict]=None, store: Optional[Book]=None, own: Optional[shield.Shield]=None, filter: Optional[dns.Filter]=None, vpn: Optional[Vpn]=None, clock: Callable[[], float]=time.time) -> None
```

Create the module. Nothing listens and nothing is checked yet.

**Arguments**

- `config` (`Optional[dict]`): The ``soteria`` settings. Optional.
- `store` (`Optional[Book]`): Its records; ``data/soteria/book.db`` when omitted. Optional.
- `own` (`Optional[shield.Shield]`): The checks of this computer; for tests. Optional.
- `filter` (`Optional[dns.Filter]`): The filter; for tests. Optional.
- `vpn` (`Optional[Vpn]`): The private network; for tests. Optional.
- `clock` (`Callable[[], float]`): The time; for tests. Defaults to ``time.time``.

### SoteriaEngine._upstream

```python
_upstream() -> dns.Upstream
```

The resolvers from the config, or the built-in ones.

**Returns**

- `dns.Upstream`: What asks them.

### SoteriaEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Whether this module has an intent besides its skills.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.

**Returns**

- `bool`: Always False; the skills are in ``skills.py``.

### SoteriaEngine.query_destination_review

```python
query_destination_review(params: dict) -> dict
```

Whether something of a given kind needs a look before it goes somewhere.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### SoteriaEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer something that isn't a skill.

**Arguments**

- `intent` (`str`): What the request is about, such as ``chronos_set_reminder``.
- `entities` (`dict`): The request.
- `context` (`dict`): The conversation.

**Returns**

- `dict`: A reply that says what it can do.

### SoteriaEngine.setting

```python
setting(name: str, default: Any=None) -> Any
```

Something that was switched.

Say, for example: "set up a safe box" or "watch my network".

**Arguments**

- `name` (`str`): Its name.
- `default` (`Any`): When it was never set. Optional.

**Returns**

- `Any`: Its value.

### SoteriaEngine.set

```python
set(name: str, value: Any) -> None
```

Remember something that was switched.

**Arguments**

- `name` (`str`): Its name.
- `value` (`Any`): Its value.

### SoteriaEngine.alert

```python
alert(text: str, urgency: str='normal', kind: str='security') -> None
```

Tell you something without being asked.

**Arguments**

- `text` (`str`): The words.
- `urgency` (`str`): ``normal`` or ``urgent``. Defaults to ``'normal'``.
- `kind` (`str`): What it is about. Defaults to ``'security'``.

### SoteriaEngine.may_change

```python
may_change() -> None
```

Refuse a change that comes from elsewhere.

**Raises**

- `ValueError`: When the request doesn't come from this computer.

### SoteriaEngine.everyone

```python
everyone() -> list[dict]
```

This computer, the home network and every connected device.

**Returns**

- `list[dict]`: ``id``, ``name``, ``kind``, ``platform``, ``remote`` (the companion can check it) and ``online``.

### SoteriaEngine.one

```python
one(id: str) -> dict
```

A device by its id.

**Arguments**

- `id` (`str`): The number of the finding.

**Returns**

- `dict`: See ``everyone``.

**Raises**

- `ValueError`: When there is none.

### SoteriaEngine.look

```python
look(id: str, admin: bool=False) -> dict
```

Check a device now.

**Arguments**

- `id` (`str`): The device.
- `admin` (`bool`): On this computer, ask Windows for administrator rights to see everything. Defaults to ``False``.

**Returns**

- `dict`: See ``report``.

**Raises**

- `ValueError`: When it doesn't answer.

### SoteriaEngine._keep

```python
_keep(id: str, seen: dict) -> None
```

Remember what a check found.

**Arguments**

- `id` (`str`): The device.
- `seen` (`dict`): ``system`` and ``checks``.

### SoteriaEngine._errand

```python
_errand(d: dict, args: dict, wait: float) -> dict
```

Ask another computer's companion.

**Arguments**

- `d` (`dict`): The device.
- `args` (`dict`): What to do.
- `wait` (`float`): Seconds to wait.

**Returns**

- `dict`: Its answer.

**Raises**

- `ValueError`: When it refuses or doesn't answer.

### SoteriaEngine._home

```python
_home() -> list[dict]
```

What can be measured about the home network.

**Returns**

- `list[dict]`: ``id``, ``state`` and ``value``.

### SoteriaEngine.report

```python
report(id: str) -> dict
```

What is known about a device: the last check, the guide and what you ticked off.

**Arguments**

- `id` (`str`): The device.

**Returns**

- `dict`: ``id``, ``name``, ``kind``, ``system``, ``at`` (0 when never checked), ``score`` (None when nothing is known), ``rows`` and ``can`` (Soteria can make changes there).

### SoteriaEngine.tick

```python
tick(id: str, check: str, done: bool=True) -> dict
```

Note that you did something by hand, or that you know what was found and it is fine.

**Arguments**

- `id` (`str`): The device.
- `check` (`str`): The point.
- `done` (`bool`): False takes it back. Defaults to ``True``.

**Returns**

- `dict`: The point.

**Raises**

- `ValueError`: When there is no such point, or it is one Soteria measures and changes itself.

### SoteriaEngine.plan

```python
plan(id: str, level: str='standard', only: Optional[list[str]]=None, leave: Optional[list[str]]=None) -> list[dict]
```

The changes that would make a device safer. Nothing is changed.

**Arguments**

- `id` (`str`): The device.
- `level` (`str`): ``standard`` or ``maximum``. Defaults to ``'standard'``.
- `only` (`Optional[list[str]]`): Just these checks. Optional.
- `leave` (`Optional[list[str]]`): Not these. Optional.

**Returns**

- `list[dict]`: Rows of ``report``.

### SoteriaEngine.change

```python
change(id: str, ids: list[str]) -> list[dict]
```

Make changes that you said yes to.

**Arguments**

- `id` (`str`): The device.
- `ids` (`list[str]`): The checks to put right.

**Returns**

- `list[dict]`: For each: ``id``, ``title``, ``done``, ``ok``, ``number`` and ``error``.

**Raises**

- `ValueError`: When it can't be done there.

### SoteriaEngine.changes

```python
changes(id: str='') -> list[dict]
```

What was changed and not undone, newest first.

Say, for example: "show security changes".

**Arguments**

- `id` (`str`): One device; all when empty. Defaults to ``''``.

**Returns**

- `list[dict]`: ``id`` (the change's number for you), ``name`` (the device), ``check``, ``title``, ``number`` (on that device) and ``at``.

### SoteriaEngine.undo

```python
undo(numbers: list[int]) -> list[dict]
```

Put changes back.

**Arguments**

- `numbers` (`list[int]`): The numbers from ``changes``.

**Returns**

- `list[dict]`: For each: ``title``, ``done`` and ``error``.

**Raises**

- `ValueError`: When there is no such change.

### SoteriaEngine.in_time

```python
in_time(work: Callable[[], Any], say: Callable[[Any], str], wait: float=25.0) -> Optional[Any]
```

Do something that may wait for a question on a screen. If it takes long, tell you when it is done.

**Arguments**

- `work` (`Callable[[], Any]`): What to do.
- `say` (`Callable[[Any], str]`): Turns its result into words.
- `wait` (`float`): Seconds to wait here. Defaults to ``25.0``.

**Returns**

- `Optional[Any]`: The result, or None when it goes on in the background.

**Raises**

- `ValueError`: When the work was refused.

### SoteriaEngine.lists

```python
lists() -> list[str]
```

The block lists in use.

**Returns**

- `list[str]`: Their short names.

### SoteriaEngine.lasting

```python
lasting(ip: str) -> str
```

A name for an address that stays the same when the router gives out new ones.

**Arguments**

- `ip` (`str`): The address.

**Returns**

- `str`: The hardware address, or the address itself.

### SoteriaEngine.called

```python
called(mac: str, ip: str='') -> str
```

What a device in the network is called.

Say, for example: "protect the tablet for my children" or "who is on my wifi".

**Arguments**

- `mac` (`str`): Its hardware address.
- `ip` (`str`): Its address. Defaults to ``''``.

**Returns**

- `str`: Your name for it, the connected device's name, or its address.

### SoteriaEngine.addresses

```python
addresses() -> list[str]
```

This computer's addresses that home devices can reach.

**Returns**

- `list[str]`: This computer's addresses that home devices can reach.

### SoteriaEngine._rules

```python
_rules() -> None
```

Give the filter your rules and its lists.

### SoteriaEngine.filter_on

```python
filter_on(port: int=0) -> list[tuple[str, int]]
```

Start the filter.

**Arguments**

- `port` (`int`): Another port; the config's when 0. Defaults to ``0``.

**Returns**

- `list[tuple[str, int]]`: Where it listens.

**Raises**

- `ValueError`: When another program has the port.

### SoteriaEngine.let_in

```python
let_in(on: bool) -> None
```

Let home devices through this computer's firewall to the filter, or not. Windows asks for permission.

**Arguments**

- `on` (`bool`): Let them in.

**Raises**

- `ValueError`: When it was refused.

### SoteriaEngine.filter_off

```python
filter_off() -> None
```

Stop the filter.

### SoteriaEngine.router_steps

```python
router_steps() -> str
```

How to point the router at the filter.

**Returns**

- `str`: How to point the router at the filter.

### SoteriaEngine.begin_filter

```python
begin_filter() -> dict
```

Fetch the lists, start the filter and let the home network in. You said yes to this.

**Returns**

- `dict`: ``bad``, the lists that couldn't be fetched, and ``size``.

### SoteriaEngine.begin_vpn

```python
begin_vpn(at: str='') -> str
```

Set the private network up and start it. You said yes to this.

**Arguments**

- `at` (`str`): How devices reach this computer from outside; from the config, as before, or found out when empty. Defaults to ``''``.

**Returns**

- `str`: The address in use.

**Raises**

- `ValueError`: When the address can't be found out.

### SoteriaEngine.vpn_device

```python
vpn_device(name: str, everything: bool=False, out: bool=False) -> bool
```

Let a device into the private network or take its key away, and let WireGuard read that. You said yes to this.

**Arguments**

- `name` (`str`): The device.
- `everything` (`bool`): All its traffic goes through your home. Defaults to ``False``.
- `out` (`bool`): Take it out. Defaults to ``False``.

**Returns**

- `bool`: Always True.

**Raises**

- `ValueError`: When WireGuard hasn't read the change.

### SoteriaEngine.rule

```python
rule(what: str, site: str) -> str
```

Allow or block a site from now on.

**Arguments**

- `what` (`str`): ``allow``, ``block`` or ``forget``.
- `site` (`str`): The site.

**Returns**

- `str`: The site as it was understood.

### SoteriaEngine.device_rule

```python
device_rule(what: str, mac: str, on: bool) -> None
```

Leave a device alone, or give it no addresses at all.

**Arguments**

- `what` (`str`): ``free`` or ``cut``.
- `mac` (`str`): The device.
- `on` (`bool`): On or off.

### SoteriaEngine.flush

```python
flush() -> None
```

Add the filter's numbers to today's record.

### SoteriaEngine.numbers

```python
numbers(days: int=1) -> dict
```

What the filter did.

Say, for example: "block ads on my wifi".

**Arguments**

- `days` (`int`): The last days, today included. Defaults to ``1``.

**Returns**

- `dict`: ``asked``, ``blocked``, ``groups``, ``names`` and ``by`` (device name to its numbers).

### SoteriaEngine.around_filter

```python
around_filter() -> list[str]
```

Devices that are on the network but haven't asked the filter for a day.

**Returns**

- `list[str]`: Their names; empty while the filter has run for less than an hour.

### SoteriaEngine.see_network

```python
see_network(sweep: bool=True) -> tuple[list[dict], list[dict]]
```

Look who is there, and remember them.

**Arguments**

- `sweep` (`bool`): Say hello to every address first. Defaults to ``True``.

**Returns**

- `tuple[list[dict], list[dict]]`: Everyone there now, and those seen for the first time. The first look makes everybody known.

### SoteriaEngine.find_member

```python
find_member(words: str) -> dict
```

The device in the network that some words mean.

**Arguments**

- `words` (`str`): An address, a hardware address or a name.

**Returns**

- `dict`: ``mac``, ``ip`` and ``name``.

**Raises**

- `ValueError`: When none or several fit.

### SoteriaEngine.watch

```python
watch() -> None
```

Look at the network for the background watch and speak up when something is new or wrong.

### SoteriaEngine.joined

```python
joined(device: Any) -> None
```

A device was connected to Hestia: offer to look at it.

**Arguments**

- `device` (`Any`): The device that joined.

### SoteriaEngine.start

```python
start() -> None
```

Go on with what you switched on before. Main calls this in the one process that does background work.

### SoteriaEngine.stop

```python
stop() -> None
```

Stop everything.

### SoteriaEngine._due

```python
_due(what: str, every: float, first: float=0.0) -> bool
```

Whether something should be done again.

**Arguments**

- `what` (`str`): Its name.
- `every` (`float`): Seconds between two times.
- `first` (`float`): Seconds to wait after the start. Defaults to ``0.0``.

**Returns**

- `bool`: True if so; then it counts as done.

### SoteriaEngine.background

```python
background() -> None
```

Do what is due: the filter's lists and addresses, the network, this computer's state and new autostarts.

### SoteriaEngine._compare

```python
_compare() -> None
```

Check this computer and speak up when something that was fine isn't any more.

### SoteriaEngine._new_starts

```python
_new_starts() -> None
```

Speak up about programs that start by themselves since the last look.

### SoteriaEngine.dashboard_data

```python
dashboard_data() -> dict
```

Everything the page shows.

**Returns**

- `dict`: ``devices``, ``filter``, ``network``, ``vpn``, ``changes``, ``quarantine`` and ``watch``.
