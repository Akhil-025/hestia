# modules/aeolus/engine.py

[Source](../../../../modules/aeolus/engine.py) · [Index](../../README.md)

Aeolus runs the house: it controls and watches devices, runs automations, and explains electricity, water, air and
security. Home Assistant does the talking to devices (``bridge.py``); a device without it can be added by hand so its
electricity still counts.

* A command runs at once and is checked afterwards. Unlocking, opening a garage, gate or door, and turning an alarm or
  siren off always need a yes, tied to what you were shown by a one-time token, and can't be put in an automation.
* While Hestia runs, a watcher looks at the house every few seconds. It records readings, runs automations here on this
  laptop, and raises alerts for leaks, smoke and gas, devices that stop answering, and unusual use.
* Someone you gave limited access can only control what you allowed.

## _ok

```python
_ok(text: str, **data: Any) -> dict
```

A reply.

**Arguments**

- `text` (`str`): What to say.
- `**data` (`Any`): Structured details.

**Returns**

- `dict`: The response envelope.

## _list

```python
_list(names: list[str], most: int=8) -> str
```

Names in a sentence.

**Arguments**

- `names` (`list[str]`): The names.
- `most` (`int`): How many to write out. Defaults to ``8``.

**Returns**

- `str`: Such as ``A, B and C``.

## AeolusEngine

```python
class AeolusEngine(BaseModule)
```

The smart home module.

### AeolusEngine.__init__

```python
__init__(store: Optional[HomeStore]=None, hubs: Optional[list[HomeAssistant]]=None, config: Optional[dict]=None, clock: Callable[[], datetime]=datetime.now) -> None
```

Create the module.

**Arguments**

- `store` (`Optional[HomeStore]`): Records; in memory when omitted. Optional.
- `hubs` (`Optional[list[HomeAssistant]]`): One per property; read from *config* when omitted. Optional.
- `config` (`Optional[dict]`): The ``aeolus`` settings. Optional.
- `clock` (`Callable[[], datetime]`): The time now; for tests. Defaults to ``datetime.now``.

### AeolusEngine._from_config

```python
_from_config() -> list[HomeAssistant]
```

The properties in the config.

**Returns**

- `list[HomeAssistant]`: Their hubs.

### AeolusEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Whether this module has the intent.

**Arguments**

- `intent` (`str`): Intent name, with or without the ``aeolus_`` prefix.

**Returns**

- `bool`: True if so.

### AeolusEngine.home

```python
home() -> str
```

The property in use.

**Returns**

- `str`: Its name.

### AeolusEngine._connected

```python
_connected(home: str) -> bool
```

Whether a property has a hub address.

**Arguments**

- `home` (`str`): The property.

**Returns**

- `bool`: True if so.

### AeolusEngine.devices

```python
devices(home: Optional[str]=None) -> list[Device]
```

The property's devices, with your names, rooms and hand-added devices.

**Arguments**

- `home` (`Optional[str]`): The property; the one in use when omitted. Optional.

**Returns**

- `list[Device]`: The property's devices, with your names, rooms and hand-added devices.

**Raises**

- `HomeError`: If the hub can't be reached.

### AeolusEngine._tell_router

```python
_tell_router(devices: Optional[list[Device]]=None) -> None
```

Give the router the names in use.

**Arguments**

- `devices` (`Optional[list[Device]]`): The devices just read. Optional.

### AeolusEngine._house

```python
_house(devices: list[Device], home: Optional[str]=None) -> House
```

The house as it is now, for judging statements.

**Arguments**

- `devices` (`list[Device]`): Its devices.
- `home` (`Optional[str]`): The property. Optional.

**Returns**

- `House`: The state.

### AeolusEngine._near

```python
_near(devices: list[Device], home: str) -> Optional[bool]
```

Whether your own device was last seen at home, for a hub that tracks nobody.

**Arguments**

- `devices` (`list[Device]`): The devices to choose from.
- `home` (`str`): The property.

**Returns**

- `Optional[bool]`: None when unknown.

### AeolusEngine.query_endpoint_capabilities

```python
query_endpoint_capabilities(params: dict) -> dict
```

Home devices that can be seen, with their state and its age.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### AeolusEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Answer a request.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): ``raw_query``; for a confirmed command also its token.
- `context` (`dict`): Conversation context, unused.

**Returns**

- `dict`: The response envelope.

### AeolusEngine._empty

```python
_empty() -> bool
```

Whether there is no house yet: nothing connected and no device added by hand.

**Returns**

- `bool`: Whether it is so.

### AeolusEngine._unknown

```python
_unknown(text: str) -> dict
```

Say that the request wasn't understood.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `dict`: The reply.

### AeolusEngine._limited

```python
_limited() -> Optional[dict]
```

The limits of whoever is asking.

**Returns**

- `Optional[dict]`: Their ``kinds`` and ``homes``, or None for full access.

### AeolusEngine._pick

```python
_pick(devices: list[Device], c: dict, groups: dict) -> list[Device]
```

The devices for a command, or a helpful error.

**Arguments**

- `devices` (`list[Device]`): Every device.
- `c` (`dict`): The command.
- `groups` (`dict`): Your groups.

**Returns**

- `list[Device]`: At least one device.

**Raises**

- `ValueError`: If nothing fits, or it isn't clear which.

### AeolusEngine._do_control

```python
_do_control(req: Request) -> dict
```

Carry out commands, now or later.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: What happened, or the question for a sensitive command.

### AeolusEngine._approve

```python
_approve(token: str, confirmed: bool) -> dict
```

Carry out a sensitive command you approved, once.

**Arguments**

- `token` (`str`): Its token.
- `confirmed` (`bool`): Whether the orchestrator got your yes.

**Returns**

- `dict`: What happened.

### AeolusEngine._carry_out

```python
_carry_out(plan: list[dict], devices: list[Device]) -> dict
```

Run commands whose devices are settled, and schedule the later ones.

**Arguments**

- `plan` (`list[dict]`): Commands with ``ids``.
- `devices` (`list[Device]`): The devices to choose from.

**Returns**

- `dict`: What happened.

### AeolusEngine._needs_running

```python
_needs_running() -> str
```

A warning when nothing watches the house.

**Returns**

- `str`: The warning, or empty.

### AeolusEngine._send

```python
_send(c: dict, hit: list[Device], home: Optional[str]=None, check: bool=True) -> tuple[bool, str]
```

Do one command on some devices and look whether it worked.

**Arguments**

- `c` (`dict`): The command.
- `hit` (`list[Device]`): The devices.
- `home` (`Optional[str]`): The property. Optional.
- `check` (`bool`): Read the state back. Defaults to ``True``.

**Returns**

- `tuple[bool, str]`: Whether all of them did it, and what to say.

### AeolusEngine._state

```python
_state(d: Device) -> str
```

A device's state in words.

**Arguments**

- `d` (`Device`): The device.

**Returns**

- `str`: Such as ``on at 40%``.

### AeolusEngine._do_status

```python
_do_status(req: Request) -> dict
```

Say what state something is in.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The state.

### AeolusEngine._one

```python
_one(devices: list[Device], text: str) -> Device
```

The single device some words mean.

**Arguments**

- `devices` (`list[Device]`): The devices to choose from.
- `text` (`str`): The words.

**Returns**

- `Device`: The device.

**Raises**

- `ValueError`: If there is none, or more than one.

### AeolusEngine._do_devices

```python
_do_devices(req: Request) -> dict
```

Look after the list of devices, rooms and groups.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### AeolusEngine._pair

```python
_pair(tech: str) -> dict
```

Open the hub for a new device.

**Arguments**

- `tech` (`str`): The technology, or empty.

**Returns**

- `dict`: What to do.

### AeolusEngine._do_firmware

```python
_do_firmware(req: Request) -> dict
```

List or install device updates.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### AeolusEngine._do_automation

```python
_do_automation(req: Request) -> dict
```

Create, pause, resume, delete or run an automation.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### AeolusEngine._create

```python
_create(said: str, spec: dict) -> dict
```

Check an automation against the real house and save it.

**Arguments**

- `said` (`str`): Your words.
- `spec` (`dict`): The automation.

**Returns**

- `dict`: What it will do.

### AeolusEngine._say_action

```python
_say_action(a: dict) -> str
```

An action in words.

**Arguments**

- `a` (`dict`): The action.

**Returns**

- `str`: The words.

### AeolusEngine._conflicts

```python
_conflicts() -> list[str]
```

Automations that work against each other.

**Returns**

- `list[str]`: One line per problem.

### AeolusEngine._do_automation_list

```python
_do_automation_list(req: Request) -> dict
```

List automations, what they did, or how they clash.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: A dictionary with the details.

### AeolusEngine._run_actions

```python
_run_actions(auto: dict, actions: list[dict], devices: list[Device]) -> tuple[bool, str]
```

Do an automation's actions up to its next wait, and keep the rest for later.

**Arguments**

- `auto` (`dict`): The automation; ``id`` 0 for a timer.
- `actions` (`list[dict]`): What is left to do.
- `devices` (`list[Device]`): The property's devices.

**Returns**

- `tuple[bool, str]`: Whether it worked, and what happened.

### AeolusEngine.start

```python
start() -> None
```

Start watching the house in the background. Main calls this in the one process that does background work.

### AeolusEngine.stop

```python
stop() -> None
```

Stop watching.

### AeolusEngine.tick

```python
tick() -> None
```

Look at every property once: record, run what is due, and raise alerts.

### AeolusEngine._later

```python
_later(row: dict, home: str) -> None
```

Go on with a sequence whose wait is over.

**Arguments**

- `row` (`dict`): The waiting sequence.
- `home` (`str`): The property.

### AeolusEngine._watch

```python
_watch(home: str) -> None
```

Look at one property.

**Arguments**

- `home` (`str`): The property.

### AeolusEngine._automations

```python
_automations(home: str, devices: list[Device], house: House, last: datetime, now: datetime, sun: dict, blinks: list[Device]) -> None
```

Run the automations whose moment has come.

**Arguments**

- `home` (`str`): The property.
- `devices` (`list[Device]`): Its devices.
- `house` (`House`): Its state.
- `last` (`datetime`): The previous look.
- `now` (`datetime`): This look.
- `sun` (`dict`): Sunrise and sunset.
- `blinks` (`list[Device]`): Detectors that changed and changed back since the previous look.

### AeolusEngine._alert

```python
_alert(text: str, urgency: str, kind: str, key: str='', every: float=0.0) -> None
```

Tell you something, not more often than allowed.

**Arguments**

- `text` (`str`): The message.
- `urgency` (`str`): ``normal``, ``high`` or ``urgent``.
- `kind` (`str`): What it is about.
- `key` (`str`): Messages with the same key are held back. Defaults to ``''``.
- `every` (`float`): Seconds between two of them. Defaults to ``0.0``.

### AeolusEngine._watch_dangers

```python
_watch_dangers(home: str, devices: list[Device], stamp: float) -> None
```

Alert on leaks, smoke and gas, and on devices that stopped answering.

**Arguments**

- `home` (`str`): The property.
- `devices` (`list[Device]`): Its devices.
- `stamp` (`float`): The time now.

### AeolusEngine._hourly

```python
_hourly(home: str, devices: list[Device], now: datetime) -> None
```

Slower checks: use far above normal, a night-long water flow, devices needing care, and housekeeping.

**Arguments**

- `home` (`str`): The property.
- `devices` (`list[Device]`): Its devices.
- `now` (`datetime`): The time.

### AeolusEngine._span

```python
_span(text: str) -> tuple[float, float, str]
```

A period in words as two times.

**Arguments**

- `text` (`str`): Such as "last week"; today when empty.

**Returns**

- `tuple[float, float, str]`: From, to, and how to name it.

### AeolusEngine._tariff

```python
_tariff() -> Any
```

The price of electricity.

**Returns**

- `Any`: A price, or slabs; None when unknown.

### AeolusEngine._money

```python
_money(kwh: float) -> str
```

The cost of some electricity in words.

**Arguments**

- `kwh` (`float`): Units.

**Returns**

- `str`: Such as ``, about ₹120``; empty without a price.

### AeolusEngine._no_meter

```python
_no_meter(what: str) -> dict
```

Say that nothing measures something.

**Arguments**

- `what` (`str`): What is missing.

**Returns**

- `dict`: The reply.

### AeolusEngine._do_energy

```python
_do_energy(req: Request) -> dict
```

Answer about electricity.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The answer.

### AeolusEngine._do_water

```python
_do_water(req: Request) -> dict
```

Answer about water.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The answer.

### AeolusEngine._do_environment

```python
_do_environment(req: Request) -> dict
```

Read the indoor sensors.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The readings.

### AeolusEngine._remark

```python
_remark(d: Device) -> str
```

A short remark on a reading outside the usual limits.

**Arguments**

- `d` (`Device`): The sensor.

**Returns**

- `str`: The remark, or empty.

### AeolusEngine._do_presence

```python
_do_presence(req: Request) -> dict
```

Say who is home or whether a room is in use.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The answer.

### AeolusEngine._do_security

```python
_do_security(req: Request) -> dict
```

Report on locks, doors, alarms and cameras, or take a picture.

Say, for example: "is my home secure".

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The report.

### AeolusEngine._do_insights

```python
_do_insights(req: Request) -> dict
```

Suggest automations and savings, and point out unusual use and devices needing care.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The findings.

### AeolusEngine._saving

```python
_saving(m: Meters, devices: list[Device]) -> list[str]
```

Ways to use less electricity, from what was measured.

**Arguments**

- `m` (`Meters`): The meters.
- `devices` (`list[Device]`): The devices to choose from.

**Returns**

- `list[str]`: The ideas.

### AeolusEngine._do_connection

```python
_do_connection(req: Request) -> dict
```

Check the hub and the devices' connections.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The state.

### AeolusEngine._do_properties

```python
_do_properties(req: Request) -> dict
```

Switch between homes, and manage who may control what.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The reply.

### AeolusEngine.dashboard_data

```python
dashboard_data() -> dict
```

Everything the home page shows, for the web UI.

**Returns**

- `dict`: ``home``, ``rooms``, ``energy``, ``air``, ``security``, ``automations``, ``people`` and ``trend``;
  ``error`` when the house can't be reached.

### AeolusEngine._do_dashboard

```python
_do_dashboard(req: Request) -> dict
```

Sum the house up, or show how something changed over time.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: The summary.

### AeolusEngine._trend

```python
_trend(req: Request) -> dict
```

How one sensor changed over days.

**Arguments**

- `req` (`Request`): The request.

**Returns**

- `dict`: One line per day.
