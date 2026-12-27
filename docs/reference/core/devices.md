# core/devices.py

[Source](../../../core/devices.py) · [Index](../README.md)

The hub that all your devices connect to. Hestia runs in one place; a phone, tablet, TV, laptop or desktop is a
*device* with its own key, which you can take away at any time.

Three kinds of key ("scope"):

* ``owner``  a browser of yours: everything Hestia's page can do.
* ``tv``     a screen others can see: only the TV page (time, weather, today, what you put on it).
* ``sync``   the companion program on another computer, or an automation on a phone: hands in readings and files and
  fetches its own errands. It can't read anything about you. ``ask`` adds asking questions ("Hey Siri, ask Hestia").

A new device joins with a code: eight letters, ten minutes, one use, and few wrong tries. Only a hash of each key is
kept. A device never opens a port: it asks the hub for errands, so it works behind any router.

## Device

```python
class Device
```

One device.

### Device.trusted

```python
trusted() -> bool
```

Whether you let it change the computer Hestia runs on, as if you sat in front of it.

**Returns**

- `bool`: True if so.

### Device.companion

```python
companion() -> bool
```

Whether the companion program runs on it, so that it can carry out errands.

**Returns**

- `bool`: True if so.

### Device.public

```python
public(now: float) -> dict
```

What the devices page shows.

**Arguments**

- `now` (`float`): The time.

**Returns**

- `dict`: The device without its key or push address.

### Device.online

```python
online(now: float) -> bool
```

Whether it was heard from just now.

**Arguments**

- `now` (`float`): The time.

**Returns**

- `bool`: True within two minutes.

## _hash

```python
_hash(token: str) -> str
```

What is kept of a key or code.

**Arguments**

- `token` (`str`): The key.

**Returns**

- `str`: Its SHA-256.

## plain_code

```python
plain_code(text: str) -> str
```

A code as typed, without spaces, dashes and lower case.

**Arguments**

- `text` (`str`): What was typed.

**Returns**

- `str`: A code as typed, without spaces, dashes and lower case.

## shown_code

```python
shown_code(code: str) -> str
```

A code with a dash in the middle.

**Arguments**

- `code` (`str`): Eight characters.

**Returns**

- `str`: Such as ``K7QP-3MXA``.

## safe_name

```python
safe_name(name: str) -> str
```

A file name without folders or characters Windows refuses.

**Arguments**

- `name` (`str`): The name a device gave.

**Returns**

- `str`: A file name without folders or characters Windows refuses.

## DeviceHub

```python
class DeviceHub
```

Knows every device, and passes readings, files, errands and notifications between them.

### DeviceHub.__init__

```python
__init__(folder: str='data/devices', config: Optional[dict]=None, push: Any=None, clock: Callable[[], float]=time.time) -> None
```

Open the hub.

**Arguments**

- `folder` (`str`): Where devices and their files are kept. Defaults to ``'data/devices'``.
- `config` (`Optional[dict]`): The ``devices:`` section. Optional.
- `push` (`Any`): A ``core.web_push.WebPush``, or None without notifications.
- `clock` (`Callable[[], float]`): The time. Defaults to the system's.

### DeviceHub.new_code

```python
new_code(scope: str='owner', name: str='') -> str
```

Make a code that lets one device join.

**Arguments**

- `scope` (`str`): What the device may do. Defaults to ``'owner'``.
- `name` (`str`): A name for it, or empty to let it choose. Defaults to ``''``.

**Returns**

- `str`: A code that lets one device join.

**Raises**

- `ValueError`: For an unknown scope.

### DeviceHub._save_code

```python
_save_code(code: str, scope: str, name: str='', screen: str='') -> None
```

Keep a code's hash until it runs out. It is in the database so that ``scripts/devices.py`` can make one too.

**Arguments**

- `code` (`str`): The pairing code.
- `scope` (`str`): What it gives.
- `name` (`str`): The device's name. Defaults to ``''``.
- `screen` (`str`): The hash of a waiting TV's secret. Defaults to ``''``.

### DeviceHub._forget_codes

```python
_forget_codes() -> None
```

Drop codes that ran out.

### DeviceHub._may_try

```python
_may_try(who: str) -> None
```

Limit guesses: ten in ten minutes from one address, sixty from all together.

**Arguments**

- `who` (`str`): The address.

**Raises**

- `PermissionError`: After too many.

### DeviceHub.claim

```python
claim(code: str, name: str, kind: str, platform: str='', who: str='') -> tuple[Device, str]
```

Join with a code.

**Arguments**

- `code` (`str`): As typed.
- `name` (`str`): What the device calls itself.
- `kind` (`str`): ``phone``, ``tablet``, ``tv``, ``laptop``, ``desktop`` or ``other``.
- `platform` (`str`): Its system. Defaults to ``''``.
- `who` (`str`): Its address, for the limit on guesses. Defaults to ``''``.

**Returns**

- `tuple[Device, str]`: The device and its key, which is not kept.

**Raises**

- `PermissionError`: For a wrong or old code.

### DeviceHub.add

```python
add(name: str, kind: str, scope: str, platform: str='') -> tuple[Device, str]
```

Register a device.

**Arguments**

- `name` (`str`): Its name; made unique.
- `kind` (`str`): Its kind.
- `scope` (`str`): What it may do.
- `platform` (`str`): Its system. Defaults to ``''``.

**Returns**

- `tuple[Device, str]`: The device and its key.

### DeviceHub.begin_screen

```python
begin_screen(who: str='') -> dict
```

A TV asks to join: it shows a code, and you approve it from a device that is already connected.

**Arguments**

- `who` (`str`): Its address. Defaults to ``''``.

**Returns**

- `dict`: ``code`` to show and ``secret`` to ask with.

### DeviceHub.approve_screen

```python
approve_screen(code: str, name: str='TV') -> bool
```

Let the TV that shows a code join.

**Arguments**

- `code` (`str`): The code on its screen.
- `name` (`str`): What to call it. Defaults to ``'TV'``.

**Returns**

- `bool`: Whether a TV was waiting with it.

### DeviceHub.finish_screen

```python
finish_screen(secret: str) -> Optional[tuple[Device, str]]
```

The TV asks whether it was approved.

**Arguments**

- `secret` (`str`): From ``begin_screen``.

**Returns**

- `Optional[tuple[Device, str]]`: The device and its key, once; None while waiting.

**Raises**

- `PermissionError`: When the code ran out.

### DeviceHub._row

```python
_row(r: tuple) -> Device
```

A database row as a device.

**Arguments**

- `r` (`tuple`): The row.

**Returns**

- `Device`: The device.

### DeviceHub.devices

```python
devices() -> list[Device]
```

Every device, most recently seen first.

**Returns**

- `list[Device]`: Every device, most recently seen first.

### DeviceHub.get

```python
get(device: str) -> Optional[Device]
```

One device.

**Arguments**

- `device` (`str`): Its id.

**Returns**

- `Optional[Device]`: The device.

### DeviceHub.authenticate

```python
authenticate(token: str) -> Optional[Device]
```

Who holds a key.

**Arguments**

- `token` (`str`): The key.

**Returns**

- `Optional[Device]`: The device, or None.

### DeviceHub.update

```python
update(device: str, *, name: Optional[str]=None, notify: Optional[bool]=None, info: Optional[dict]=None, push: Optional[dict]=None, kind: Optional[str]=None) -> None
```

Change what is known about a device.

**Arguments**

- `device` (`str`): Its id.
- `name` (`Optional[str]`): A new name. Optional.
- `notify` (`Optional[bool]`): Whether it gets notifications. Optional.
- `info` (`Optional[dict]`): Facts to add. Optional.
- `push` (`Optional[dict]`): Its push subscription; empty to forget it. Optional.
- `kind` (`Optional[str]`): A better idea of what it is. Optional.

### DeviceHub.remove

```python
remove(device: str) -> bool
```

Take a device's key away and forget what it handed in. Files you received from it stay.

**Arguments**

- `device` (`str`): Its id.

**Returns**

- `bool`: Whether it existed.

### DeviceHub._learn_names

```python
_learn_names() -> None
```

Tell the phrase matcher which names exist.

### DeviceHub.match

```python
match(words: str, companion: bool=False) -> list[Device]
```

The devices some words mean.

**Arguments**

- `words` (`str`): Such as "phone", "work laptop" or "Pixel".
- `companion` (`bool`): Only those that can carry out errands. Defaults to ``False``.

**Returns**

- `list[Device]`: Exact names first, then a kind; most recently seen first.

### DeviceHub.save_contact

```python
save_contact(name: str, number: str) -> bool
```

Keep someone's phone number, for calls and texts from a phone that can't look it up itself.

**Arguments**

- `name` (`str`): The name.
- `number` (`str`): The phone number.

**Returns**

- `bool`: Whether it looked like one.

### DeviceHub.import_contacts

```python
import_contacts(card: str) -> int
```

Read the contacts a phone shares as a vCard file.

**Arguments**

- `card` (`str`): The file's text.

**Returns**

- `int`: How many had a number.

### DeviceHub.number_of

```python
number_of(who: str) -> tuple[str, str]
```

Someone's number.

**Arguments**

- `who` (`str`): A name, or a number itself.

**Returns**

- `tuple[str, str]`: The full name and the number.

**Raises**

- `ValueError`: When it isn't known or several fit.

### DeviceHub.on_reading

```python
on_reading(what: str, sink: Callable[[Device, Any], Any]) -> None
```

Say where one kind of reading belongs.

**Arguments**

- `what` (`str`): Such as ``steps`` or ``location``.
- `sink` (`Callable[[Device, Any], Any]`): Takes the device and the value.

### DeviceHub.report

```python
report(device: Device, data: dict) -> dict
```

Take in what a device measured.

**Arguments**

- `device` (`Device`): The device that reports.
- `data` (`dict`): Readings, ``location`` (``lat`` and ``lon``), ``day`` for daily ones, and facts such as ``model``.

**Returns**

- `dict`: ``kept`` and ``ignored`` names.

### DeviceHub._take_days

```python
_take_days(device: Device, rows: Any) -> int
```

Take in whole days: figures and the time in each app.

**Arguments**

- `device` (`Device`): The device that reports.
- `rows` (`Any`): A list of days: ``day``, any of ``DAILY`` and ``apps`` (``id``, ``name``, ``minutes``, ``opened``).

**Returns**

- `int`: How many days were usable.

### DeviceHub.days

```python
days(device: str, since: str, until: str='9999') -> dict[str, dict[str, float]]
```

A device's figures by day.

**Arguments**

- `device` (`str`): Its id.
- `since` (`str`): The first day, as YYYY-MM-DD.
- `until` (`str`): The last day. Defaults to no end.

**Returns**

- `dict[str, dict[str, float]]`: Day to figures, oldest first.

### DeviceHub.apps

```python
apps(device: str, since: str, until: str='9999') -> list[dict]
```

The time in each app, the longest first.

**Arguments**

- `device` (`str`): Its id.
- `since` (`str`): The first day.
- `until` (`str`): The last day. Defaults to no end.

**Returns**

- `list[dict]`: ``app``, ``name``, ``minutes`` and ``opened``.

### DeviceHub._keep

```python
_keep(device: str, what: str, value: float, now: float) -> None
```

Store a reading, unless the same value was stored within the last hour.

**Arguments**

- `device` (`str`): The device's id.
- `what` (`str`): The reading.
- `value` (`float`): Its value.
- `now` (`float`): The time.

### DeviceHub.readings

```python
readings(device: str, what: str, since: float=0.0) -> list[tuple[float, float]]
```

The history of one reading.

**Arguments**

- `device` (`str`): The device's id.
- `what` (`str`): The reading.
- `since` (`float`): From when. Defaults to ``0.0``.

**Returns**

- `list[tuple[float, float]]`: Time and value, oldest first.

### DeviceHub._pass_on

```python
_pass_on(what: str, device: Device, value: Any) -> None
```

Hand a reading to the module it belongs to.

**Arguments**

- `what` (`str`): The reading.
- `device` (`Device`): Where it came from.
- `value` (`Any`): Its value.

### DeviceHub._battery

```python
_battery(device: Device, facts: dict) -> None
```

Warn once when a battery is nearly empty.

**Arguments**

- `device` (`Device`): The device that reports.
- `facts` (`dict`): What it just reported.

### DeviceHub._wake

```python
_wake() -> None
```

Wake everything that waits for news.

### DeviceHub.ask

```python
ask(device: Device, action: str, args: Optional[dict]=None, wait: float=20.0, keep: float=120.0) -> dict
```

Give a companion an errand and wait for the result.

**Arguments**

- `device` (`Device`): The device that reports.
- `action` (`str`): One of ``ACTIONS``.
- `args` (`Optional[dict]`): Its details. Optional.
- `wait` (`float`): Seconds to wait. Defaults to ``20.0``.
- `keep` (`float`): Seconds after which the errand is dropped if the device never asked for it. Defaults to ``120.0``.

**Returns**

- `dict`: ``state`` (``done``, ``failed`` or ``waiting``) and ``result``.

**Raises**

- `ValueError`: For an unknown errand or a device without the companion.

### DeviceHub.errands

```python
errands(device: str, wait: float=25.0) -> list[dict]
```

A companion asks what to do; waits until there is something.

**Arguments**

- `device` (`str`): Its id.
- `wait` (`float`): Longest wait in seconds. Defaults to ``25.0``.

**Returns**

- `list[dict]`: ``id``, ``action`` and ``args``, each handed out once.

### DeviceHub.finish

```python
finish(device: str, number: int, ok: bool, result: Any) -> bool
```

A companion says how an errand went.

**Arguments**

- `device` (`str`): Its id.
- `number` (`int`): The errand.
- `ok` (`bool`): Whether it worked.
- `result` (`Any`): What came of it.

**Returns**

- `bool`: Whether the errand was this device's.

### DeviceHub.wake_up

```python
wake_up(mac: str, broadcast: str='255.255.255.255') -> bool
```

Switch on a sleeping computer in the same network (Wake-on-LAN).

**Arguments**

- `mac` (`str`): Its network address.
- `broadcast` (`str`): Where to send it. Defaults to the whole network.

**Returns**

- `bool`: Whether the packet went out; the computer doesn't answer.

### DeviceHub.index

```python
index(device: str, files: Iterable[dict], fresh: bool) -> int
```

Keep the names of the files on a device, so they can be found while it is off.

**Arguments**

- `device` (`str`): Its id.
- `files` (`Iterable[dict]`): ``path``, ``size`` and ``changed``.
- `fresh` (`bool`): Whether this is the first part of a new list, so the old one goes.

**Returns**

- `int`: How many are known now.

### DeviceHub.find_files

```python
find_files(words: str, device: str='', most: int=10) -> list[dict]
```

Files on your devices whose name or folder holds the words.

**Arguments**

- `words` (`str`): What to look for.
- `device` (`str`): Only this device's id. Defaults to all.
- `most` (`int`): How many. Defaults to ``10``.

**Returns**

- `list[dict]`: ``device``, ``path``, ``name``, ``size`` and ``changed``, best first.

### DeviceHub.drop

```python
drop(source: str, *, target: str='', text: str='', stream: Any=None, name: str='', kind: str='', limit: Optional[int]=None) -> dict
```

Keep something that one device hands over: a text, a link or a file.

**Arguments**

- `source` (`str`): The giving device's id, or ``hestia``.
- `target` (`str`): The device it is for; empty for all. Defaults to ``''``.
- `text` (`str`): A text or link. Defaults to ``''``.
- `stream` (`Any`): A file to read, or None.
- `name` (`str`): The file's name. Defaults to ``''``.
- `kind` (`str`): ``text``, ``link``, ``photo`` or ``file``; worked out when empty. Defaults to ``''``.
- `limit` (`Optional[int]`): Most bytes; ``devices.max_file_mb`` when omitted. Optional.

**Returns**

- `dict`: The kept item.

**Raises**

- `ValueError`: If a file is too large.

### DeviceHub.drops

```python
drops(device: str='', most: int=40) -> list[dict]
```

What was handed over lately.

**Arguments**

- `device` (`str`): Only what this device may see; empty for everything. Defaults to ``''``.
- `most` (`int`): How many. Defaults to ``40``.

**Returns**

- `list[dict]`: Newest first.

### DeviceHub.drop_file

```python
drop_file(number: int, device: Optional[Device]=None) -> Optional[Path]
```

The file of a handed-over item.

**Arguments**

- `number` (`int`): The item.
- `device` (`Optional[Device]`): Who asks; a companion gets only what is meant for it. Optional.

**Returns**

- `Optional[Path]`: The file, or None.

### DeviceHub.forget_drop

```python
forget_drop(number: int) -> bool
```

Delete a handed-over item and its copy on the hub.

**Arguments**

- `number` (`int`): The item.

**Returns**

- `bool`: Whether it existed.

### DeviceHub.on_speak

```python
on_speak(data: Any) -> None
```

Hestia says something on its own: bring it to where you are.

A device you are using shows it on its page already, so the others stay quiet unless it is urgent.

**Arguments**

- `data` (`Any`): ``text`` and ``priority``.

### DeviceHub.notify

```python
notify(text: str, *, title: str='Hestia', urgent: bool=False, only: Optional[Device]=None, url: str='/', ring: bool=False) -> list[str]
```

Send a notification.

**Arguments**

- `text` (`str`): The message.
- `title` (`str`): Its heading. Defaults to ``'Hestia'``.
- `urgent` (`bool`): Whether it may wake a phone. Defaults to ``False``.
- `only` (`Optional[Device]`): One device; every device that wants them when omitted. Optional.
- `url` (`str`): What a tap opens. Defaults to ``'/'``.
- `ring` (`bool`): Whether to vibrate and stay until it is tapped. Defaults to ``False``.

**Returns**

- `list[str]`: The names of the devices it was sent to.

### DeviceHub.show

```python
show(text: str, *, screen: str='', kind: str='card', title: str='', seconds: float=600.0) -> int
```

Put something on a TV page.

**Arguments**

- `text` (`str`): What to show.
- `screen` (`str`): The TV's id; every TV when empty. Defaults to ``''``.
- `kind` (`str`): ``card``, ``alert`` or ``link``. Defaults to ``'card'``.
- `title` (`str`): A heading. Defaults to ``''``.
- `seconds` (`float`): How long. Defaults to ``600.0``.

**Returns**

- `int`: On how many TVs that are on.

### DeviceHub.on_screen

```python
on_screen(device: str, after: int, wait: float=20.0) -> dict
```

What a TV should show; waits for news.

**Arguments**

- `device` (`str`): The TV's id.
- `after` (`int`): The last number it saw.
- `wait` (`float`): Longest wait. Defaults to ``20.0``.

**Returns**

- `dict`: ``seq``, ``card``, ``alert`` and the day's facts.

### DeviceHub.tv_facts

```python
tv_facts(fn: Callable[[], dict]) -> None
```

Say where the TV page gets the day's facts.

**Arguments**

- `fn` (`Callable[[], dict]`): Gives them.
