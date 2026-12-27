# modules/soteria/skills.py

[Source](../../../../modules/soteria/skills.py) · [Index](../../README.md)

Soteria in words: check and secure a device, undo it, block ads on the Wi-Fi, see who is on it, the private network and a
look for malware. Whatever changes something shows the change and waits for a yes.

## _which

```python
_which(engine: Any, words: str) -> str
```

The device some words mean.

**Arguments**

- `engine` (`Any`): Soteria.
- `words` (`str`): Such as "my phone"; empty for this computer.

**Returns**

- `str`: Its id.

**Raises**

- `ValueError`: When none fits or two do.

## _known

```python
_known(m: dict) -> bool
```

Whether a phrase names something Soteria can look after, so that "check the security of my essay" goes elsewhere.

**Arguments**

- `m` (`dict`): ``dev``.

**Returns**

- `bool`: True if so.

## _when

```python
_when(t: float) -> str
```

A time in words.

**Arguments**

- `t` (`float`): Seconds since 1970.

**Returns**

- `str`: Such as ``26 Dec, 14:05``.

## _line

```python
_line(r: dict) -> str
```

One finding.

**Arguments**

- `r` (`dict`): A row of a report.

**Returns**

- `str`: What is not so yet.

## _tell

```python
_tell(rep: dict) -> tuple[str, dict]
```

A report in words.

**Arguments**

- `rep` (`dict`): From the engine.

**Returns**

- `tuple[str, dict]`: The words and the data.

## check_device

```python
check_device(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

How well a device is protected.

Say, for example: "check the security of my laptop".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``dev`` and ``full``.

**Returns**

- `tuple[str, dict]`: The findings.

## secure

```python
secure(engine: Any, text: str, m: dict) -> Any
```

Show the changes that would make a device safer, and make them after a yes.

Say, for example: "secure my laptop".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): The device, how far to go, and what to leave out.

**Returns**

- `Any`: The plan with a question, or what was done.

**Raises**

- `ValueError`: When nothing can be changed there.

## _named

```python
_named(rows: list[dict], words: str) -> list[str]
```

The checks that some words name.

**Arguments**

- `rows` (`list[dict]`): Rows of a report.
- `words` (`str`): Such as "remote desktop and the lock screen".

**Returns**

- `list[str]`: Their ids.

**Raises**

- `ValueError`: When a part names none, so that nothing is changed by mistake.

## _made

```python
_made(name: str, rows: list[dict]) -> str
```

What came of some changes.

**Arguments**

- `name` (`str`): The device.
- `rows` (`list[dict]`): From ``engine.change``.

**Returns**

- `str`: The words.

## changes

```python
changes(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What Soteria changed.

Say, for example: "show security changes".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The list.

## undo

```python
undo(engine: Any, text: str, m: dict) -> Any
```

Put Soteria's changes back.

Say, for example: "undo security change 4".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``n``, ``what`` or ``dev``.

**Returns**

- `Any`: A question, or what was put back.

**Raises**

- `ValueError`: When there is nothing to undo.

## ad_filter

```python
ad_filter(engine: Any, text: str, m: dict) -> Any
```

Block ads, trackers, telemetry and malware sites for the whole home, or stop doing so.

Say, for example: "block ads on my wifi".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``sw``, ``n`` and ``u``.

**Returns**

- `Any`: A question, or how it went.

## site

```python
site(engine: Any, text: str, m: dict) -> str
```

Allow or block one site.

Say, for example: "unblock example.com".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``site``, ``do`` or ``ask``.

**Returns**

- `str`: What applies now.

## blocked

```python
blocked(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What the filter blocked.

Say, for example: "what have you blocked today".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``when``.

**Returns**

- `tuple[str, dict]`: The numbers.

**Raises**

- `ValueError`: When there are none.

## router

```python
router(engine: Any, text: str, m: dict) -> str
```

How to set up the router.

Say, for example: "how do i set up my router".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `str`: The steps.

## network

```python
network(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Who is on the home network, and with "scan" what is open there.

Say, for example: "who is on my wifi".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``scan``.

**Returns**

- `tuple[str, dict]`: The devices.

**Raises**

- `ValueError`: Without a home network.

## watch

```python
watch(engine: Any, text: str, m: dict) -> Any
```

Watch the network and this computer in the background, or stop.

Say, for example: "watch my network".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``off``.

**Returns**

- `Any`: A question, or how it is now.

## name_device

```python
name_device(engine: Any, text: str, m: dict) -> str
```

Give a device in the network a name.

Say, for example: "192.168.1.7 is the TV".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``ip`` and ``name``.

**Returns**

- `str`: What it is called now.

## device_rule

```python
device_rule(engine: Any, text: str, m: dict) -> Any
```

Cut a device off from the internet, or leave it out of the filter.

Say, for example: "cut off the TV from the internet".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``who`` and what to do.

**Returns**

- `Any`: A question, or what applies now.

**Raises**

- `ValueError`: When the filter is off or it is this computer.

## private_network

```python
private_network(engine: Any, text: str, m: dict) -> Any
```

Set up your own private network, switch it, or say how it is.

Say, for example: "set up my vpn".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``at`` or ``off``.

**Returns**

- `Any`: A question, or how it went.

**Raises**

- `ValueError`: When it can't be done.

## vpn_device

```python
vpn_device(engine: Any, text: str, m: dict) -> Any
```

Let a device into the private network, or take its key away.

Say, for example: "add my phone to the vpn".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``name`` and what to do.

**Returns**

- `Any`: A question, or how it went.

**Raises**

- `ValueError`: When the network isn't set up.

## malware_look

```python
malware_look(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Look for programs that shouldn't be there.

Say, for example: "check for malware".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: What was found.

## _path

```python
_path(words: str) -> Path
```

The file some words name.

**Arguments**

- `words` (`str`): A path in quotes, or a file's name in Downloads or on the desktop.

**Returns**

- `Path`: The file.

**Raises**

- `ValueError`: When there is none.

## file_look

```python
file_look(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Judge one file without opening it.

Say, for example: "is setup.exe safe".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``file``.

**Returns**

- `tuple[str, dict]`: The verdict.

## quarantine

```python
quarantine(engine: Any, text: str, m: dict) -> Any
```

Put a file where it can't run, or give it back.

Say, for example: "quarantine setup.exe".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``file``, ``list`` or ``n``.

**Returns**

- `Any`: A question, the list, or what was done.

## status

```python
status(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Everything at a glance.

Say, for example: "am i safe".

**Arguments**

- `engine` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The state of each device, the filter, the watch and the private network.
