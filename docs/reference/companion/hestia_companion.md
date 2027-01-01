# companion/hestia_companion.py

[Source](../../../companion/hestia_companion.py) · [Index](../README.md)

Hestia companion: connects this computer to the Hestia that runs on another one.

    python hestia_companion.py join http://HUB:5000 K7QP-3MXA     connect with a code from Hestia's Devices page
    python hestia_companion.py install                            start by itself from now on
    python hestia_companion.py folders ~/Documents ~/Projects     which folders Hestia may search and fetch from
    python hestia_companion.py allow shutdown                     allow something that is off (or: deny lock)
    python hestia_companion.py allow screen                       show the screen once when asked, after a yes here each time
    python hestia_companion.py allow clipboard_sync               share the clipboard with your other computers that allow it
    python hestia_companion.py allow models                       let Hestia use the Ollama models on this computer
    python hestia_companion.py allow hands                        let Hestia use this computer's mouse and keyboard for you
    python hestia_companion.py status | run | leave | uninstall

One file, nothing to install besides Python 3.9 or newer. Works on Windows, macOS, Linux and Android (Termux with
Termux:API). It opens no port: it asks the hub for errands. It does only what is in ALLOWED below and what you allowed
here, whatever the hub asks, and it never lists or sends files that hold keys or passwords.

## Refused

```python
class Refused(Exception)
```

The hub no longer knows this computer's key.

## load

```python
load() -> dict
```

Read the settings.

**Returns**

- `dict`: The settings; empty before joining.

## save

```python
save(c: dict) -> None
```

Write the settings so that only you can read them.

**Arguments**

- `c` (`dict`): The settings.

## Hub

```python
class Hub
```

Talks to Hestia.

### Hub.__init__

```python
__init__(address: str, key: str='') -> None
```

Remember where the hub is.

**Arguments**

- `address` (`str`): Such as ``http://192.168.1.20:5000``.
- `key` (`str`): This computer's key. Defaults to ``''``.

### Hub.call

```python
call(path: str, data: object=None, stream: object=None, size: int=0, timeout: float=30, start: int=0) -> object
```

Send a request.

**Arguments**

- `path` (`str`): The address to ask, such as ``/api/chat``.
- `data` (`object`): Sent as JSON when given.
- `stream` (`object`): An open file to send instead.
- `size` (`int`): Its length. Defaults to ``0``.
- `timeout` (`float`): Seconds to wait. Defaults to ``30``.
- `start` (`int`): Leave out this many bytes at the beginning. Defaults to ``0``.

**Returns**

- `object`: The open answer.

**Raises**

- `Refused`: When the key is no longer good.

### Hub.json

```python
json(path: str, data: object=None, **more: object) -> object
```

Send a request and read JSON.

**Arguments**

- `path` (`str`): The address to ask, such as ``/api/chat``.
- `data` (`object`): Sent as JSON when given.
- `**more` (`object`): Passed on to ``call``.

**Returns**

- `object`: The answer.

## run

```python
run(*cmd: str, text: str='', give: 'str | None'=None, wait: float=15) -> str
```

Run a program of the system.

**Arguments**

- `*cmd` (`str`): The program and its arguments, never a shell line.
- `text` (`str`): Handed over as the environment variable HESTIA_TEXT, so it can't be read as a command. Defaults to ``''``.
- `give` (`str | None`): Written to its input. Optional.
- `wait` (`float`): Seconds. Defaults to ``15``.

**Returns**

- `str`: What it printed.

**Raises**

- `OSError`: When it is missing or fails.

## powershell

```python
powershell(script: str, text: str='', wait: float=20) -> str
```

Run a fixed PowerShell script.

**Arguments**

- `script` (`str`): The script; it reads words from ``$env:HESTIA_TEXT``.
- `text` (`str`): The words. Defaults to ``''``.
- `wait` (`float`): Seconds. Defaults to ``20``.

**Returns**

- `str`: What it printed.

## osa

```python
osa(script: str, *args: str) -> str
```

Run a fixed AppleScript.

**Arguments**

- `script` (`str`): The lines inside ``on run argv``.
- `*args` (`str`): Its arguments.

**Returns**

- `str`: What it printed.

## first

```python
first(*choices: tuple, **more: object) -> str
```

Run the first program that is installed.

**Arguments**

- `*choices` (`tuple`): Programs with their arguments.
- `**more` (`object`): Passed on to ``run``.

**Returns**

- `str`: What it printed.

**Raises**

- `OSError`: When none is installed.

## key

```python
key(code: int, times: int=1) -> None
```

Press a media key on Windows.

**Arguments**

- `code` (`int`): The virtual key.
- `times` (`int`): How often. Defaults to ``1``.

## notify

```python
notify(title: str, text: str) -> None
```

Show a notification.

**Arguments**

- `title` (`str`): The heading.
- `text` (`str`): The message.

## speak

```python
speak(text: str) -> None
```

Say something aloud.

**Arguments**

- `text` (`str`): The words.

## ring

```python
ring(text: str) -> None
```

Make noise for ten seconds, so the device can be found.

**Arguments**

- `text` (`str`): Shown as well.

## clipboard

```python
clipboard(text: 'str | None'=None) -> str
```

Read or fill the clipboard.

**Arguments**

- `text` (`str | None`): What to put in it; it is read when omitted. Optional.

**Returns**

- `str`: What is in it.

## private

```python
private(text: str) -> bool
```

Whether a copied text looks like a password, key or card number.

**Arguments**

- `text` (`str`): The text to check.

**Returns**

- `bool`: True if it should stay on this computer.

## media

```python
media(action: str) -> None
```

Control the music or video that plays.

**Arguments**

- `action` (`str`): ``play``, ``pause``, ``next`` or ``previous``.

## volume

```python
volume(level: 'int | None', mute: 'bool | None'=None) -> None
```

Set the volume, or switch the sound off or on.

**Arguments**

- `level` (`int | None`): 0 to 100. Optional.
- `mute` (`bool | None`): Whether to switch it off. Optional.

## power

```python
power(action: str) -> None
```

Lock, sleep, shut down or restart.

**Arguments**

- `action` (`str`): Which one.

## battery

```python
battery() -> dict
```

Read the charge of this computer and whether it is plugged in.

**Returns**

- `dict`: ``battery`` and ``charging``; empty without one.

## kind

```python
kind() -> str
```

What sort of device this is.

**Returns**

- `str`: ``phone``, ``laptop`` or ``desktop``.

## machine

```python
machine(c: dict) -> dict
```

What this computer can do and how it is: processor, memory, graphics card, models, temperature, way to the hub.

**Arguments**

- `c` (`dict`): The settings.

**Returns**

- `dict`: Those that can be read.

## metered

```python
metered() -> bool
```

Whether this connection costs by the amount, such as a phone's hotspot.

**Returns**

- `bool`: True if the system says so.

## permitted

```python
permitted(what: str) -> bool
```

Ask the person in front of this computer; no answer within half a minute means no.

**Arguments**

- `what` (`str`): The question.

**Returns**

- `bool`: Whether they said yes.

**Raises**

- `OSError`: When nobody can be asked.

## screenshot

```python
screenshot() -> Path
```

A picture of the screen.

**Returns**

- `Path`: A temporary PNG file.

## send_file

```python
send_file(hub: 'Hub', p: Path) -> dict
```

Hand over a file; a large one in pieces that go on where a broken connection stopped.

**Arguments**

- `hub` (`Hub`): The connection to Hestia's computer.
- `p` (`Path`): The file.

**Returns**

- `dict`: What the hub kept.

**Raises**

- `OSError`: When it fails again and again, or the file changes meanwhile.

## facts

```python
facts(c: dict) -> dict
```

What this computer reports about itself.

**Arguments**

- `c` (`dict`): The settings.

**Returns**

- `dict`: The readings.

## may_send

```python
may_send(path: str, c: dict) -> Path
```

Check that a file is in a folder you shared.

**Arguments**

- `path` (`str`): The file.
- `c` (`dict`): The settings.

**Returns**

- `Path`: The real file.

**Raises**

- `OSError`: When it isn't.

## scan

```python
scan(c: dict) -> 'list[dict]'
```

List the files in the shared folders.

**Arguments**

- `c` (`dict`): The settings.

**Returns**

- `list[dict]`: ``path``, ``size`` and ``changed``.

## send_list

```python
send_list(hub: Hub, c: dict) -> int
```

Tell the hub which files there are.

**Arguments**

- `hub` (`Hub`): The connection to Hestia's computer.
- `c` (`dict`): The settings.

**Returns**

- `int`: How many.

## inbox

```python
inbox() -> Path
```

Where files from your other devices arrive.

**Returns**

- `Path`: ``Downloads/Hestia``.

## do

```python
do(hub: Hub, c: dict, action: str, a: dict) -> dict
```

Carry out an errand.

**Arguments**

- `hub` (`Hub`): The connection to Hestia's computer.
- `c` (`dict`): The settings.
- `action` (`str`): What to do.
- `a` (`dict`): Its details.

**Returns**

- `dict`: What came of it.

**Raises**

- `OSError`: When it isn't allowed or fails.

## get_shield

```python
get_shield(hub: Hub) -> str
```

Fetch the list of security checks. This happens only when you allow it on this computer, never on the hub's word.

**Arguments**

- `hub` (`Hub`): The connection to Hestia's computer.

**Returns**

- `str`: What to tell you.

**Raises**

- `OSError`: When it isn't what it should be.

## get_hands

```python
get_hands(hub: Hub) -> str
```

Fetch the program that uses the mouse and keyboard. This happens only when you allow it on this computer, never on the hub's word.

**Arguments**

- `hub` (`Hub`): The connection to Hestia's computer.

**Returns**

- `str`: What to tell you.

**Raises**

- `OSError`: When it isn't what it should be.

## hands

```python
hands(a: dict) -> dict
```

Read a window, click or type here, one thing at a time.

**Arguments**

- `a` (`dict`): What to do.

**Returns**

- `dict`: What came of it.

**Raises**

- `OSError`: When the program is missing or it fails.

## security

```python
security(a: dict) -> dict
```

Check this computer's security, or change something from the fixed list after asking the person here.

**Arguments**

- `a` (`dict`): ``do`` (``look``, ``fix`` or ``undo``), ``ids`` or ``numbers``.

**Returns**

- `dict`: What was found or changed.

**Raises**

- `OSError`: When the list is missing or the person said no.

## _quietly

```python
_quietly(fn: object, *args: str) -> None
```

Run something whose failure should only be written down.

**Arguments**

- `fn` (`object`): The function.
- `*args` (`str`): Its arguments.

## log

```python
log(text: str) -> None
```

Write a line to the log.

**Arguments**

- `text` (`str`): The line.

## report

```python
report(hub: 'Hub', c: dict) -> dict
```

Tell Hestia how this computer is.

**Arguments**

- `hub` (`Hub`): Where to.
- `c` (`dict`): The settings to use when the saved ones can't be read.

**Returns**

- `dict`: The settings used.

## work

```python
work(stop: 'threading.Event | None'=None) -> int
```

Stay connected: report, list files and carry out errands until stopped.

**Arguments**

- `stop` (`threading.Event | None`): Ends it. Optional.

**Returns**

- `int`: The exit status.

## startup_file

```python
startup_file() -> Path
```

The file that makes the system start the companion.

**Returns**

- `Path`: Where it is.

## startup_text

```python
startup_text(python: str, me: str) -> str
```

What that file holds.

**Arguments**

- `python` (`str`): The Python program.
- `me` (`str`): This file.

**Returns**

- `str`: What that file holds.

## install

```python
install() -> str
```

Start with the system from now on, and start now.

**Returns**

- `str`: What to tell you.

## uninstall

```python
uninstall() -> str
```

Stop starting with the system.

**Returns**

- `str`: What to tell you.

## join

```python
join(address: str, code: str, name: str='', folders: 'list[str] | None'=None) -> dict
```

Connect with a code.

**Arguments**

- `address` (`str`): The hub.
- `code` (`str`): The pairing code that Hestia shows.
- `name` (`str`): What to call this computer. Defaults to its own name.
- `folders` (`list[str] | None`): Shared folders. Optional.

**Returns**

- `dict`: The settings.

## main

```python
main(argv: 'list[str] | None'=None) -> int
```

The command line.

**Arguments**

- `argv` (`list[str] | None`): Arguments. Optional.

**Returns**

- `int`: The exit status.
