# modules/hestia/device_skills.py

[Source](../../../../modules/hestia/device_skills.py) · [Index](../../README.md)

Your other devices in words: what they report, sending things between them, and errands for a computer that runs the
companion. The hub itself is ``core/devices.py``.

"My desktop" only means an errand when such a device is connected; otherwise the phrase is left to Tethys, Aeolus or
whoever else understands it (``core/device_words.py``).

## _is

```python
_is(m: dict) -> bool
```

Whether the phrase names any device, connected or not.

**Arguments**

- `m` (`dict`): ``dev``.

**Returns**

- `bool`: True if so.

## _errand

```python
_errand(m: dict) -> bool
```

Whether the phrase names a connected device that carries out errands.

**Arguments**

- `m` (`dict`): ``dev``.

**Returns**

- `bool`: True if so.

## _hub

```python
_hub(core: Any) -> Any
```

The device hub.

**Arguments**

- `core` (`Any`): Hestia's core module.

**Returns**

- `Any`: The device hub.

**Raises**

- `ValueError`: When it is off, or the asker may not use it.

## _one

```python
_one(hub: Any, words: str, companion: bool=False) -> Device
```

The device some words mean.

**Arguments**

- `hub` (`Any`): The part that keeps the paired devices.
- `words` (`str`): The words.
- `companion` (`bool`): Whether it must run the companion. Defaults to ``False``.

**Returns**

- `Device`: The device.

**Raises**

- `ValueError`: When none fits or two do.

## _ago

```python
_ago(t: float) -> str
```

How long ago something was.

**Arguments**

- `t` (`float`): When.

**Returns**

- `str`: Such as "3 hours ago".

## _done

```python
_done(d: Device, r: dict, words: str) -> tuple[str, dict]
```

Say how an errand went.

**Arguments**

- `d` (`Device`): The device.
- `r` (`dict`): The hub's answer.
- `words` (`str`): What to say when it worked.

**Returns**

- `tuple[str, dict]`: The reply.

**Raises**

- `ValueError`: When it didn't.

## _that

```python
_that(core: Any, what: str) -> str
```

Turn "that" into my last answer, and leave everything else.

**Arguments**

- `core` (`Any`): Hestia's core module.
- `what` (`str`): The words.

**Returns**

- `str`: The text to send.

**Raises**

- `ValueError`: When there is no last answer.

## _here

```python
_here(m: dict) -> bool
```

Whether a phone asks that can do this itself.

**Arguments**

- `m` (`dict`): ``all``: the whole request.

**Returns**

- `bool`: True if so.

## phone

```python
phone(core: Any, text: str, m: dict) -> Any
```

Have the phone you speak to call, text, open, play, navigate or set something.

Say, for example: "call mom".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``all``, or ``phone_ok`` after you said yes to a text; ``act`` for one of several.

**Returns**

- `Any`: What it is doing, or a question before a text goes out.

## _span

```python
_span(seconds: int) -> str
```

A length of time in words.

**Arguments**

- `seconds` (`int`): How many seconds.

**Returns**

- `str`: Such as "1 hour and 5 minutes".

## number_of

```python
number_of(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep or look up someone's phone number.

Say, for example: "priya's number is 9876543210".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``name`` and ``number``, or ``who``.

**Returns**

- `tuple[str, dict]`: What is kept.

## devices

```python
devices(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Every device and how it is.

Say, for example: "list my devices".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

## status

```python
status(core: Any, text: str, m: dict) -> tuple[str, dict]
```

What one device last reported.

Say, for example: "how much battery does my phone have".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev`` and what you asked about.

**Returns**

- `tuple[str, dict]`: The answer.

## where

```python
where(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Where a device was last.

Say, for example: "where is my phone".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev``.

**Returns**

- `tuple[str, dict]`: The place and a map link.

## find_file

```python
find_file(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Search the file names of your computers, also of those that are off.

Say, for example: "find the thesis pdf on any of my computers".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``file`` and ``dev``.

**Returns**

- `tuple[str, dict]`: The best matches.

## get_file

```python
get_file(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Fetch a file from a computer, and pass it on if you say where to.

Say, for example: "get thesis.pdf from my desktop".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``file``, ``dev`` and ``to``.

**Returns**

- `tuple[str, dict]`: Where it is now.

## device_screen

```python
device_screen(core: Any, text: str, m: dict) -> tuple[str, dict]
```

A picture of a computer's screen, if the person there agrees.

Say, for example: "show me my desktop's screen".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev``.

**Returns**

- `tuple[str, dict]`: Where the picture is.

## device_abilities

```python
device_abilities(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Processor, memory, graphics card, models, temperature and connection of each of your computers.

Say, for example: "what can my computers do".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``w``, what you look for.

**Returns**

- `tuple[str, dict]`: One line for each.

**Raises**

- `ValueError`: When none has what you look for.

## send

```python
send(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Send a text, a link, my last answer or what is on another clipboard to a device.

Say, for example: "send that to my phone".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``what`` and ``dev``.

**Returns**

- `tuple[str, dict]`: How it got there.

## show

```python
show(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Put an answer, a text or a link on the TV page.

Say, for example: "show my agenda on the tv".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``what`` and ``dev``.

**Returns**

- `tuple[str, dict]`: Whether it is on.

## ring

```python
ring(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Make a device heard.

Say, for example: "ring my phone".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev``.

**Returns**

- `tuple[str, dict]`: What it does now.

## open_link

```python
open_link(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Open a web page on another device.

Say, for example: "open youtube.com on my desktop".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``url`` and ``dev``.

**Returns**

- `tuple[str, dict]`: Whether it opened.

## control

```python
control(core: Any, text: str, m: dict) -> Any
```

Lock, sleep, switch off, or control sound and playback of another computer.

Say, for example: "lock my desktop".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): What to do and ``dev``.

**Returns**

- `Any`: The result, or a question first when unsaved work could be lost.

## wake

```python
wake(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Switch on a sleeping computer over the network.

Say, for example: "wake up my desktop".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev``.

**Returns**

- `tuple[str, dict]`: What was sent.

## clipboard

```python
clipboard(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Read or fill the clipboard of another computer.

Say, for example: "what's on my desktop's clipboard".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev`` and, to fill it, ``text``.

**Returns**

- `tuple[str, dict]`: What is in it.

## add

```python
add(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Make a code for a new device, or let the TV that shows one join.

Say, for example: "connect my ipad".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev`` or ``code``.

**Returns**

- `tuple[str, dict]`: What to do on the other device.

## remove

```python
remove(core: Any, text: str, m: dict) -> Any
```

Take a device's key away.

Say, for example: "disconnect my old phone from hestia".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): ``dev``.

**Returns**

- `Any`: A question first, then the result.

## alexa_status

```python
alexa_status(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Say whether your Amazon Echo can reach Hestia, and what to do when it can't.

Say, for example: "is alexa connected" or "connect my alexa".

**Arguments**

- `core` (`Any`): Hestia's core module.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The state, and what you can say or what is missing.
