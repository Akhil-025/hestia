# modules/soteria/fortress_skills.py

[Source](../../../../modules/soteria/fortress_skills.py) · [Index](../../README.md)

The fortress in words: raise the bubble, lock everything down, post the guards, and the small tools of a security suite. Whatever
changes something is shown first and waits for your yes.

## _minutes

```python
_minutes(m: dict, usual: float) -> float
```

How long something shall last.

**Arguments**

- `m` (`dict`): ``n`` and ``u``.
- `usual` (`float`): When nothing is said.

**Returns**

- `float`: Minutes, at most a day.

## _file

```python
_file(words: str, endings: str='') -> Path
```

The file that some words name.

**Arguments**

- `words` (`str`): Its path, or its name in one of your folders.
- `endings` (`str`): What it must end in. Defaults to ``''``.

**Returns**

- `Path`: It.

## fortress

```python
fortress(so: Any, text: str, m: dict) -> Any
```

Everything at once: the safe settings, the bubble and all guards. Or what is up, and what the paid suites have beyond it.

Say, for example: "raise the shields".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``list`` or ``vs`` only look.

**Returns**

- `Any`: A question, the layers, or what was done.

## raise_level

```python
raise_level(so: Any, level: str, minutes: float=0, trial: bool=False) -> dict
```

Raise a level and remember it.

**Arguments**

- `so` (`Any`): Soteria.
- `level` (`str`): Of ``LEVELS``.
- `minutes` (`float`): How long; 0 for always. Defaults to ``0``.
- `trial` (`bool`): Whether it goes unless you keep it. Defaults to ``False``.

**Returns**

- `dict`: The state.

## bubble

```python
bubble(so: Any, text: str, m: dict) -> Any
```

A wall round this computer in four strengths: the bubble, tunnel only, lockdown and isolation. Or open it again.

Say, for example: "raise the bubble".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Which level, how long, or ``o`` to open, ``k`` to keep, ``a`` a program to let through.

**Returns**

- `Any`: A question, or how it stands.

## guards

```python
guards(so: Any, text: str, m: dict) -> Any
```

Guards that stand day and night: false doors, false papers, the seal, camera and microphone, USB sticks. And their alarms.

Say, for example: "post the guards".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``off``, ``one``, ``go``, ``end`` or ``st``.

**Returns**

- `Any`: A question, the alarms, or what was done.

## camera

```python
camera(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Which programs use the camera or microphone, now and lately.

Say, for example: "who is using my camera".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The list.

## talking

```python
talking(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Which programs hold connections to the internet right now.

Say, for example: "which programs are talking to the internet".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The list.

## leaks

```python
leaks(so: Any, text: str, m: dict) -> Any
```

Whether an e-mail address stands in a known leak, and a daily look from now on.

Say, for example: "watch me@example.com for leaks".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): An address, ``w`` to watch it, ``off`` to stop.

**Returns**

- `Any`: A question before an address goes out, or the leaks.

## passwords

```python
passwords(so: Any, text: str, m: dict) -> Any
```

Which of your logins need a new password, from an exported file; or a new password.

Say, for example: "check the passwords in passwords.csv".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` a file, or ``new``.

**Returns**

- `Any`: The findings, without any password in them, or a new password.

## scam

```python
scam(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether a message wants to trick you. It is judged on this computer.

Say, for example: "is this a scam: your electricity will be cut tonight, call this number".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): The message.

**Returns**

- `tuple[str, dict]`: The verdict and what speaks for it.

## scan

```python
scan(so: Any, text: str, m: dict) -> Any
```

Let Defender (or ClamAV) look for malware: quickly, everywhere, or in one folder.

Say, for example: "run a full virus scan".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` how much, ``p`` where.

**Returns**

- `Any`: That it has begun, or what was found.

## safe_browser

```python
safe_browser(so: Any, text: str, m: dict) -> tuple[str, dict]
```

A browser without add-ons, history or other sign-ins, for banking. What it learns is deleted when you close it.

Say, for example: "open a safe browser".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` an address.

**Returns**

- `tuple[str, dict]`: That it is open.

## room

```python
room(so: Any, text: str, m: dict) -> Any
```

Open a file you don't trust in Windows Sandbox: without network, and gone when you close it.

Say, for example: "open setup.exe in the phantom zone".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the file.

**Returns**

- `Any`: That the room is open.

## shred

```python
shred(so: Any, text: str, m: dict) -> Any
```

Overwrite a file and delete it, after a yes.

Say, for example: "shred old.pdf".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` the file.

**Returns**

- `Any`: A question, or that it is gone.

## behind

```python
behind(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Programs with an update waiting, those that criminals attack right now first.

Say, for example: "which programs are out of date".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Nothing.

**Returns**

- `tuple[str, dict]`: The list.

## safe_box

```python
safe_box(so: Any, text: str, m: dict) -> Any
```

Encrypted copies of your documents in versions, on another disk or in a cloud folder, that ransomware can't use against you.

Say, for example: "set up a safe box".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``at`` where, ``copy``, ``what`` to restore, ``st`` or ``off``.

**Returns**

- `Any`: A question, how it stands, or what was done.

## family

```python
family(so: Any, text: str, m: dict) -> Any
```

Rules for a child's device, through the filter: no adult sites, safe search, no social networks, a bedtime.

Say, for example: "protect the tablet for my children".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): The device and the rules.

**Returns**

- `Any`: A question, or how it stands now.

## _clock

```python
_clock(words: str, late: bool) -> str
```

A time of day.

**Arguments**

- `words` (`str`): "9:30 pm", "21:30" or "9".
- `late` (`bool`): Whether a bare number under 12 means the evening.

**Returns**

- `str`: "21:30".

**Raises**

- `ValueError`: When it isn't one.

## tunnel

```python
tunnel(so: Any, text: str, m: dict) -> Any
```

An encrypted tunnel for foreign Wi-Fi with Cloudflare WARP, which is free; or whether this Wi-Fi is safe.

Say, for example: "open the tunnel".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``on``, ``off`` or ``w``.

**Returns**

- `Any`: How it stands, or a question.
