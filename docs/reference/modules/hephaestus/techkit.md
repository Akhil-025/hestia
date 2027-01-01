# modules/hephaestus/techkit.py

[Source](../../../../modules/hephaestus/techkit.py) · [Index](../../README.md)

modules/hephaestus/techkit.py - Hephaestus' workshop: the machine, the network, your code, and the small tools

Everything here is deterministic and works offline unless you ask about a website. No browser needed.

* ``system_status()``        CPU, memory, disk, uptime, battery, top processes (psutil if installed, else /proc + os)
* ``site_check(url)``        is it up: status, latency, redirects, TLS certificate expiry
* ``port_check(host, port)`` is something listening; on this machine, which process
* ``repo_health(path)``      git branch, uncommitted work, ahead/behind, last commit, stashes, TODO/FIXME counts
* ``large_files(path)``      what is eating the disk under a folder
* ``dev_tool(text)``         JSON, base64, URL encode, hashes, UUID, timestamps, regex, cron, chmod, JWT, CIDR,
                             colours, HTTP status codes, unit sizes
* ``explain_error(text)``    a traceback or error line -> what broke, where, the usual causes, what to try

Nothing here changes anything: it reads, measures and explains.

## human_bytes

```python
human_bytes(n: float) -> str
```

Write a size with a fitting unit.

**Arguments**

- `n` (`float`): The size in bytes.

**Returns**

- `str`: A size with a fitting unit.

## human_duration

```python
human_duration(seconds: float) -> str
```

Write a length of time in its two largest units.

**Arguments**

- `seconds` (`float`): Duration in seconds.

**Returns**

- `str`: A length of time in its two largest units.

## _meminfo

```python
_meminfo() -> dict[str, int]
```

Read how much memory there is and how much is free.

**Returns**

- `dict[str, int]`: How much memory there is and how much is free.

## _uptime

```python
_uptime() -> Optional[float]
```

Read for how long the computer has been running.

**Returns**

- `Optional[float]`: The number. None if ``(OSError, ValueError, IndexError)`` is caught.

## _battery

```python
_battery() -> Optional[dict]
```

Read the battery's charge.

**Returns**

- `Optional[dict]`: A dictionary with ``percent``, ``plugged`` and ``secs_left``. None when
  there is nothing to give.

## system_status

```python
system_status(top: int=5, disk_path: str=os.path.expanduser('~')) -> dict
```

A snapshot of this machine. Never raises; missing pieces are None.

**Arguments**

- `top` (`int`): How many to name. Defaults to ``5``.
- `disk_path` (`str`): The drive to look at. Defaults to ``os.path.expanduser('~')``.

**Returns**

- `dict`: A dictionary with ``host`` and ``cpu_count``.

## status_warnings

```python
status_warnings(info: dict) -> list[str]
```

Name what is worrying: a full disk, little memory, a hot processor.

**Arguments**

- `info` (`dict`): The figures that were read.

**Returns**

- `list[str]`: What is worrying.

## format_status

```python
format_status(info: dict) -> str
```

Write how the computer is doing.

**Arguments**

- `info` (`dict`): The figures that were read.

**Returns**

- `str`: The formatted status.

## port_check

```python
port_check(host: str, port: int, timeout: float=3.0) -> dict
```

Find out whether a port is open, and which program uses it.

**Arguments**

- `host` (`str`): Host name or address.
- `port` (`int`): TCP port.
- `timeout` (`float`): Timeout in seconds. Defaults to ``3.0``: Windows takes about 2 to say "refused".

**Returns**

- `dict`: A dictionary with ``host`` and ``port``.

## format_port

```python
format_port(r: dict) -> str
```

Write whether a port is open and what uses it.

**Arguments**

- `r` (`dict`): The result.

**Returns**

- `str`: The formatted port.

## _git

```python
_git(path: str, *args: str, timeout: float=10.0) -> Optional[str]
```

Ask Git something; None when it fails.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `*args` (`str`): Extra positional arguments, passed through.
- `timeout` (`float`): Timeout in seconds. Defaults to ``10.0``.

**Returns**

- `Optional[str]`: The finished text.

## repo_health

```python
repo_health(path: str, max_files: int=5000) -> dict
```

Say how a repository is: unsaved work, branches, large files.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `max_files` (`int`): Maximum files. Defaults to ``5000``.

**Returns**

- `dict`: A dictionary with ``path`` and ``git``.

## format_repo

```python
format_repo(r: dict) -> str
```

Write how a repository is.

**Arguments**

- `r` (`dict`): The result.

**Returns**

- `str`: The formatted repo.

## large_files

```python
large_files(path: str, top: int=10, max_entries: int=200000) -> dict
```

Biggest files and the biggest immediate subfolders under *path*.

**Arguments**

- `path` (`str`): The folder to look in.
- `top` (`int`): How many to name. Defaults to ``10``.
- `max_entries` (`int`): Maximum entries. Defaults to ``200000``.

**Returns**

- `dict`: A dictionary with ``path``, ``total``, ``truncated``, ``files`` and ``folders``.

## format_large

```python
format_large(r: dict) -> str
```

Write which files take the most space.

**Arguments**

- `r` (`dict`): The result.

**Returns**

- `str`: The formatted large.

## explain_cron

```python
explain_cron(expr: str) -> str
```

Say in words when a cron line runs.

**Arguments**

- `expr` (`str`): The rule in cron form, such as ``0 9 * * 1``.

**Returns**

- `str`: The text.

**Raises**

- `ValueError`: If ``len(parts) != 5``.

## explain_chmod

```python
explain_chmod(mode: str) -> str
```

Say in words what file rights such as ``755`` allow.

**Arguments**

- `mode` (`str`): Mode to run in.

**Returns**

- `str`: The text.

**Raises**

- `ValueError`: With the message "give a mode like 755 or rwxr-xr-x".

## _b64decode

```python
_b64decode(s: str) -> bytes
```

Decode Base64, also when the end marks are missing.

**Arguments**

- `s` (`str`): The text.

**Returns**

- `bytes`: The data, as bytes.

## decode_jwt

```python
decode_jwt(token: str) -> dict
```

Show what a JWT says. Its signature isn't checked.

**Arguments**

- `token` (`str`): The word.

**Returns**

- `dict`: The parsed jwt.

**Raises**

- `ValueError`: If ``len(parts) != 3``.

## _strip_quotes

```python
_strip_quotes(s: str) -> str
```

Remove quotes around a text.

**Arguments**

- `s` (`str`): The text.

**Returns**

- `str`: The cleaned quotes.

## detect_op

```python
detect_op(text: str) -> Optional[tuple[str, tuple]]
```

Recognise which small tool is wanted.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[tuple[str, tuple]]`: Which small tool is wanted. None when there is nothing to give.

## dev_tool

```python
dev_tool(text: str, op: Optional[str]=None, value: Optional[str]=None) -> dict
```

Run one small developer conversion. Returns {"op", "result", "text"}; raises ValueError on bad input.

**Arguments**

- `text` (`str`): The text to work on.
- `op` (`Optional[str]`): What should be done. Optional.
- `value` (`Optional[str]`): The value to work on. Optional.

**Returns**

- `dict`: A dictionary with ``op``, ``result`` and ``text``.

**Raises**

- `LookupError`: If ``not found``.
- `ValueError`: When the wrapped operation fails.

## explain_error

```python
explain_error(text: str) -> dict
```

Explain an error message and what helps.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict`: The text.

## format_error

```python
format_error(r: dict) -> str
```

Write what an error message means and where to begin.

**Arguments**

- `r` (`dict`): The result.

**Returns**

- `str`: The formatted error.
