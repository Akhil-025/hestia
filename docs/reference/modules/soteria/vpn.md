# modules/soteria/vpn.py

[Source](../../../../modules/soteria/vpn.py) · [Index](../../README.md)

Your own private network with WireGuard. The computer Hestia runs on is its centre; each device gets its own key, which
you can take away. Nothing goes through a company.

* ``home``: only what is meant for Hestia, and the questions for site addresses, go through it. Ads and telemetry are then
  blocked on mobile data too, and nothing gets slower.
* ``all``: everything goes through your home. Use it on a hotel's or café's Wi-Fi.

A device's private key is shown once, as a QR code or a file, and is not kept.

## VpnError

```python
class VpnError(RuntimeError)
```

It couldn't be done. The message is shown to you.

## keys

```python
keys() -> tuple[str, str]
```

A new pair of keys.

**Returns**

- `tuple[str, str]`: The private and the public key, as WireGuard writes them.

## _root_sh

```python
_root_sh(text: str) -> dict
```

Run a fixed script as administrator on Linux or macOS.

**Arguments**

- `text` (`str`): The script.

**Returns**

- `dict`: Nothing in particular.

## Vpn

```python
class Vpn
```

The network's settings and devices, in one file that only you can read.

### Vpn.__init__

```python
__init__(folder: Any, port: int=51820, run: Optional[Callable[[str], dict]]=None, system: str='') -> None
```

Open it.

**Arguments**

- `folder` (`Any`): Where it is kept.
- `port` (`int`): The port others reach it at. Defaults to ``51820``.
- `run` (`Optional[Callable[[str], dict]]`): Runs a script with administrator rights; for tests. Optional.
- `system` (`str`): ``windows`` or another; found out when empty. Defaults to ``''``.

### Vpn.state

```python
state() -> dict
```

Everything about it.

**Returns**

- `dict`: ``private``, ``public``, ``peers``, ``address`` and ``on``; empty before it is set up.

### Vpn._write

```python
_write(path: Path, text: str) -> None
```

Write a file only you can read.

**Arguments**

- `path` (`Path`): The file.
- `text` (`str`): Its text.

### Vpn._save

```python
_save(s: dict) -> None
```

Keep the settings and write what WireGuard reads.

**Arguments**

- `s` (`dict`): The settings.

### Vpn.server

```python
server(s: dict) -> str
```

WireGuard's file for this computer.

**Arguments**

- `s` (`dict`): The settings.

**Returns**

- `str`: The file.

### Vpn.program

```python
program(windows: bool) -> str
```

Where WireGuard is.

**Arguments**

- `windows` (`bool`): On Windows.

**Returns**

- `str`: The program; empty when it isn't installed.

### Vpn.set_up

```python
set_up(address: str) -> dict
```

Make the keys, once, and note how devices reach this computer.

**Arguments**

- `address` (`str`): An address or a name.

**Returns**

- `dict`: The settings.

### Vpn.switch

```python
switch(on: bool) -> None
```

Start it with Windows from now on, or stop it. The system asks for permission.

**Arguments**

- `on` (`bool`): On or off.

**Raises**

- `VpnError`: When WireGuard is missing or it didn't work.

### Vpn.script

```python
script(on: bool, exe: str) -> str
```

What is run with administrator rights.

**Arguments**

- `on` (`bool`): On or off.
- `exe` (`str`): WireGuard.

**Returns**

- `str`: PowerShell on Windows, otherwise a shell script.

### Vpn.add

```python
add(name: str, way: str='home') -> str
```

Let a device in.

**Arguments**

- `name` (`str`): What you call it.
- `way` (`str`): ``home`` or ``all``. Defaults to ``'home'``.

**Returns**

- `str`: The file for the device, with its private key. It isn't kept.

**Raises**

- `VpnError`: When the network isn't set up, is full or has that device already.

### Vpn.remove

```python
remove(name: str) -> str
```

Take a device's key away.

**Arguments**

- `name` (`str`): What you call it.

**Returns**

- `str`: Its name.

**Raises**

- `VpnError`: When there is no such device.
