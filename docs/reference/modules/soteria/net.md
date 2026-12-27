# modules/soteria/net.py

[Source](../../../../modules/soteria/net.py) · [Index](../../README.md)

Who is on the home network, and what is open to it. Everything here only looks: it reads this computer's own tables, sends
one harmless packet to each address so that they fill, and tries a few well-known doors on devices in the same network.

## _run

```python
_run(*args: str, seconds: int=15) -> str
```

What a program of the system prints.

**Arguments**

- `*args` (`str`): The program and its arguments.
- `seconds` (`int`): How long it may take. Defaults to ``15``.

**Returns**

- `str`: Its output; empty when it can't run.

## address

```python
address() -> str
```

This computer's address in the home network.

**Returns**

- `str`: The address; empty when there is no network.

## network

```python
network(own: str='') -> Optional[ipaddress.IPv4Network]
```

The home network this computer is in.

Say, for example: "who is on my wifi".

**Arguments**

- `own` (`str`): Its address; found out when empty. Defaults to ``''``.

**Returns**

- `Optional[ipaddress.IPv4Network]`: The network, at most 1,024 addresses; None when there is none that is private.

## parse_neighbours

```python
parse_neighbours(text: str) -> dict[str, str]
```

Addresses and hardware addresses from ``arp -a``, ``ip neigh`` or ``/proc/net/arp``.

**Arguments**

- `text` (`str`): The output.

**Returns**

- `dict[str, str]`: Address to hardware address, in small letters with colons.

## neighbours

```python
neighbours(net: Optional[ipaddress.IPv4Network]=None, sweep: bool=True) -> dict[str, str]
```

The devices on the home network now.

**Arguments**

- `net` (`Optional[ipaddress.IPv4Network]`): The network; found out when omitted. Optional.
- `sweep` (`bool`): Say hello to every address first, so that quiet ones show up. Defaults to ``True``.

**Returns**

- `dict[str, str]`: Address to hardware address.

## gateway

```python
gateway() -> str
```

The router's address.

**Returns**

- `str`: The address; empty when it can't be found.

## parse_wifi

```python
parse_wifi(text: str) -> dict
```

The Wi-Fi from ``netsh wlan show interfaces`` or ``nmcli``.

**Arguments**

- `text` (`str`): The output.

**Returns**

- `dict`: ``name``, ``lock`` (how it is protected) and ``good``; empty without Wi-Fi.

## wifi

```python
wifi() -> dict
```

The Wi-Fi this computer is on.

**Returns**

- `dict`: See ``parse_wifi``.

## doors

```python
doors(addresses: Iterable[str], net: Optional[ipaddress.IPv4Network]=None, wait: float=0.6, which: Optional[Iterable[int]]=None) -> dict[str, list[int]]
```

Which well-known doors are open on devices in the home network. Nothing is tried once a door opens.

**Arguments**

- `addresses` (`Iterable[str]`): The devices.
- `net` (`Optional[ipaddress.IPv4Network]`): The home network; others are refused. Optional.
- `wait` (`float`): Seconds for each door. Defaults to ``0.6``.
- `which` (`Optional[Iterable[int]]`): The doors; ``DOORS`` when omitted. Optional.

**Returns**

- `dict[str, list[int]]`: Address to open doors, for the devices that have any.

## upnp

```python
upnp(wait: float=2.0) -> list[str]
```

Routers that let any program in the house open them to the internet (UPnP).

**Arguments**

- `wait` (`float`): Seconds to listen. Defaults to ``2.0``.

**Returns**

- `list[str]`: Their addresses.

## listening

```python
listening() -> list[dict]
```

Programs on this computer that other devices can reach, if the firewall lets them.

**Returns**

- `list[dict]`: ``port`` and ``program``, one line for each pair.

## random_address

```python
random_address(mac: str) -> bool
```

Whether a device hides its real hardware address, as phones do.

**Arguments**

- `mac` (`str`): The address.

**Returns**

- `bool`: True if so.

## worst

```python
worst(open_doors: dict[str, list[int]]) -> list[tuple[str, int]]
```

The doors that are dangerous wherever they are open.

**Arguments**

- `open_doors` (`dict[str, list[int]]`): From ``doors``.

**Returns**

- `list[tuple[str, int]]`: Address and door.

## outside

```python
outside(get: Any=None) -> str
```

The address the internet sees, asked from api.ipify.org.

**Arguments**

- `get` (`Any`): Fetches an address; for tests. Optional.

**Returns**

- `str`: The address.

**Raises**

- `OSError`: When it can't be found out.
