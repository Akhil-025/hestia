# modules/soteria/api_skills.py

[Source](../../../../modules/soteria/api_skills.py) · [Index](../../README.md)

Second opinions on links, sites, addresses, devices and security holes, from public services. Soteria only looks up what others have
reported: it never uploads a file and never submits a link for a public scan.

## _owner

```python
_owner(host: str) -> str
```

The registered name a host belongs to.

**Arguments**

- `host` (`str`): Such as ``login.example.co.in``.

**Returns**

- `str`: Such as ``example.co.in``.

## _age

```python
_age(host: str) -> Optional[tuple[int, str]]
```

How long a name has been registered.

**Arguments**

- `host` (`str`): The site.

**Returns**

- `Optional[tuple[int, str]]`: Days and the date; None when the registry doesn't say.

## _tricks

```python
_tricks(url: str) -> list[str]
```

Signs of a trap in the address itself; needs no service.

**Arguments**

- `url` (`str`): The link.

**Returns**

- `list[str]`: What is odd.

## _is_link

```python
_is_link(m: dict) -> bool
```

Whether the words name a site and not a file, such as bracket.gcode.

**Arguments**

- `m` (`dict`): The parts of the request.

**Returns**

- `bool`: True for a link.

## check_link

```python
check_link(so: Any, text: str, m: dict) -> tuple[str, dict]
```

What the address itself gives away and what the security services know about it.

Say, for example: "is this link safe https://example.com".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the link.

**Returns**

- `tuple[str, dict]`: The verdict with its reasons.

**Raises**

- `ValueError`: When there is no link.

## check_address

```python
check_address(so: Any, text: str, m: dict) -> tuple[str, dict]
```

What is known about an address on the internet.

Say, for example: "check the address 1.1.1.1".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``i`` is the address.

**Returns**

- `tuple[str, dict]`: Open doors, holes and reports.

**Raises**

- `ValueError`: When it isn't an address on the internet.

## domain

```python
domain(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Who registered a site, since when and until when, and where it leads.

Say, for example: "how old is the domain example.com".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``h`` is the site.

**Returns**

- `tuple[str, dict]`: The registration.

**Raises**

- `ValueError`: When the registry doesn't know it.

## breached

```python
breached(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether a company lost its customers' data, or the newest cases.

Say, for example: "was Adobe breached".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` is the company.

**Returns**

- `tuple[str, dict]`: What was lost and when.

## cve

```python
cve(so: Any, text: str, m: dict) -> tuple[str, dict]
```

What a security hole is, how bad, and how likely somebody uses it.

Say, for example: "what is CVE-2024-3094".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``c`` is its number.

**Returns**

- `tuple[str, dict]`: The hole.

**Raises**

- `ValueError`: When there is no such number.

## exploited

```python
exploited(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Holes that criminals use right now, those in programs most people have first.

Say, for example: "which security holes are being exploited".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

## device_maker

```python
device_maker(so: Any, text: str, m: dict) -> tuple[str, dict]
```

Who made a device in your network. Only the maker's half of the address is sent.

Say, for example: "who makes 44:38:39:ff:ef:57".

**Arguments**

- `so` (`Any`): Soteria.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` is the device's address.

**Returns**

- `tuple[str, dict]`: Who made a device in your network.

**Raises**

- `ValueError`: When there is no address.
