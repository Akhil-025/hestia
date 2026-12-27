# core/web_push.py

[Source](../../../core/web_push.py) · [Index](../README.md)

Notifications that reach a phone, tablet or computer even when Hestia's page is closed (the Web Push standard).

Hestia signs each message with its own key (VAPID, RFC 8292) and encrypts it for that one browser (RFC 8291), so the
push service of Apple, Google, Mozilla or Microsoft that carries it can't read it. Only ``cryptography`` is needed.

## b64

```python
b64(data: bytes) -> str
```

Encode for a URL.

**Arguments**

- `data` (`bytes`): The bytes.

**Returns**

- `str`: URL-safe base64 without padding.

## unb64

```python
unb64(text: str) -> bytes
```

Decode URL-safe base64.

**Arguments**

- `text` (`str`): The text, with or without padding.

**Returns**

- `bytes`: The bytes.

## _point

```python
_point(key: Any) -> bytes
```

A public key as 65 bytes.

**Arguments**

- `key` (`Any`): The public key.

**Returns**

- `bytes`: The uncompressed point.

## _derive

```python
_derive(salt: bytes, secret: bytes, info: bytes, size: int) -> bytes
```

HKDF with SHA-256.

**Arguments**

- `salt` (`bytes`): Random bytes that make each key different.
- `secret` (`bytes`): The input.
- `info` (`bytes`): The purpose.
- `size` (`int`): Bytes wanted.

**Returns**

- `bytes`: The key.

## encrypt

```python
encrypt(text: bytes, p256dh: str, auth: str, *, salt: Optional[bytes]=None, sender: Any=None) -> bytes
```

Encrypt a message for one browser (aes128gcm).

**Arguments**

- `text` (`bytes`): At most 3,000 bytes.
- `p256dh` (`str`): The browser's public key.
- `auth` (`str`): The browser's secret.
- `salt` (`Optional[bytes]`): 16 bytes; random when omitted. Optional.
- `sender` (`Any`): A one-time private key; new when omitted.

**Returns**

- `bytes`: The body to send.

## WebPush

```python
class WebPush
```

Sends notifications to browsers.

### WebPush.__init__

```python
__init__(key_file: str, contact: str='mailto:hestia@localhost.invalid', services: tuple=SERVICES, opener: Optional[Callable]=None) -> None
```

Load the signing key, or make one.

**Arguments**

- `key_file` (`str`): Where the key is kept.
- `contact` (`str`): Who runs this sender, as the standard asks. Defaults to an address that goes nowhere.
- `services` (`tuple`): Allowed hosts; one that starts with a dot allows everything below it.
- `opener` (`Optional[Callable]`): Sends a request; the standard library's when omitted. Optional.

### WebPush.allowed

```python
allowed(endpoint: str) -> bool
```

Whether an address belongs to a browser's push service.

**Arguments**

- `endpoint` (`str`): The address.

**Returns**

- `bool`: True if so.

### WebPush._token

```python
_token(endpoint: str) -> str
```

The signed statement of who is sending.

**Arguments**

- `endpoint` (`str`): Where to.

**Returns**

- `str`: A JWT for that service, valid for twelve hours.

### WebPush.send

```python
send(sub: dict, message: dict, *, urgent: bool=False, ttl: int=6 * 3600) -> str
```

Send one notification.

**Arguments**

- `sub` (`dict`): The browser's subscription.
- `message` (`dict`): What the page's service worker shows.
- `urgent` (`bool`): Whether it may wake a sleeping phone. Defaults to ``False``.
- `ttl` (`int`): Seconds the service keeps it for a device that is off. Defaults to six hours.

**Returns**

- `str`: ``sent``, ``gone`` (the browser no longer wants them) or ``failed``.
