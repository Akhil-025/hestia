# core/device_web.py

[Source](../../../core/device_web.py) · [Index](../README.md)

The web side of the device hub (``core/devices.py``): who may open what, the pages for joining, for managing devices and
for a TV, and the addresses the companion and phone automations talk to.

What each kind of key opens is decided in one place, ``gate``:

* no key            the pages for joining and the page a TV starts on
* ``tv``            ``/tv`` and ``/api/tv/...``
* ``sync``, ``ask`` ``/api/device/...`` (``ask`` may also put questions)
* ``owner``         everything

## is_local

```python
is_local(ui: Any) -> bool
```

Whether a request comes from a browser on this computer, not through a tunnel or a borrowed name.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `bool`: True if so.

## who

```python
who(ui: Any) -> Optional[Device]
```

The device whose key came with this request.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `Optional[Device]`: The device, or None.

## origin

```python
origin(ui: Any) -> str
```

Where a request counts as coming from.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `str`: ``web`` for another device; empty for this computer and for a device you trust like it.

## phone_of

```python
phone_of(ui: Any) -> Optional[Asker]
```

The phone or tablet that asks, with what it can do by itself.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `Optional[Asker]`: The phone; None for a computer.

## gate

```python
gate(ui: Any) -> Any
```

Decide what a request with a device's key, or with none, may open.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `Any`: True to let it in, a response to refuse it, or None when the other ways to sign in decide.

## guess

```python
guess(agent: str) -> tuple[str, str, str]
```

What a browser runs on.

**Arguments**

- `agent` (`str`): Its User-Agent.

**Returns**

- `tuple[str, str, str]`: Kind, system and a name to start with.

## _address

```python
_address(ui: Any) -> str
```

The address other devices should use.

**Arguments**

- `ui` (`Any`): The web UI.

**Returns**

- `str`: ``devices.address`` from the config, the name this request used, or this computer's address at home.

## home_address

```python
home_address() -> str
```

This computer's address in the home network.

**Returns**

- `str`: The address; 127.0.0.1 without a network.

## _qr

```python
_qr(text: str) -> str
```

A QR code as SVG.

**Arguments**

- `text` (`str`): What it holds.

**Returns**

- `str`: The picture; empty when ``segno`` isn't installed.

## _let_in

```python
_let_in(ui: Any, d: Device, token: str) -> Response
```

Give a browser its key as a cookie that scripts can't read.

**Arguments**

- `ui` (`Any`): The web UI.
- `d` (`Device`): The device.
- `token` (`str`): Its key.

**Returns**

- `Response`: The answer.

## _seconds

```python
_seconds(default: float) -> float
```

How long a request is willing to wait.

**Arguments**

- `default` (`float`): When it doesn't say.

**Returns**

- `float`: Between 0 and 40 seconds.

## _register_install_assets

```python
_register_install_assets(app: Any) -> None
```

Serve the files a phone needs to install the page as an app.

**Arguments**

- `app` (`Any`): The Flask app.

## register

```python
register(ui: Any) -> None
```

Add every page and address to the web UI.

**Arguments**

- `ui` (`Any`): The web UI, with ``devices`` set.

## answer

```python
answer(ui: Any, d: Device, text: str) -> dict
```

Carry out a spoken or typed request from a phone.

**Arguments**

- `ui` (`Any`): The web UI.
- `d` (`Device`): The phone.
- `text` (`str`): The request.

**Returns**

- `dict`: ``response`` as written, ``say`` as it should be spoken, ``do`` for the phone, ``open`` with the first link among
  those, and ``listen`` when Hestia waits for your answer.

## _take

```python
_take(hub: DeviceHub, source: str, target: str) -> Any
```

Put what a request carries on the shelf: files from a form, a raw body with ``?name=``, or a text.

**Arguments**

- `hub` (`DeviceHub`): The part that keeps the paired devices.
- `source` (`str`): Who gives it.
- `target` (`str`): Whom it is for; a device's id or empty.

**Returns**

- `Any`: The last item, or an error with its status.

## deliver

```python
deliver(hub: DeviceHub, d: Device, item: dict) -> str
```

Bring an item on the shelf to its device.

**Arguments**

- `hub` (`DeviceHub`): The part that keeps the paired devices.
- `d` (`Device`): The device.
- `item` (`dict`): The entry.

**Returns**

- `str`: ``there`` when the device has it, ``told`` when it got a notification, ``shelf`` when it only waits there.
