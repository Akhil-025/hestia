# modules/aeolus/bridge.py

[Source](../../../../modules/aeolus/bridge.py) · [Index](../../README.md)

Talks to Home Assistant, the free hub that runs in your house and already speaks Matter, Thread, Zigbee, Z-Wave,
Wi-Fi, Bluetooth and MQTT, and links to Google Home, Apple Home and Alexa. Aeolus uses its local REST API, so nothing
goes to a cloud unless you set a ``fallback_url`` for when the local address can't be reached.

The access token comes from an environment variable, never from chat or the config file.

## HomeError

```python
class HomeError(RuntimeError)
```

The house couldn't be reached or refused. The message is shown to the user.

## Device

```python
class Device
```

One thing in the house, as Home Assistant or you reported it.

### Device.online

```python
online() -> bool
```

Whether the device can be reached.

**Returns**

- `bool`: False when the hub reports it as unavailable.

### Device.number

```python
number() -> Optional[float]
```

The state as a number.

**Returns**

- `Optional[float]`: The number, or None.

## _http

```python
_http(method: str, url: str, token: str, body: Any, timeout: float) -> bytes
```

Send one request.

**Arguments**

- `method` (`str`): HTTP method.
- `url` (`str`): Address.
- `token` (`str`): Access token.
- `body` (`Any`): JSON body, or None.
- `timeout` (`float`): Seconds to wait.

**Returns**

- `bytes`: The reply.

## _local

```python
_local(url: str) -> bool
```

Whether an address is on the home network.

**Arguments**

- `url` (`str`): The address.

**Returns**

- `bool`: True for private addresses and ``.local`` names.

## _stamp

```python
_stamp(text: Any) -> float
```

An ISO time as seconds since 1970.

**Arguments**

- `text` (`Any`): The time.

**Returns**

- `float`: Seconds, or 0.

## HomeAssistant

```python
class HomeAssistant
```

One Home Assistant, which is one property.

### HomeAssistant.__init__

```python
__init__(name: str, url: str, token_env: str='HOME_ASSISTANT_TOKEN', fallback_url: str='', timeout: float=8.0, http: Optional[Callable[..., bytes]]=None) -> None
```

Describe the hub; nothing is contacted yet.

**Arguments**

- `name` (`str`): The property's name.
- `url` (`str`): Its local address, such as ``http://homeassistant.local:8123``.
- `token_env` (`str`): Environment variable that holds the access token. Defaults to ``'HOME_ASSISTANT_TOKEN'``.
- `fallback_url` (`str`): Address to use when the local one can't be reached. Defaults to ``''``.
- `timeout` (`float`): Seconds to wait for a reply. Defaults to ``8.0``.
- `http` (`Optional[Callable[..., bytes]]`): Sends requests; for tests. Optional.

### HomeAssistant._call

```python
_call(method: str, path: str, body: Any=None, timeout: Optional[float]=None) -> bytes
```

Call the API at the local address, then at the fallback.

**Arguments**

- `method` (`str`): HTTP method.
- `path` (`str`): API path.
- `body` (`Any`): JSON body. Optional.
- `timeout` (`Optional[float]`): Seconds to wait. Optional.

**Returns**

- `bytes`: The reply.

**Raises**

- `HomeError`: If neither address works, or the hub refuses.

### HomeAssistant._refresh_rooms

```python
_refresh_rooms() -> None
```

Read which room, floor and model each device has; kept for ten minutes.

### HomeAssistant.devices

```python
devices() -> list[Device]
```

Every device with its state now.

**Returns**

- `list[Device]`: Every device with its state now.

**Raises**

- `HomeError`: If the hub can't be reached.

### HomeAssistant.sun

```python
sun() -> dict
```

The next sunrise and sunset.

**Returns**

- `dict`: ``sunrise`` and ``sunset`` in seconds since 1970; empty when the hub doesn't say.

### HomeAssistant.place

```python
place() -> Optional[tuple[float, float]]
```

Where the house is.

**Returns**

- `Optional[tuple[float, float]]`: Latitude and longitude, or None.

### HomeAssistant.call

```python
call(service: str, device: str='', data: Optional[dict]=None) -> None
```

Ask the hub to do something.

**Arguments**

- `service` (`str`): Such as ``light.turn_on``.
- `device` (`str`): The device's id. Defaults to ``''``.
- `data` (`Optional[dict]`): Extra values. Optional.

**Raises**

- `HomeError`: If it couldn't be done.

### HomeAssistant.snapshot

```python
snapshot(device: str) -> bytes
```

A still picture from a camera.

**Arguments**

- `device` (`str`): The camera's id.

**Returns**

- `bytes`: The image.

**Raises**

- `HomeError`: If the camera gave none.

### HomeAssistant.history

```python
history(device: str, start: float) -> list[tuple[float, str]]
```

What the hub recorded for one device.

**Arguments**

- `device` (`str`): Its id.
- `start` (`float`): From when, in seconds since 1970.

**Returns**

- `list[tuple[float, str]]`: Time and state, oldest first.

### HomeAssistant.flows

```python
flows() -> list[dict]
```

Devices the hub has found on the network and that aren't set up yet.

**Returns**

- `list[dict]`: Each with ``title``.
