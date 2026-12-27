# core/api_catalogue.py

[Source](../../../core/api_catalogue.py) · [Index](../README.md)

Every service on the internet that Hestia can use: what for, whether it needs a key, how to get one, what it costs you (nothing)
and what it gets to see. ``core/api_hub.py`` asks them, ``scripts/api_keys.py`` sets them up and writes ``docs/API_KEYS.md`` from this list,
so the guide can't say something else than the program does.

``seen`` says how far an entry was checked: ``answered`` (its real answer was read on the date), ``terms`` (its terms were looked up
then) or empty (written from its published documentation).

## Service

```python
class Service
```

One service.

## _s

```python
_s(*a: object, **k: object) -> Service
```

A service, with lists taken as they come.

**Arguments**

- `*a` (`object`): The first fields.
- `**k` (`object`): The others.

**Returns**

- `Service`: The entry.

## owners

```python
owners(s: Service) -> tuple[str, ...]
```

The modules that use a service, its own first.

**Arguments**

- `s` (`Service`): The service.

**Returns**

- `tuple[str, ...]`: Such as ``("chronos", "charon")``.
