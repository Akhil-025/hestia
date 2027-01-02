# core/mcp/access.py

[Source](../../../../core/mcp/access.py) · [Index](../../README.md)

Which of Hestia's abilities an app may use. Nothing of yours is open at the start; you open one module at a time.

    open     calculators and public facts (``core/aide.py``); every app may use them
    sealed   an app can calculate with what the module says, but gets only a yes/no or the size of a number (``script.py``)
    masked   an app reads what the module says, with tokens for names, contacts, places and numbers (``veil.py``)
    asks     changes something; each single one waits for your yes, which you give to Hestia and not to the app
    closed   everything else

## part

```python
part(intent: str) -> str
```

The part of Hestia whose setting counts for an ability.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `str`: A module's name.

## Access

```python
class Access
```

What you opened, and how much of it was used today.

### Access.__init__

```python
__init__(config: Optional[dict]=None) -> None
```

Read the settings.

**Arguments**

- `config` (`Optional[dict]`): The ``mcp_server`` section: ``read`` (module to ``sealed`` or ``masked``) and ``change`` (modules). Optional.

### Access._book

```python
_book() -> object
```

Where your words about this are kept.

**Returns**

- `object`: The book.

### Access.level

```python
level(module: str) -> str
```

How far a module is open for reading.

**Arguments**

- `module` (`str`): The module.

**Returns**

- `str`: One of ``LEVELS``; "closed" also when that can't be read.

### Access.changes

```python
changes(module: str) -> bool
```

Whether an app may ask for a change in a module.

**Arguments**

- `module` (`str`): The module.

**Returns**

- `bool`: True if so; you are still asked each time.

### Access.set

```python
set(module: str, *, level: Optional[str]=None, change: Optional[bool]=None) -> None
```

Keep what you decided.

**Arguments**

- `module` (`str`): The module.
- `level` (`Optional[str]`): One of ``LEVELS``. Optional.
- `change` (`Optional[bool]`): Whether apps may ask for changes. Optional.

**Raises**

- `ValueError`: For a module that is never opened.

### Access.right

```python
right(intent: str) -> str
```

What an app may do with an ability.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `str`: ``open``, ``sealed``, ``masked``, ``asks`` or ``closed``.

### Access.charge

```python
charge(app: str, modules: frozenset) -> None
```

Count one answer about sealed values.

**Arguments**

- `app` (`str`): The app.
- `modules` (`frozenset`): Whose values they are; a masked module costs nothing.

**Raises**

- `PermissionError`: When today's answers are used up.
