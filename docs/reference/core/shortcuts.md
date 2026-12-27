# core/shortcuts.py

[Source](../../../core/shortcuts.py) · [Index](../README.md)

/shortcuts: saved commands you run by typing (or saying) "/name". A shortcut can be any Hestia request, not just a
search prompt - "/standup" -> "what needs my attention and what's on my calendar today" - and takes arguments:
"{input}" in the saved text is replaced by whatever follows the name ("/eli5 quantum tunnelling"); without it the
argument is appended. Several requests chained with " then " run one after another.

Stored in data/shortcuts.json.

## Shortcuts

```python
class Shortcuts
```

Your own short commands: ``/name`` runs the requests you saved under it.

### Shortcuts.__init__

```python
__init__(path='data/shortcuts.json')
```

Initialise the ``Shortcuts``.

**Arguments**

- `path` (`str`): Filesystem path to work on. Defaults to ``'data/shortcuts.json'``.

### Shortcuts._load

```python
_load() -> dict
```

Read the shortcuts; none when there is no file.

**Returns**

- `dict`: What was read.

### Shortcuts._save

```python
_save(data: dict) -> None
```

Save the shortcuts, never leaving half a file.

**Arguments**

- `data` (`dict`): Input data.

### Shortcuts.all

```python
all() -> dict
```

Every shortcut and what it does.

**Returns**

- `dict`: Every shortcut and what it does.

### Shortcuts.save

```python
save(name: str, command: str) -> str
```

Save a shortcut under a name.

**Arguments**

- `name` (`str`): Name to use.
- `command` (`str`): What the shortcut stands for.

**Returns**

- `str`: The text.

**Raises**

- `ValueError`: If ``command.lstrip().startswith('/')``.

### Shortcuts.delete

```python
delete(name: str) -> bool
```

Delete a shortcut.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `bool`: True if that was done, otherwise False.

### Shortcuts.expand

```python
expand(text: str) -> Optional[list[str]]
```

'/name args' -> the requests to run, or None when text isn't a known shortcut.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[list[str]]`: The entries, each a ``str``.

## parse_save

```python
parse_save(text: str) -> Optional[tuple[str, str]]
```

'save shortcut /standup: what's on my calendar today' / 'create a shortcut called brief that ...'.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[tuple[str, str]]`: The parsed save.
