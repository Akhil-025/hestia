# core/web_settings.py

[Source](../../../core/web_settings.py) · [Index](../README.md)

core/web_settings.py - edit config toggles from the web UI.

Two design constraints drive this file:

1. **The YAML keeps its comments.** laptop_config.yaml is mostly explanation.
   Loading and re-dumping it with PyYAML would erase every comment, so values
   are changed with a line-level edit that touches only the value text and
   leaves the trailing comment, indentation and line endings (the shipped file
   uses CRLF) alone. Before anything is written, the result is parsed again and
   compared with the original: exactly the requested keys may differ.

2. **Only a fixed list of keys can be changed.** ``SPEC`` below is the whole
   surface. It deliberately leaves out anything that sends data off the
   machine, widens what Hestia may do to the outside world (mailbox changes,
   travel providers, API tokens), carries paths or credentials, or could lock
   you out of this page (``webui.*``). Those stay edit-by-hand.

Hestia reads its config once at start-up, so a saved change applies after a
restart. The UI says so.

## Setting

```python
class Setting
```

Setting record.

## SettingsError

```python
class SettingsError(ValueError)
```

The request was refused; ``str(e)`` is safe to show the user.

## _lookup

```python
_lookup(cfg: Any, dotted: str) -> tuple[bool, Any]
```

Read a setting by its dotted name, and whether it is set at all.

**Arguments**

- `cfg` (`Any`): Configuration mapping.
- `dotted` (`str`): The setting's place, such as ``voice.wake_word``.

**Returns**

- `tuple[bool, Any]`: A setting by its dotted name.

## read_settings

```python
read_settings(config_path: str | os.PathLike) -> list[dict]
```

Every whitelisted setting with its current value, ready for the UI.

**Arguments**

- `config_path` (`str | os.PathLike`): The settings file.

**Returns**

- `list[dict]`: Every whitelisted setting with its current value, ready for the UI.

## coerce

```python
coerce(setting: Setting, value: Any) -> Any
```

Return *value* if it is acceptable for *setting*; else SettingsError.

**Arguments**

- `setting` (`Setting`): The setting.
- `value` (`Any`): The value.

**Returns**

- `Any`: The cleaned value.

**Raises**

- `SettingsError`: If ``setting.kind == 'bool'`` or ``setting.min is not None and value <
  setting.min`` or ``setting.max is not None and value > setting.max``.

## _render

```python
_render(setting: Setting, value: Any) -> str
```

Write a value the way it stands in the config file.

**Arguments**

- `setting` (`Setting`): The setting.
- `value` (`Any`): The value to work on.

**Returns**

- `str`: A value the way it stands in the config file.

## _scalar_span

```python
_scalar_span(rest: str) -> tuple[int, int]
```

(start, end) of the value in *rest*, excluding any trailing comment.

**Arguments**

- `rest` (`str`): The rest of the line.

**Returns**

- `tuple[int, int]`: (start, end) of the value in *rest*, excluding any trailing comment.

## _index_lines

```python
_index_lines(lines: list[str]) -> list[tuple[int, tuple[str, ...], re.Match, bool]]
```

(line number, key path, match, is_section_header) for every key line.

**Arguments**

- `lines` (`list[str]`): Lines of text.

**Returns**

- `list[tuple[int, tuple[str, ...], re.Match, bool]]`: The entries, each a ``tuple``.

## set_value_text

```python
set_value_text(text: str, dotted: str, rendered: str) -> str
```

Return *text* with the value at *dotted* replaced by *rendered*.

If the key is missing it is added under its parent section (the parent is
created at the end of the file if need be).

**Arguments**

- `text` (`str`): The text.
- `dotted` (`str`): The setting's place, such as ``voice.wake_word``.
- `rendered` (`str`): The value as it stands in the file.

**Returns**

- `str`: *text* with the value at *dotted* replaced by *rendered*.

**Raises**

- `SettingsError`: If ``any((p[:len(target)] == target and len(p) > len(target) for _, p, _...``.

## _without

```python
_without(cfg: Any, dotted: str) -> Any
```

*cfg* minus the key at *dotted*; sections left empty by that are dropped
too, so "section did not exist" and "section exists but is now empty"
compare equal (adding the first key of a new section must not look like a
change to something else).

**Arguments**

- `cfg` (`Any`): Configuration mapping.
- `dotted` (`str`): The setting's place, such as ``voice.wake_word``.

**Returns**

- `Any`: The settings without that part.

## apply_changes

```python
apply_changes(text: str, changes: dict[str, Any]) -> tuple[str, list[dict]]
```

Apply validated *changes* to YAML *text*; returns (new_text, summary).

Raises SettingsError if a key is not allowed, a value is invalid, or the
edit would alter anything but the requested keys.

**Arguments**

- `text` (`str`): The text.
- `changes` (`dict[str, Any]`): The settings to change, with their new values.

**Returns**

- `tuple[str, list[dict]]`: In this order: ``new_text`` and ``summary``.

**Raises**

- `SettingsError`: If ``set(validate_config(after).errors) - set(validate_config(before).er...``.

## save_settings

```python
save_settings(config_path: str | os.PathLike, changes: dict[str, Any]) -> list[dict]
```

Validate, edit, back up and atomically replace the config file.

**Arguments**

- `config_path` (`str | os.PathLike`): The settings file.
- `changes` (`dict[str, Any]`): The settings to change, with their new values.

**Returns**

- `list[dict]`: The entries, each a ``dict``.
