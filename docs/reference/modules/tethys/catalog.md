# modules/tethys/catalog.py

[Source](../../../../modules/tethys/catalog.py) · [Index](../../README.md)

The commands Tethys may run, and how a sentence is matched to one.

Every operation is written down in ``modules/tethys/ops/`` with a PowerShell
template. The language model never writes or edits a command: a request either
matches a phrase here or nothing runs.

Phrases use a small notation::

    start [the] {name} service          [..] is optional, {name} is captured
    {do:enable|disable} (wifi|wi-fi)    {x:a|b} captures one of the choices
    copy {src:path} to {dst:path}       {x:type} checks the value

What you typed never becomes part of the command text. Values reach PowerShell
as data (``$P.name``), so a file called ``a'; rm b`` is only ever a file name.

## BadValue

```python
class BadValue(ValueError)
```

A captured value isn't usable. The message is shown to the user.

## Op

```python
class Op
```

One thing Tethys can do.

``before`` returns the state that ``undo`` needs (as ``$B``). ``verify`` reads the result back.
``window`` opens a visible console, for commands that ask you something themselves, such as a password.
``typed`` is the phrase to type before a risky operation; it may use the captured values.

## Step

```python
class Step
```

An operation with its values filled in.

### Step.title

```python
title() -> str
```

What this step does, in words.

**Returns**

- `str`: The operation's title with the values in it.

## op

```python
op(id: str, title: str, phrases: 'str | list[str]', script: str, **kw: Any) -> Op
```

Add an operation to the catalogue.

**Arguments**

- `id` (`str`): Dotted name, unique.
- `title` (`str`): What it does; may use ``{param}``.
- `phrases` (`'str | list[str]'`): What you can say.
- `script` (`str`): PowerShell, reading its values from ``$P``.
- `**kw` (`Any`): Other ``Op`` fields. ``covers`` may be one string of feature numbers separated by spaces.

**Returns**

- `Op`: The operation.

**Raises**

- `ValueError`: If the id is taken, or a risky operation has no typed phrase.

## read

```python
read(id: str, title: str, phrases: 'str | list[str]', script: str, **kw: Any) -> Op
```

Add an operation that only looks.

**Arguments**

- `id` (`str`): Dotted name, unique.
- `title` (`str`): What it shows.
- `phrases` (`'str | list[str]'`): What you can say.
- `script` (`str`): PowerShell that returns objects or text.
- `**kw` (`Any`): Other ``Op`` fields.

**Returns**

- `Op`: The operation.

## toggle

```python
toggle(id: str, what: str, subject: 'str | list[str]', path: str, name: str, on: int=1, off: int=0, **kw: Any) -> Op
```

Add an on/off setting that Windows keeps in one registry value. Undo puts the old value back.

**Arguments**

- `id` (`str`): Dotted name, unique.
- `what` (`str`): The setting, for the title.
- `subject` (`'str | list[str]'`): How you refer to it.
- `path` (`str`): Registry key.
- `name` (`str`): The name.
- `on` (`int`): Data that means on. Defaults to ``1``.
- `off` (`int`): Data that means off. Defaults to ``0``.
- `**kw` (`Any`): Other ``Op`` fields.

**Returns**

- `Op`: The operation.

## _clean

```python
_clean(kind: str, raw: str) -> Any
```

Check a captured value and put it in the form the scripts expect.

**Arguments**

- `kind` (`str`): The value's type in the phrase.
- `raw` (`str`): What you typed.

**Returns**

- `Any`: What was found.

**Raises**

- `BadValue`: If it can't be used.

## _Pattern

```python
class _Pattern
```

A compiled phrase.

## compile_phrase

```python
compile_phrase(phrase: str) -> _Pattern
```

Turn a phrase into a pattern that must match the whole request.

**Arguments**

- `phrase` (`str`): The phrase, in the notation at the top of this file.

**Returns**

- `_Pattern`: The pattern.

## match

```python
match(text: str) -> Optional[Step]
```

The operation a request describes, or None.

When several phrases fit, the one with the most fixed words wins, so "start the print spooler service" is a
service and not a program called "the print spooler service".

**Arguments**

- `text` (`str`): One request.

**Returns**

- `Optional[Step]`: The operation and its values.

**Raises**

- `BadValue`: If the best match has a value that can't be used.

## parse

```python
parse(text: str) -> list[Step]
```

The operations in a request: one, or several joined by "and", "then" or ";".

A joined request counts only when every part is an operation, so nothing is ever half understood.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `list[Step]`: The operations in order; empty when it isn't a request for Tethys.

**Raises**

- `BadValue`: If a value can't be used.

## suggestions

```python
suggestions(text: str, limit: int=4) -> list[str]
```

Phrases that share words with a request nothing matched.

**Arguments**

- `text` (`str`): The request.
- `limit` (`int`): How many. Defaults to ``4``.

**Returns**

- `list[str]`: Example phrases, closest first.

## example

```python
example(phrase: str, sample: Optional[Callable[[str, str], str]]=None) -> str
```

A sentence that fits a phrase, with sample values.

**Arguments**

- `phrase` (`str`): What you said.
- `sample` (`Optional[Callable[[str, str], str]]`): Gives a value for a name and type. Optional.

**Returns**

- `str`: The sentence.
