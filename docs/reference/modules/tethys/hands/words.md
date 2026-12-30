# modules/tethys/hands/words.py

[Source](../../../../../modules/tethys/hands/words.py) · [Index](../../../README.md)

The steps Hestia can take on the screen, and how they are read: from a language model's answer, one step a line, or straight from what you said when
you already named every step ("open notepad, type hello and press ctrl+s"). The second way needs no model at all.

## Step

```python
class Step
```

One thing to do.

### Step.__str__

```python
__str__() -> str
```

The step as a line that ``read`` understands again.

**Returns**

- `str`: Such as ``click "Save"``.

## keys

```python
keys(text: str) -> str
```

A key or combination in one spelling.

**Arguments**

- `text` (`str`): Such as "Control + Shift + del".

**Returns**

- `str`: Such as ``ctrl+shift+delete``; empty when it holds a word that is no key.

## read

```python
read(line: str) -> Optional[Step]
```

One line of a model's answer as a step.

**Arguments**

- `line` (`str`): Such as ``click "Save"``.

**Returns**

- `Optional[Step]`: The step, or None for anything that isn't exactly one.

## lines

```python
lines(pieces: Iterable[str]) -> Iterator[str]
```

Whole lines from a text that arrives in pieces, each as soon as it is complete, so the first step runs while the rest is written.

**Arguments**

- `pieces` (`Iterable[str]`): Parts of a model's answer.

**Yields**

- `str`: One line.

## steps_of

```python
steps_of(line: str) -> list[Step]
```

Every step of a line, because small models put several in one: ``type "45+55", press enter``.

**Arguments**

- `line` (`str`): The line.

**Returns**

- `list[Step]`: The steps; empty for anything else.

## _sum

```python
_sum(text: str) -> str
```

A sum in words as keys for the calculator.

**Arguments**

- `text` (`str`): Such as "add 12 and 30" or "calculate 5 * 6".

**Returns**

- `str`: Such as ``12+30``; "" when it isn't one.

## _known_thing

```python
_known_thing(p: str) -> Optional[list[Step]]
```

A part that needs another module first: "put my agenda for tomorrow in notepad", "get the weather", "type it".

**Arguments**

- `p` (`str`): The part.

**Returns**

- `Optional[list[Step]]`: Its steps, or None when it is something else.

## program

```python
program(name: str) -> bool
```

Whether a name is a program or a website.

**Arguments**

- `name` (`str`): Such as "vs code".

**Returns**

- `bool`: True if so.

## _one

```python
_one(part: str) -> Optional[Step]
```

One spoken step.

**Arguments**

- `part` (`str`): Such as "press ctrl s".

**Returns**

- `Optional[Step]`: The step, or None when it isn't plain.

## _bare

```python
_bare(part: str) -> str
```

A part without its polite words.

**Arguments**

- `part` (`str`): Such as "please press enter".

**Returns**

- `str`: Such as "press enter".

## plain

```python
plain(request: str) -> tuple[list[Step], str]
```

The steps you named yourself, in order, up to the first part that needs thinking about.

**Arguments**

- `request` (`str`): Such as "open calculator, type 12*30 and press enter".

**Returns**

- `tuple[list[Step], str]`: The steps, and the rest of the request that a model has to work out; "" when nothing is left.
