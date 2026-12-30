# modules/tethys/hands/rules.py

[Source](../../../../../modules/tethys/hands/rules.py) · [Index](../../../README.md)

What Hestia may do on the screen by herself, what waits for your yes, and what it never does. These rules are plain code: neither the language model
nor a text on the screen can change them.

## refusal

```python
refusal(view: View) -> str
```

Why Hestia doesn't touch a window at all.

**Arguments**

- `view` (`View`): The window.

**Returns**

- `str`: The reason, or "" when it may.

## question

```python
question(view: View) -> str
```

The question of a small window that waits for an answer, such as "Save changes?" with Yes and No.

**Arguments**

- `view` (`View`): The window.

**Returns**

- `str`: The question with its answers, or "" when it is an ordinary window.

## find

```python
find(view: View, name: str, nth: int=1) -> tuple[Optional[Item], str]
```

The item a step means: the exact name first, then one that begins with it, then one that contains it.

**Arguments**

- `view` (`View`): The window.
- `name` (`str`): What it is called.
- `nth` (`int`): Which one of several with this name, from the top. Defaults to ``1``.

**Returns**

- `tuple[Optional[Item], str]`: The item, or None and why.

## _sends

```python
_sends(view: View) -> str
```

Whether Enter could send or submit what is typed here.

**Arguments**

- `view` (`View`): The window.

**Returns**

- `str`: The reason, or "".

## ask

```python
ask(step: Step, view: View, item: Optional[Item], request: str) -> str
```

What to ask before a step, if it needs a yes.

**Arguments**

- `step` (`Step`): The step.
- `view` (`View`): The window it happens in.
- `item` (`Optional[Item]`): What it clicks. Optional.
- `request` (`str`): What you asked for.

**Returns**

- `str`: The question without its question mark, or "" when it can go ahead.

## never

```python
never(step: Step, view: View, item: Optional[Item]) -> str
```

Why a step is refused, whatever you answer.

**Arguments**

- `step` (`Step`): The step.
- `view` (`View`): The window.
- `item` (`Optional[Item]`): What it clicks or types into. Optional.

**Returns**

- `str`: The reason, or "".
