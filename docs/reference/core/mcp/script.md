# core/mcp/script.py

[Source](../../../../core/mcp/script.py) · [Index](../../README.md)

A small language, written like Python, in which an app combines several of Hestia's abilities in one go. It is read and carried out here
step by step; nothing of it is ever run as Python, so it can't reach files, the network or other programs.

What comes from a module of yours that is *sealed* stays sealed, and so does everything worked out from it. The script can add it up, sort it
and compare it, but out of the script comes only a yes or no, or how large a number is ("between 10,000 and 20,000"). Each of these answers
counts against a daily limit, because many small answers would add up to the value itself.

## ScriptError

```python
class ScriptError(ValueError)
```

The script has a mistake; the text says which and where.

## Sealed

```python
class Sealed
```

A value that comes from modules whose content doesn't leave.

## opened

```python
opened(v: Any) -> tuple[Any, frozenset]
```

A value without seals, and whose seals were on it, however deep.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- `tuple[Any, frozenset]`: The plain value and the modules.

## sealed

```python
sealed(v: Any, of: frozenset) -> Any
```

Put seals on a value.

**Arguments**

- `v` (`Any`): The value.
- `of` (`frozenset`): The modules; none leaves it open.

**Returns**

- `Any`: The value.

## size

```python
size(x: float) -> str
```

How large a number is, in steps of 1, 2 and 5.

**Arguments**

- `x` (`float`): The number.

**Returns**

- `str`: Such as "between 10,000 and 20,000".

## numbers

```python
numbers(text: Any) -> list[float]
```

The numbers in a text.

**Arguments**

- `text` (`Any`): The text, or values.

**Returns**

- `list[float]`: In their order.

## Script

```python
class Script
```

One run of a script.

### Script.__init__

```python
__init__(do: Callable[[str, bool, bool], tuple[Any, frozenset]], charge: Callable[[frozenset], None], release: Callable[[Any, frozenset], Optional[str]]) -> None
```

Say what the script may use.

**Arguments**

- `do` (`Callable[[str, bool, bool], tuple[Any, frozenset]]`): Runs an ability: the request, whether values are wanted, and whether the
  request holds or depends on something sealed -> the answer and whose seal it bears.
- `charge` (`Callable[[frozenset], None]`): Counts one answer against the limit of these modules; raises ``ScriptError`` when it is used up.
- `release` (`Callable[[Any, frozenset], Optional[str]]`): The text for a value whose modules may be read with tokens; None when they may not.

### Script._under

```python
_under() -> frozenset
```

Whose sealed values decided that the present step is reached.

**Returns**

- `frozenset`: The modules.

### Script._hide

```python
_hide(of: frozenset) -> Iterator[None]
```

While this is open, every step depends on a sealed value. A mistake in it gets no explanation, because its text would tell which way
the value decided.

**Arguments**

- `of` (`frozenset`): Whose value; none changes nothing.

**Yields**

- `None`: Nothing.

### Script._step

```python
_step(node: ast.AST) -> None
```

Count a step.

**Arguments**

- `node` (`ast.AST`): Where it is.

**Raises**

- `ScriptError`: When there are too many.

### Script._small

```python
_small(v: Any) -> Any
```

Refuse a value that would fill the memory.

**Arguments**

- `v` (`Any`): The value.

**Returns**

- `Any`: The same value.

**Raises**

- `ScriptError`: When it is too large.

### Script._apply

```python
_apply(fn: Callable, *args: Any, **kw: Any) -> Any
```

Calculate with open values and put the seals back.

**Arguments**

- `fn` (`Callable`): What to do.
- `*args` (`Any`): With what.
- `**kw` (`Any`): Named arguments.

**Returns**

- `Any`: The result.

### Script._truth

```python
_truth(node: ast.AST) -> tuple[bool, frozenset]
```

Whether a condition holds.

**Arguments**

- `node` (`ast.AST`): The condition.

**Returns**

- `tuple[bool, frozenset]`: The answer, and whose seal is on it.

### Script.run

```python
run(code: str) -> str
```

Carry out a script.

**Arguments**

- `code` (`str`): The script.

**Returns**

- `str`: What it showed.

**Raises**

- `ScriptError`: When it has a mistake. Nothing sealed is in the message.

### Script._block

```python
_block(body: list) -> None
```

Carry out statements.

**Arguments**

- `body` (`list`): The statements.

### Script._say

```python
_say(s: ast.stmt) -> None
```

Carry out one statement.

**Arguments**

- `s` (`ast.stmt`): The statement.

**Raises**

- `ScriptError`: For what the language doesn't have.

### Script._decided

```python
_decided(of: frozenset, every: list, chosen: list) -> None
```

Carry out statements that were reached because of a sealed value: whatever they could have changed is sealed afterwards.

**Arguments**

- `of` (`frozenset`): Whose value decided; none makes this an ordinary block.
- `every` (`list`): All statements that could have been chosen.
- `chosen` (`list`): Those that were.

### Script._guard

```python
_guard(of: frozenset, every: list) -> None
```

Look at statements that depend on a sealed value before any of them runs.

**Arguments**

- `of` (`frozenset`): Whose value.
- `every` (`list`): The statements.

**Raises**

- `ScriptError`: When one would give the value away.

### Script._seal_all

```python
_seal_all(every: list, of: frozenset) -> None
```

Seal every variable that statements could have changed.

**Arguments**

- `every` (`list`): The statements.
- `of` (`frozenset`): Whose seal.

### Script._for

```python
_for(s: ast.For) -> None
```

Carry out a loop over a list.

**Arguments**

- `s` (`ast.For`): The loop.

### Script._while

```python
_while(s: ast.While) -> None
```

Carry out a loop with a condition. The condition must be open, because the number of rounds would show in the time it takes.

**Arguments**

- `s` (`ast.While`): The loop.

**Raises**

- `ScriptError`: When the condition is sealed.

### Script._set

```python
_set(name: str, v: Any) -> None
```

Keep a variable.

**Arguments**

- `name` (`str`): Its name.
- `v` (`Any`): Its value.

**Raises**

- `ScriptError`: When the name is taken by the language.

### Script._assign

```python
_assign(target: ast.expr, v: Any) -> None
```

Keep a value under a name, in a list or a dict, or spread over several names.

**Arguments**

- `target` (`ast.expr`): Where to.
- `v` (`Any`): The value.

**Raises**

- `ScriptError`: When it can't be put there.

### Script._name

```python
_name(n: ast.Name) -> Any
```

The value of a variable.

**Arguments**

- `n` (`ast.Name`): The name.

**Returns**

- `Any`: Its value.

**Raises**

- `ScriptError`: When it doesn't exist.

### Script._binary

```python
_binary(op: ast.operator, a: Any, b: Any) -> Any
```

Calculate with two values.

**Arguments**

- `op` (`ast.operator`): What to do.
- `a` (`Any`): The first.
- `b` (`Any`): The second.

**Returns**

- `Any`: The result.

### Script._eval

```python
_eval(n: ast.AST) -> Any
```

Work out an expression.

**Arguments**

- `n` (`ast.AST`): The expression.

**Returns**

- `Any`: Its value.

**Raises**

- `ScriptError`: For what the language doesn't have.

### Script._at

```python
_at(n: ast.Subscript) -> Any
```

One item, or a slice.

**Arguments**

- `n` (`ast.Subscript`): The expression.

**Returns**

- `Any`: The value.

### Script._joined

```python
_joined(n: ast.JoinedStr) -> Any
```

A text with values in it.

**Arguments**

- `n` (`ast.JoinedStr`): The expression.

**Returns**

- `Any`: The text.

**Raises**

- `ScriptError`: For a format the language doesn't have.

### Script._comprehension

```python
_comprehension(n: Any) -> Any
```

A list, set or dict made in one expression.

**Arguments**

- `n` (`Any`): The expression.

**Returns**

- `Any`: The value; sealed as a whole when a sealed value decided what is in it.

### Script._call

```python
_call(n: ast.Call) -> Any
```

Use one of the functions of the language.

**Arguments**

- `n` (`ast.Call`): The expression.

**Returns**

- `Any`: The result.

**Raises**

- `ScriptError`: When there is no such function, or it is used wrongly.

### Script._method

```python
_method(n: ast.Call, args: list, kw: dict) -> Any
```

Use a method of a text, a dict or a list.

**Arguments**

- `n` (`ast.Call`): The expression.
- `args` (`list`): Its arguments.
- `kw` (`dict`): Its named arguments.

**Returns**

- `Any`: The result.

### Script._show

```python
_show(args: list) -> None
```

Give values back to the app.

**Arguments**

- `args` (`list`): Labels and values.

**Raises**

- `ScriptError`: When one is sealed and is neither a yes/no nor a number.

## _Break

```python
class _Break(Exception)
```

Leave a loop.

## _Continue

```python
class _Continue(Exception)
```

Go on with the next round.

## _Open

```python
class _Open(ScriptError)
```

A mistake in the script itself. It doesn't depend on any value, so its text may always be shown.
