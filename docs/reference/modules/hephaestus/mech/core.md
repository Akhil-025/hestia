# modules/hephaestus/mech/core.py

[Source](../../../../../modules/hephaestus/mech/core.py) · [Index](../../../README.md)

The calculator framework: a calculator declares its parameters (dimension + the words people use for them), and
``solve`` works out from plain English which number is which.

    "cantilever 2 m long, 5 kN at the tip, 50x100 mm steel"
      -> length = 2 m (dimension L, 'long' follows it), load = 5 kN (only force), section 50x100 mm, material S235

Numbers are matched to parameters by the words just before or after them; a number with a unit no word claims goes
to the first required parameter of that dimension. A missing required value produces a question that names exactly
what is missing, with an example. Parameters can also arrive as NLU entities ({"length": "2 m"}).

## MissingInput

```python
class MissingInput(Exception)
```

Raised by a calculator that needs one of several alternative inputs.

## Param

```python
class Param
```

Param record.

## Calc

```python
class Calc
```

Calc record.

## Ctx

```python
class Ctx
```

Ctx record.

### Ctx.has

```python
has(*names) -> bool
```

Return whether there is so.

**Arguments**

- `*names`: The names to try, in this order.

**Returns**

- `bool`: True if there is so, otherwise False.

### Ctx.word

```python
word(rx: str) -> bool
```

Whether a pattern occurs in the request.

**Arguments**

- `rx` (`str`): The pattern to look for.

**Returns**

- `bool`: True if a pattern occurs in the request, otherwise False.

### Ctx.f

```python
f(value, dim, n=4) -> str
```

Write a value with its unit, in your system.

**Arguments**

- `value`: The value to work on.
- `dim`: What the unit measures, such as ``length``.
- `n` (`int`): How many digits count. Defaults to ``4``.

**Returns**

- `str`: A value with its unit.

## register

```python
register(calc: Calc) -> Calc
```

Add a calculation to the list that requests are matched with.

**Arguments**

- `calc` (`Calc`): The calculation to add.

**Returns**

- `Calc`: The ``Calc``.

## detect

```python
detect(text: str, domain: Optional[str]=None) -> Optional[Calc]
```

Find the calculation that a request fits best.

**Arguments**

- `text` (`str`): The text to work on.
- `domain` (`Optional[str]`): The field, such as ``fluids``; None looks in all.

**Returns**

- `Optional[Calc]`: The calculation that a request fits best.

## _material_spans

```python
_material_spans(text: str) -> list[tuple[int, int]]
```

Mark where materials are named, so that "6061" isn't read as a number.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `list[tuple[int, int]]`: The entries, each a ``tuple``.

## extract

```python
extract(params: list[Param], text: str, entities: Optional[dict]=None) -> tuple[dict, dict]
```

(values by param name in SI, raw Quantity by name).

**Arguments**

- `params` (`list[Param]`): The details to send along.
- `text` (`str`): The text to work on.
- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.

**Returns**

- `tuple[dict, dict]`: The parsed value.

## _value

```python
_value(p: Param, q: Quantity)
```

The value of a quantity in basic units; for a difference in temperature the difference.

**Arguments**

- `p` (`Param`): The input that the formula needs.
- `q` (`Quantity`): The search query.

**Returns**

- The value of a quantity in basic units; for a difference in temperature the difference.

## Outcome

```python
class Outcome
```

Outcome record.

## solve

```python
solve(text: str, entities: Optional[dict]=None, domain: Optional[str]=None, calc: Optional[Calc]=None, pending: Optional[dict]=None) -> Optional[Outcome]
```

Run the calculator *text* asks for. None when no calculator matches. *pending* (a dict owned by the caller)
remembers a calculation that was missing inputs, so "the load is 5 kN" can finish it.

**Arguments**

- `text` (`str`): The text.
- `entities` (`Optional[dict]`): Entities the NLU extracted for this request. Optional.
- `domain` (`Optional[str]`): The field, such as ``fluids``; None looks in all.
- `calc` (`Optional[Calc]`): The calculation to use; found from the words when left out.
- `pending` (`Optional[dict]`): *pending* (a dict owned by the caller) remembers a calculation that was
  missing inputs, so "the load is 5 kN" can finish it. Optional.

**Returns**

- `Optional[Outcome]`: The ``Outcome``. None if ``calc is None``.

**Raises**

- `MissingInput`: If ``missing``.

## need_material_or

```python
need_material_or(ctx: Ctx, value_name: str, attr: str, label: str)
```

The value the user gave, else the material's property, else ask.

**Arguments**

- `ctx` (`Ctx`): Conversation context (recent turns, user details and similar).
- `value_name` (`str`): What is missing, in words.
- `attr` (`str`): Attribute name.
- `label` (`str`): Label text.

**Returns**

- The value the user gave, else the material's property, else ask.

**Raises**

- `MissingInput`: When nothing above fits.
