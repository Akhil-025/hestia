# core/llm_shape.py

[Source](../../../core/llm_shape.py) · [Index](../README.md)

Brings the JSON a language model wrote into the shape its prompt asked for.

A small local model often fills the right names with the wrong kind of value: a list where a sentence belongs, a number
where a list belongs. That used to end as "the module hit an error". The prompt itself shows the shape
(``{"corrected": "...", "changes": [{"type": "..."}]}``), so it is read from there.

## shape_of

```python
shape_of(prompt: str) -> dict[str, str]
```

What kind of value each name of a prompt's template has.

**Arguments**

- `prompt` (`str`): The prompt with its JSON template.

**Returns**

- `dict[str, str]`: ``text``, ``list``, ``texts`` (a list of sentences) or ``object`` by name; a name used in two ways is left out.

## as_text

```python
as_text(value: Any) -> str
```

A value as a sentence.

**Arguments**

- `value` (`Any`): Whatever the model wrote.

**Returns**

- `str`: The words; "" for nothing.

## fit

```python
fit(value: Any, shape: dict[str, str]) -> Any
```

The same data with every named value of the kind the template shows.

**Arguments**

- `value` (`Any`): The parsed JSON.
- `shape` (`dict[str, str]`): From ``shape_of``.

**Returns**

- `Any`: The data. Missing values and null stay as they are, and names the template doesn't show are not touched.
