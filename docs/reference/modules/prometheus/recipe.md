# modules/prometheus/recipe.py

[Source](../../../../modules/prometheus/recipe.py) · [Index](../../README.md)

The recipe on a web page. Nearly every recipe site describes its recipe in a hidden block (schema.org/Recipe) for search
engines; that is read here, not the text around it. Demeter asks for it through the Query Port.

## _nodes

```python
_nodes(x: Any, depth: int=0) -> Iterator[dict]
```

Every object inside some data.

**Arguments**

- `x` (`Any`): The data.
- `depth` (`int`): How deep it is already. Defaults to ``0``.

**Yields**

- `dict`: The objects.

## _text

```python
_text(x: Any) -> str
```

Plain text of a value.

**Arguments**

- `x` (`Any`): A string, maybe with markup, or a list of them.

**Returns**

- `str`: One line.

## _steps

```python
_steps(x: Any) -> list[str]
```

The method as steps.

**Arguments**

- `x` (`Any`): Text, a list of texts, ``HowToStep`` or ``HowToSection``.

**Returns**

- `list[str]`: The method as steps.

## minutes

```python
minutes(t: Any) -> int
```

An ISO 8601 duration in minutes.

**Arguments**

- `t` (`Any`): Such as ``PT1H20M``.

**Returns**

- `int`: Minutes; 0 when there is none.

## read

```python
read(url: str) -> dict
```

The recipe on a page.

**Arguments**

- `url` (`str`): Its address.

**Returns**

- `dict`: ``title``, ``items``, ``steps``, ``serves``, ``minutes`` and ``url``.

**Raises**

- `ValueError`: When the page has none.
