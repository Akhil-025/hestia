# modules/hephaestus/api_skills.py

[Source](../../../../modules/hephaestus/api_skills.py) · [Index](../../README.md)

Reference data for engineering and programming: substances, crystals, electronic parts, exact answers from Wolfram Alpha, versions
of software and how long they are kept safe, GitHub, Stack Overflow and Hacker News.

## substance

```python
substance(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Formula, molar mass, boiling and melting point, density and hazards of a substance, from PubChem.

Say, for example: "properties of the compound methanol".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is the substance.

**Returns**

- `tuple[str, dict]`: Its properties.

**Raises**

- `ValueError`: When PubChem doesn't know it.

## crystal

```python
crystal(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What the Materials Project calculated for a crystal.

Say, for example: "materials project LiFePO4".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``f`` is the formula.

**Returns**

- `tuple[str, dict]`: The most stable forms.

**Raises**

- `ValueError`: When there is none.

## wolfram

```python
wolfram(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

An exact answer from Wolfram Alpha.

Say, for example: "ask wolfram the moment of inertia of a hollow sphere".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the question.

**Returns**

- `tuple[str, dict]`: The answer.

**Raises**

- `ValueError`: When it has none.

## part

```python
part(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Electronic parts at Mouser: price, stock, data sheet.

Say, for example: "find the part STM32F103".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the part.

**Returns**

- `tuple[str, dict]`: Electronic parts at Mouser: price, stock, data sheet.

**Raises**

- `ValueError`: When there is none.

## package_version

```python
package_version(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The newest version of a package or program.

Say, for example: "latest version of numpy".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the package.

**Returns**

- `tuple[str, dict]`: The version and when it came.

**Raises**

- `ValueError`: When nobody knows it.

## _cycles

```python
_cycles(product: str) -> Optional[list]
```

The versions of a program at endoflife.date.

**Arguments**

- `product` (`str`): Its name.

**Returns**

- `Optional[list]`: The newest first, or None.

## still_supported

```python
still_supported(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether a version of a program still gets security updates.

Say, for example: "is python 3.10 still supported".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``p`` is the program, ``v`` the version.

**Returns**

- `tuple[str, dict]`: The answer.

**Raises**

- `ValueError`: When it isn't known.

## github

```python
github(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Your GitHub notifications and issues, or facts about a project.

Say, for example: "my github notifications".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``r`` is a project.

**Returns**

- `tuple[str, dict]`: What there is.

**Raises**

- `ValueError`: When the project doesn't exist or there is no token.

## stack_overflow

```python
stack_overflow(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The best answered questions on Stack Overflow.

Say, for example: "stack overflow merge two dataframes".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the question.

**Returns**

- `tuple[str, dict]`: Questions with the start of the best answer.

**Raises**

- `ValueError`: When there is none.

## tech_news

```python
tech_news(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

The front page of Hacker News, or its stories about a subject.

Say, for example: "what's on hacker news".

**Arguments**

- `engine` (`Any`): Hephaestus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is a subject.

**Returns**

- `tuple[str, dict]`: The stories.

**Raises**

- `ValueError`: When there is none.
