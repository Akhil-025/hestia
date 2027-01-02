# core/creative.py

[Source](../../../core/creative.py) · [Index](../README.md)

Writing for Metis and Orpheus: a new text is asked from the free models on the internet first, so that the laptop stays free, and
from the model on this computer when none answers. Only the task itself goes out ("a story about a lighthouse"); text of your own
that is to be continued, judged or rewritten stays here unless ``creative.own_text`` is switched on, and so does a wish that says something
about you (``core/cloud_gate.py``).

## configure

```python
configure(config: Optional[dict]) -> None
```

Take the ``creative:`` section of the config.

**Arguments**

- `config` (`Optional[dict]`): ``cloud`` (default true), ``own_text`` (default false), ``spaces``, ``laptop_clips``. Optional.

## setting

```python
setting(name: str, default: Any=None) -> Any
```

A value of the ``creative:`` section.

**Arguments**

- `name` (`str`): Its name.
- `default` (`Any`): When it isn't there. Optional.

**Returns**

- `Any`: A value of the ``creative:`` section.

## decent

```python
decent(text: str) -> None
```

Refuse what the studio doesn't make.

**Arguments**

- `text` (`str`): The wish.

**Raises**

- `ValueError`: For sexual content, and for the voice of a real person.

## cloud_first

```python
cloud_first() -> bool
```

Whether new texts may be written on the internet.

**Returns**

- `bool`: ``creative.cloud``, unless the text at hand is your own.

## own_text

```python
class own_text
```

While this is open, prompts hold words of yours and stay on this computer.

### own_text.__init__

```python
__init__(mine: bool=True) -> None
```

Say whether they do.

**Arguments**

- `mine` (`bool`): Whether the text is yours. Defaults to ``True``.

### own_text.__enter__

```python
__enter__() -> 'own_text'
```

Begin.

**Returns**

- `own_text`: Itself.

### own_text.__exit__

```python
__exit__(*exc: Any) -> None
```

End.

**Arguments**

- `*exc` (`Any`): What was raised, if anything.

## _pollen

```python
_pollen(prompt: str) -> str
```

The free text model of Pollinations.

**Arguments**

- `prompt` (`str`): The task.

**Returns**

- `str`: The answer.

## cloud

```python
cloud(prompt: str, most: int=2500) -> tuple[str, str]
```

Ask the free models on the internet.

**Arguments**

- `prompt` (`str`): The task; this is sent, without anything that looks like a secret.
- `most` (`int`): Tokens of the answer. Defaults to ``2500``.

**Returns**

- `tuple[str, str]`: The text and who wrote it.

**Raises**

- `ValueError`: When none answers.

## write

```python
write(prompt: str, *, most: int=2500, want_json: bool=False) -> tuple[str, str]
```

Write something: on the internet when allowed, else here.

**Arguments**

- `prompt` (`str`): The task.
- `most` (`int`): Tokens of the answer. Defaults to ``2500``.
- `want_json` (`bool`): Whether JSON is wanted. Defaults to ``False``.

**Returns**

- `tuple[str, str]`: The text and who wrote it.

**Raises**

- `ValueError`: When nobody could.

## _objects

```python
_objects(text: str) -> Iterator[Any]
```

JSON values that stand in a text.

**Arguments**

- `text` (`str`): Perhaps with words or fences around the JSON.

**Yields**

- `Any`: The values, the outermost first.

## write_json

```python
write_json(prompt: str, good: Callable[[Any], bool], *, most: int=3500) -> tuple[Any, str]
```

Write something with parts, as JSON; asked a second time when the first answer can't be used.

**Arguments**

- `prompt` (`str`): The task, with the form of the answer.
- `good` (`Callable[[Any], bool]`): Whether an answer can be used.
- `most` (`int`): Tokens of the answer. Defaults to ``3500``.

**Returns**

- `tuple[Any, str]`: The parts and who wrote them.

**Raises**

- `ValueError`: When no answer could be used.
