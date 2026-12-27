# scripts/new_intent.py

[Source](../../../scripts/new_intent.py) · [Index](../README.md)

Adding an intent to Hestia means editing four files that must agree (the contract tests fail if they don't):

  1. modules/hecate/intent_registry.py   intent -> module (what Hecate routes on), and bumps REGISTRY_VERSION (MINOR)
  2. config/nlu_prompt.txt               the "Valid intents" list, plus a few-shot example
  3. config/nlu_examples.yaml            regenerated from the prompt by scripts/build_nlu_examples.py
  4. config/intent_aliases.yaml          optional phrases that skip the LLM entirely

This script does all of that in one go, records the intent in tests/snapshots/intent_snapshot.json, and prints the
handler stub you still have to write in the module's engine.

    python scripts/new_intent.py --module pluto --intent pluto_my_thing \
        --example "do my thing with 5000" --entities '{"amount": "5000"}' --response "On it." \
        --alias "do my thing" --alias "my thing please"

    --dry-run      show what would change, write nothing
    --no-build     do not regenerate nlu_examples.yaml (the contract test then reminds you)
    --root PATH    work on another checkout (used by the tests)

It refuses to run if the intent already exists, if the name is not snake_case, or if an alias phrase is already used.

## ScaffoldError

```python
class ScaffoldError(ValueError)
```

Raised for scaffold errors.

## read

```python
read(path: Path) -> str
```

Read a file with its line endings as they are.

**Arguments**

- `path` (`Path`): Filesystem path to work on.

**Returns**

- `str`: A file with its line endings as they are.

## write

```python
write(path: Path, text: str) -> None
```

Write a file with its line endings as they are.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `text` (`str`): The text to work on.

## _split

```python
_split(text: str) -> tuple[bool, list[str]]
```

Split a file into lines and remember their endings.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[bool, list[str]]`: The parts.

## _join

```python
_join(crlf: bool, lines: list[str]) -> str
```

Join lines with the endings they had.

**Arguments**

- `crlf` (`bool`): Whether lines end in the Windows way.
- `lines` (`list[str]`): Lines of text.

**Returns**

- `str`: The finished text.

## registry_entries

```python
registry_entries(text: str) -> dict[str, str]
```

Read the intents and their modules from the registry's source.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict[str, str]`: The intents and their modules from the registry's source.

**Raises**

- `ScaffoldError`: With the message "INTENT_MODULE_MAP not found in the registry".

## add_to_registry

```python
add_to_registry(text: str, intent: str, module: str) -> str
```

Add an intent to the registry's source.

**Arguments**

- `text` (`str`): The text to work on.
- `intent` (`str`): Intent name.
- `module` (`str`): The module to work with.

**Returns**

- `str`: The finished text.

**Raises**

- `ScaffoldError`: If ``intent in entries``.

## bump_registry_version

```python
bump_registry_version(text: str) -> tuple[str, str]
```

MINOR bump (an addition, per CONTRIBUTING.md): 2.25.3 -> 2.26.0. Returns (new text, new version).

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `tuple[str, str]`: MINOR bump (an addition, per CONTRIBUTING.md): 2.25.3 -> 2.26.0.

**Raises**

- `ScaffoldError`: If ``not m``.

## prompt_intents

```python
prompt_intents(text: str) -> set[str]
```

Read the intents that the prompt names.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `set[str]`: The intents that the prompt names.

## add_to_prompt

```python
add_to_prompt(text: str, intent: str, example: str, entities: dict, response: str, confidence: float=0.92) -> str
```

Add an intent and its example to the prompt.

**Arguments**

- `text` (`str`): The text to work on.
- `intent` (`str`): Intent name.
- `example` (`str`): A sentence that should lead to the intent.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `response` (`str`): Response to inspect.
- `confidence` (`float`): How sure the answer is, from 0 to 1. Defaults to ``0.92``.

**Returns**

- `str`: The finished text.

**Raises**

- `ScaffoldError`: If ``f'User: {example}\n' in text.replace('\r\n', '\n')``.

## alias_map

```python
alias_map(text: str) -> dict[str, list[str]]
```

Read the fixed phrases of each intent.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `dict[str, list[str]]`: The fixed phrases of each intent.

## add_aliases

```python
add_aliases(text: str, intent: str, phrases: list[str]) -> str
```

Add fixed phrases for an intent.

**Arguments**

- `text` (`str`): The text to work on.
- `intent` (`str`): Intent name.
- `phrases` (`list[str]`): The phrases.

**Returns**

- `str`: The finished text.

**Raises**

- `ScaffoldError`: If ``intent in existing``.

## add_to_snapshot

```python
add_to_snapshot(text: str, intent: str, module: str) -> str
```

Add an intent to the snapshot that the tests compare with.

**Arguments**

- `text` (`str`): The text to work on.
- `intent` (`str`): Intent name.
- `module` (`str`): The module to work with.

**Returns**

- `str`: The finished text.

## handler_stub

```python
handler_stub(module: str, intent: str) -> str
```

Write the beginning of a method that answers an intent.

**Arguments**

- `module` (`str`): The module to work with.
- `intent` (`str`): Intent name.

**Returns**

- `str`: The beginning of a method that answers an intent.

## validate

```python
validate(intent: str, module: str, example: str, entities: dict, registry_text: str) -> None
```

Refuse a new intent whose name, module or example isn't in order.

**Arguments**

- `intent` (`str`): Intent name.
- `module` (`str`): The module to work with.
- `example` (`str`): A sentence that should lead to the intent.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `registry_text` (`str`): The source of the registry.

**Raises**

- `ScaffoldError`: If ``not isinstance(entities, dict)``.

## main

```python
main(argv=None) -> int
```

Add a new intent everywhere it has to be known.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
