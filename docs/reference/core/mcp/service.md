# core/mcp/service.py

[Source](../../../../core/mcp/service.py) · [Index](../../README.md)

What other AI apps can do with Hestia. She has more than a thousand abilities, but an app sees six tools, because a long list fills its memory
and makes it choose badly:

    hestia_find        which ability fits
    hestia_do          use one, in plain words
    hestia_script      combine many in one go; also the only way to calculate with sealed values
    hestia_check       is my draft right? sums, units, and every number against its receipt
    hestia_ask_owner   ask you something, by voice and on your screens
    hestia_result      fetch what took long, or waited for you

Every answer carries a receipt (``H-7K2Q``). A change is never carried out on the word of an app: you hear what it wants, with the real names,
and say "approve request 3" to Hestia herself. An app can't say that, because it can't reach the abilities that decide about it.

## App

```python
class App
```

One connected app and what Hestia remembers of it while she runs.

## Waiting

```python
class Waiting
```

Something that waits for you, or that takes long.

## Service

```python
class Service
```

Everything behind the protocol.

### Service.__init__

```python
__init__(run: Optional[Callable[[str, dict], Optional[dict]]]=None, web: Optional[Callable[[str, str], list]]=None, route: Optional[Callable[[str], Optional[dict]]]=None, tell: Optional[Callable[[str], None]]=None, config: Optional[dict]=None, ways: Optional[Callable[[str], list]]=None) -> None
```

Say what it works with.

**Arguments**

- `run` (`Optional[Callable[[str, dict], Optional[dict]]]`): Carries out an ability: its intent and details -> the module's response. Optional.
- `web` (`Optional[Callable[[str, str], list]]`): Searches the web. Optional.
- `route` (`Optional[Callable[[str], Optional[dict]]]`): What a request means: ``intent``, ``entities``, ``source`` and perhaps ``read_as`` or ``clarify``. Optional.
- `tell` (`Optional[Callable[[str], None]]`): Says something to you, aloud and on your screens. Optional.
- `config` (`Optional[dict]`): The ``mcp_server`` section. Optional.
- `ways` (`Optional[Callable[[str], list]]`): Examples of an ability, each with ``utterance`` and ``entities``. Optional.

### Service.app

```python
app(name: str) -> App
```

An app by its name.

**Arguments**

- `name` (`str`): As it was connected.

**Returns**

- `App`: Its memory.

### Service.call

```python
call(app: App, tool: str, args: dict) -> dict
```

Use a tool.

**Arguments**

- `app` (`App`): Who asks.
- `tool` (`str`): Its name.
- `args` (`dict`): Its arguments.

**Returns**

- `dict`: ``text`` for the model, ``data`` for programs, and ``error`` when it didn't work.

### Service._no

```python
_no(why: str) -> dict
```

An answer that says what went wrong and what to do.

**Arguments**

- `why` (`str`): The reason.

**Returns**

- `dict`: The answer.

### Service.find

```python
find(app: App, args: dict) -> dict
```

Look for abilities.

**Arguments**

- `app` (`App`): Who asks.
- `args` (`dict`): ``about`` and ``most``.

**Returns**

- `dict`: The best ones that are open, and what would fit but is closed.

### Service._rank

```python
_rank(about: str) -> list[tuple[float, dict]]
```

All abilities, the best first (BM25 over names, examples and descriptions).

**Arguments**

- `about` (`str`): What is wanted.

**Returns**

- `list[tuple[float, dict]]`: Score and ability.

### Service._details

```python
_details(intent: str) -> list[str]
```

The details that an ability takes.

**Arguments**

- `intent` (`str`): The ability.

**Returns**

- `list[str]`: Their names. Only these are ever passed on, so that an app can't slip in a "confirmed".

### Service._build

```python
_build() -> list
```

Read every ability once.

**Returns**

- `list`: The ability, its words and their number.

### Service._means

```python
_means(request: str, ability: str) -> tuple[str, dict]
```

Which ability a request is for.

**Arguments**

- `request` (`str`): The request.
- `ability` (`str`): The one the app named, or "".

**Returns**

- `tuple[str, dict]`: The intent, "web" or "units", and what was understood.

**Raises**

- `ValueError`: When it isn't clear; the text names the likeliest.

### Service._raw

```python
_raw(app: App, request: str, ability: str, secret: bool, details: Optional[dict]=None) -> tuple[dict, str, str]
```

Carry out a request that only reads.

**Arguments**

- `app` (`App`): Who asks.
- `request` (`str`): The request, perhaps with tokens.
- `ability` (`str`): The ability, or "".
- `secret` (`bool`): Whether the request holds or depends on something sealed.
- `details` (`Optional[dict]`): Values that the app gives by name. Optional.

**Returns**

- `tuple[dict, str, str]`: The module's response, the ability and the right to it.

**Raises**

- `ValueError`: When it isn't possible.
- `PermissionError`: When it isn't allowed.

### Service._clean_details

```python
_clean_details(details: Any) -> dict
```

The details an app gave, as plain values.

**Arguments**

- `details` (`Any`): What it gave.

**Returns**

- `dict`: Name to text, number or yes/no.

**Raises**

- `ValueError`: For anything else.

### Service.do

```python
do(app: App, args: dict) -> dict
```

Use one ability.

**Arguments**

- `app` (`App`): Who asks.
- `args` (`dict`): ``request``, ``ability`` and ``details``.

**Returns**

- `dict`: The answer with its receipt, or a number to ask again with.

**Raises**

- `PermissionError`: For a sealed module.

### Service._do

```python
_do(app: App, request: str, ability: str, details: Any=None) -> dict
```

Use one ability, for as long as it takes.

**Arguments**

- `app` (`App`): Who asks.
- `request` (`str`): The request.
- `ability` (`str`): The ability, or "".
- `details` (`Any`): Values by name. Optional.

**Returns**

- `dict`: The answer.

**Raises**

- `PermissionError`: For a sealed module.

### Service._open_text

```python
_open_text(text: str, request: str) -> str
```

An open ability's answer without what it says about this computer or about you.

**Arguments**

- `text` (`str`): The answer.
- `request` (`str`): What was asked; the app's own words are no news to it.

**Returns**

- `str`: The answer.

### Service._open_values

```python
_open_values(v: Any, request: str) -> Any
```

An open ability's values without private texts in them.

**Arguments**

- `v` (`Any`): The values.
- `request` (`str`): What was asked.

**Returns**

- `Any`: The values.

### Service.script

```python
script(app: App, args: dict) -> dict
```

Carry out a script.

**Arguments**

- `app` (`App`): Who asks.
- `args` (`dict`): ``code``.

**Returns**

- `dict`: What it showed, with a receipt.

### Service._script

```python
_script(app: App, code: str) -> dict
```

Carry out a script, for as long as it takes.

**Arguments**

- `app` (`App`): Who asks.
- `code` (`str`): The script.

**Returns**

- `dict`: What it showed.

### Service.check

```python
check(app: App, args: dict) -> dict
```

Check a draft.

**Arguments**

- `app` (`App`): Who asks.
- `args` (`dict`): ``text``.

**Returns**

- `dict`: What is wrong, and what rests on nothing.

### Service._say

```python
_say(text: str) -> None
```

Tell you something.

**Arguments**

- `text` (`str`): The text.

### Service._tidy

```python
_tidy() -> None
```

End what waited too long, and forget old entries.

### Service._ask_change

```python
_ask_change(app: App, intent: str, real: str, entities: dict) -> dict
```

Put a change before you.

**Arguments**

- `app` (`App`): Who wants it.
- `intent` (`str`): The ability.
- `real` (`str`): The request with the real names.
- `entities` (`dict`): What the ability gets.

**Returns**

- `dict`: The number to ask again with.

**Raises**

- `ValueError`: When too much waits already.

### Service.ask_owner

```python
ask_owner(app: App, args: dict) -> dict
```

Ask you something.

**Arguments**

- `app` (`App`): Who asks.
- `args` (`dict`): ``question`` and ``options``.

**Returns**

- `dict`: The number to ask again with.

**Raises**

- `ValueError`: When there is no question, or it is too soon.

### Service.decide

```python
decide(number: int, yes: bool, answer: str='') -> str
```

Your answer to something that waits. Only Hestia's own ability for it calls this.

**Arguments**

- `number` (`int`): Its number.
- `yes` (`bool`): Whether you approve.
- `answer` (`str`): Your words, for a question. Defaults to ``''``.

**Returns**

- `str`: What happened.

**Raises**

- `ValueError`: When nothing with this number waits.

### Service.result

```python
result(app: App, args: dict) -> dict
```

Fetch what waited or took long.

**Arguments**

- `app` (`App`): Who asks.
- `args` (`dict`): ``id`` and ``wait`` in seconds.

**Returns**

- `dict`: The result, or that it isn't there yet.

**Raises**

- `ValueError`: For a number that isn't this app's.

### Service._patiently

```python
_patiently(app: App, what: str, job: Callable[[], dict]) -> dict
```

Do something, and give a number instead when it takes long.

**Arguments**

- `app` (`App`): Who asks.
- `what` (`str`): What it is.
- `job` (`Callable[[], dict]`): Does it.

**Returns**

- `dict`: The result or the number.

**Raises**

- `ValueError`: When too much of this app runs already.

### Service._receipt

```python
_receipt(app: App, text: str) -> str
```

Give an answer a mark.

**Arguments**

- `app` (`App`): Who gets it.
- `text` (`str`): The answer as the app sees it.

**Returns**

- `str`: Such as ``H-7K2Q``.

### Service._note

```python
_note(app: App, tool: str, args: dict, text: str) -> None
```

Write down what an app asked and what it got, on this computer.

**Arguments**

- `app` (`App`): Who.
- `tool` (`str`): Which tool.
- `args` (`dict`): Its arguments.
- `text` (`str`): What it got, word for word.

## given

```python
given(most: int=10) -> list[dict]
```

What apps asked and got lately.

**Arguments**

- `most` (`int`): How many. Defaults to ``10``.

**Returns**

- `list[dict]`: ``at``, ``app``, ``tool``, ``asked`` and ``got``, the newest first.

## _words

```python
_words(text: str) -> list[str]
```

The telling words of a text, in a common form.

**Arguments**

- `text` (`str`): The text.

**Returns**

- `list[str]`: The words.
