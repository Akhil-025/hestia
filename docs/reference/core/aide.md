# core/aide.py

[Source](../../../core/aide.py) · [Index](../README.md)

Hestia's part when a language model on the internet answers. Alone, such a model knows nothing of today, guesses numbers and can't look
anything up. So she works before, during and after it:

    before    says what day it is, how this kind of question is best answered, and looks up what is newer than the model
    during    lets the model ask for her own abilities: sums, steam tables, fatigue life, unit checks, prices, papers, web search
    after     works out every sum in the answer again, has mistakes corrected, and makes it fit to be read aloud

Nothing about you takes part. Only the abilities in ``TOOLS`` can be asked for; they calculate or look up public facts and change
nothing. Each of their results is checked by ``core/cloud_gate.py`` line by line, and the whole text once more before it leaves.

## Aided

```python
class Aided
```

An answer and what Hestia did for it.

## NoAnswer

```python
class NoAnswer(ValueError)
```

No model on the internet answered. ``facts`` holds what Hestia had found, for the model on this computer.

### NoAnswer.__init__

```python
__init__(why: str, facts: str='') -> None
```

Keep both.

**Arguments**

- `why` (`str`): The reason.
- `facts` (`str`): What was found. Defaults to ``''``.

## kind

```python
kind(question: str) -> str
```

How this kind of question is best answered.

**Arguments**

- `question` (`str`): The question.

**Returns**

- `str`: One or two sentences, or "".

## harmless

```python
harmless(text: str) -> str
```

The sentences of a result that may leave this computer.

**Arguments**

- `text` (`str`): What an ability answered.

**Returns**

- `str`: Without anything that is yours or speaks to you, such as "You have version 2 here".

## _search

```python
_search(question: str, since: str='') -> str
```

What the web says now.

**Arguments**

- `question` (`str`): What to look for.
- `since` (`str`): ``d``, ``w``, ``m``, ``y`` or "". Defaults to ``''``.

**Returns**

- `str`: Up to five results with their sites, or "".

## _one

```python
_one(request: str) -> tuple[str, str]
```

Carry out one request of the model, when it is for something in ``TOOLS``.

**Arguments**

- `request` (`str`): Such as "enthalpy of steam at 200 C and 10 bar".

**Returns**

- `tuple[str, str]`: What helped, and the result; the result is "" when there is none.

## fetch

```python
fetch(requests: list[str]) -> list[tuple[str, str, str]]
```

Carry out several requests side by side, and go on without those that take too long.

**Arguments**

- `requests` (`list[str]`): What the model asked for.

**Returns**

- `list[tuple[str, str, str]]`: The request, what helped, and the result.

## _menu

```python
_menu(question: str) -> str
```

What the model can ask for, as part of its task: the abilities that suit the question, because every word counts against the free limit.

**Arguments**

- `question` (`str`): The question.

**Returns**

- `str`: The rules and one example for each ability; "" when there is nothing to offer.

## _value

```python
_value(node: ast.AST) -> float
```

Work out a sum of plain numbers.

**Arguments**

- `node` (`ast.AST`): The sum.

**Returns**

- `float`: Its value.

**Raises**

- `ValueError`: When it holds something else.

## _plain_number

```python
_plain_number(text: str) -> str
```

A number as Python reads it.

**Arguments**

- `text` (`str`): Such as "2,400" or "2 × 10^5".

**Returns**

- `str`: Such as "2400" or "2e5".

## wrong_sums

```python
wrong_sums(text: str) -> list[tuple[str, str]]
```

The sums in a text that don't come out.

**Arguments**

- `text` (`str`): The answer of a model.

**Returns**

- `list[tuple[str, str]]`: The sum as it stands, and the right result. Sums with units between the numbers aren't judged, because there
  a factor may be hidden in the units.

## plain

```python
plain(text: str) -> str
```

An answer without formula marks and headings, so that it can be read and spoken.

**Arguments**

- `text` (`str`): As the model wrote it.

**Returns**

- `str`: The same words.

## _whole

```python
_whole(text: str) -> str
```

An answer without a last sentence that was cut off.

**Arguments**

- `text` (`str`): The answer.

**Returns**

- `str`: Up to the last finished sentence; unchanged when it ends well or is short.

## follows

```python
follows(question: str, turn: int, asker: str='') -> bool
```

Whether a question leans on the answer that a model on the internet gave just before, and on nothing else.

**Arguments**

- `question` (`str`): Such as "and for aluminium?".
- `turn` (`int`): The number of this request.
- `asker` (`str`): Who asks. Defaults to ``''``.

**Returns**

- `bool`: True only directly after that answer, within ten minutes, for a short question that says nothing about you.

## forget

```python
forget() -> None
```

Drop the last exchange.

## answer

```python
answer(question: str, *, only: str='', agreed: bool=False, style: str='', rules: str='', most: int=900, timeout: float=20.0, follow: bool=False, turn: int=0, asker: str='') -> Aided
```

Have a model on the internet answer, with everything Hestia can add.

**Arguments**

- `question` (`str`): Your question.
- `only` (`str`): One service, when you named it. Defaults to ``''``.
- `agreed` (`bool`): You saw the question and said yes although it holds something of yours. Then nothing is looked up, because you agreed
  to one receiver only. Defaults to ``False``.
- `style` (`str`): How long and in what form. Defaults to ``''``.
- `rules` (`str`): What you taught Hestia about good answers, one rule a line; rules that tell something about you stay out. Defaults to ``''``.
- `most` (`int`): Tokens of the answer. Defaults to ``900``.
- `timeout` (`float`): Seconds for each service. Defaults to ``20.0``.
- `follow` (`bool`): Whether it leans on the last answer, which is then sent again. Defaults to ``False``.
- `turn` (`int`): The number of this request. Defaults to ``0``.
- `asker` (`str`): Who asks. Defaults to ``''``.

**Returns**

- `Aided`: The answer, who gave it, and what Hestia did.

**Raises**

- `free_models.Private`: When it holds something of yours and you didn't agree.
- `NoAnswer`: When none answers.
