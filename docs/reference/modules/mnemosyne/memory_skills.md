# modules/mnemosyne/memory_skills.py

[Source](../../../../modules/mnemosyne/memory_skills.py) · [Index](../../README.md)

A better memory: what was true at a given time, tidying up doubles, which facts stay private, one search over everything
remembered, wishes you keep repeating, and what you have mastered of a syllabus.

## words

```python
words(key: str) -> str
```

A fact's name in words.

**Arguments**

- `key` (`str`): The name under which it is stored.

**Returns**

- `str`: A fact's name in words.

## classed

```python
classed(key: str, value: str='') -> str
```

How private a fact is.

**Arguments**

- `key` (`str`): Its key.
- `value` (`str`): Its value. Defaults to ``''``.

**Returns**

- `str`: ``secret`` (never in a prompt or on another person's screen), ``health``, ``money``, ``private`` or ``normal``.

## may_use

```python
may_use(key: str, value: str, query: str='') -> bool
```

Whether a fact may go into the prompt for this request.

**Arguments**

- `key` (`str`): Its key.
- `value` (`str`): Its value.
- `query` (`str`): What was asked. Defaults to ``''``.

**Returns**

- `bool`: False for secrets, for anything private when a guest asks, and for private facts the question isn't about.

## _find

```python
_find(mn: Any, name: str) -> Optional[dict]
```

The fact whose name fits best.

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `name` (`str`): What you called it.

**Returns**

- `Optional[dict]`: The fact.

## fact_then

```python
fact_then(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

What was true at an earlier time.

Say, for example: "what was my address in march 2026".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` the fact and ``w`` the time, or ``since``.

**Returns**

- `tuple[str, dict]`: The value then and since when.

**Raises**

- `ValueError`: When it isn't known.

## doubles

```python
doubles(facts: list[dict]) -> list[tuple[dict, dict]]
```

Facts that say the same.

**Arguments**

- `facts` (`list[dict]`): ``key`` and ``value``.

**Returns**

- `list[tuple[dict, dict]]`: Which to keep and which to drop.

## tidy

```python
tidy(mn: Any, text: str, m: dict) -> Any
```

Merge facts that say the same, after a yes. What is dropped stays in the history.

Say, for example: "tidy up my memory".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `Any`: A question, or what was merged.

## privacy

```python
privacy(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

How private a fact is, and which ones are.

Say, for example: "mark my address as private".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` and ``l``.

**Returns**

- `tuple[str, dict]`: A confirmation or the list, without secret values.

**Raises**

- `ValueError`: When there is no such fact.

## fuse

```python
fuse(lists: list[list[str]], k: int=60) -> list[str]
```

Join ranked lists (reciprocal rank fusion).

**Arguments**

- `lists` (`list[list[str]]`): Names, best first.
- `k` (`int`): Smoothing. Defaults to ``60``.

**Returns**

- `list[str]`: Names, best first.

## search_all

```python
search_all(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Search facts, notes, summaries, people and past conversations at once, by words, by meaning and by age.

Say, for example: "search everything you know for the pump".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``q``.

**Returns**

- `tuple[str, dict]`: The best matches with what they are and when.

**Raises**

- `ValueError`: Without anything to look for.

## wishes

```python
wishes(mn: Any, text: str, m: dict) -> Any
```

Wishes about answers that you repeated, offered as a lasting preference.

Say, for example: "what do i keep asking for".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `Any`: A question, or a confirmation.

## syllabus

```python
syllabus(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep the topics of a subject, in the order they build on each other.

Say, for example: "syllabus for thermodynamics: first law; second law; entropy".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` and ``t``; "(needs X)" after a topic names what comes first.

**Returns**

- `tuple[str, dict]`: What was kept.

## mastery

```python
mastery(marks: list[dict], today: date) -> float
```

How well a topic is known: recent results count more, and it fades without practice.

**Arguments**

- `marks` (`list[dict]`): ``day`` and ``share`` (0 to 1).
- `today` (`date`): The day that counts as today.

**Returns**

- `float`: 0 to 1.

## topic_result

```python
topic_result(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Note how you did in a topic.

Say, for example: "i got 7 out of 10 in entropy".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` out of ``b`` in ``t``; or ``k``.

**Returns**

- `tuple[str, dict]`: How well you know it now.

**Raises**

- `ValueError`: When no syllabus has the topic.

## study_next

```python
study_next(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Which topic to study next, and why.

Say, for example: "what should i study next".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``s``, the subject.

**Returns**

- `tuple[str, dict]`: The topics with how well you know them.

**Raises**

- `ValueError`: Without a syllabus.

## exam_questions

```python
exam_questions(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

Exam questions with model answers and marks, from your own notes where there are any.

Say, for example: "give me 5 exam questions on heat transfer".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` and ``t``.

**Returns**

- `tuple[str, dict]`: The questions; ask for the answers afterwards.

**Raises**

- `ValueError`: When there is neither material nor a language model.

## exam_answers

```python
exam_answers(mn: Any, text: str, m: dict) -> tuple[str, dict]
```

The model answers to the last questions.

Say, for example: "show the model answers".

**Arguments**

- `mn` (`Any`): Mnemosyne.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The model answers to the last questions.
