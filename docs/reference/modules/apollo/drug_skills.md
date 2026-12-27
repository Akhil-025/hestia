# modules/apollo/drug_skills.py

[Source](../../../../modules/apollo/drug_skills.py) · [Index](../../README.md)

Whether medicines go together and with you, which vaccinations and check-ups are due, and what a health subject means.

## _known

```python
_known(name: str) -> bool
```

Whether some words name a medicine.

**Arguments**

- `name` (`str`): The words.

**Returns**

- `bool`: True if so.

## _pair

```python
_pair(a: str, b: str) -> bool
```

Whether a question about two things is one about medicines although one name is new to me.

**Arguments**

- `a` (`str`): The first.
- `b` (`str`): The second.

**Returns**

- `bool`: True when one is a real medicine and the other could be one.

## _names

```python
_names(text: str) -> list[str]
```

Medicines in a phrase.

**Arguments**

- `text` (`str`): Such as "ibuprofen, dolo and warfarin".

**Returns**

- `list[str]`: One each.

## label_says

```python
label_says(a: str, b: str) -> Optional[str]
```

What the American label of one medicine says about another.

**Arguments**

- `a` (`str`): A substance.
- `b` (`str`): The other.

**Returns**

- `Optional[str]`: The sentence, "" when the label doesn't name it, None when the label can't be read.

## medicine_mix

```python
medicine_mix(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Check medicines against each other, against yours, your illnesses and your allergies; Indian brand names count.

Say, for example: "can I take ibuprofen with warfarin".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): The medicines, or ``all`` for those in your file.

**Returns**

- `tuple[str, dict]`: What is known, the worst first, and what isn't.

**Raises**

- `ValueError`: When there is nothing to check.

## due

```python
due(today: Optional[date]=None, who: str=body.ME) -> tuple[list[dict], list[dict]]
```

Check-ups and vaccinations that fit age and sex and weren't noted in time.

**Arguments**

- `today` (`Optional[date]`): The day it is. Optional.
- `who` (`str`): Whose. Defaults to yours.

**Returns**

- `tuple[list[dict], list[dict]]`: Check-ups and vaccinations, each with ``id``, ``title``, ``why`` and ``last``.

**Raises**

- `ValueError`: Without an age.

## _which

```python
_which(words: str) -> Optional[tuple]
```

The check-up or vaccination some words name.

**Arguments**

- `words` (`str`): Such as "dental checkup".

**Returns**

- `Optional[tuple]`: Its row.

## checkups

```python
checkups(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What is due by age and sex, and a note when you had it.

Say, for example: "which checkups are due".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` what you had, ``d`` when.

**Returns**

- `tuple[str, dict]`: The list, or a confirmation.

**Raises**

- `ValueError`: When the check-up isn't one of the list.

## _plain

```python
_plain(x: str) -> str
```

Text without markup.

**Arguments**

- `x` (`str`): Markup.

**Returns**

- `str`: Paragraphs, list items with a dash.

## health_topic

```python
health_topic(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

What an illness is, its signs and treatment, from MedlinePlus of the American National Library of Medicine.

Say, for example: "what are the symptoms of dengue".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the subject.

**Returns**

- `tuple[str, dict]`: The text, shortened, with its address.

**Raises**

- `ValueError`: When there is no page.

## evidence

```python
evidence(ap: Any, text: str, m: dict) -> tuple[str, dict]
```

Summaries of many studies (systematic reviews, meta-analyses) on a health question, newest and most cited, from Europe PMC.

Say, for example: "what does research say about creatine".

**Arguments**

- `ap` (`Any`): Apollo.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the question.

**Returns**

- `tuple[str, dict]`: The conclusions with links.

**Raises**

- `ValueError`: When none is found.
