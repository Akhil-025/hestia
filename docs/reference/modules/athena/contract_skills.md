# modules/athena/contract_skills.py

[Source](../../../../modules/athena/contract_skills.py) · [Index](../../README.md)

A contract read from your side: what you give and get, the clauses that carry the most risk with their exact words, what a normal
contract would have and this one hasn't, and what to ask a lawyer. The file stays on this computer, and it is no legal advice.

## _plain

```python
_plain(t: str) -> str
```

The same text, letter for letter as long, with full stops only where a sentence ends: not in "Rs. 25,000", "24.5" or "Pvt. Ltd.".

**Arguments**

- `t` (`str`): A clause.

**Returns**

- `str`: It, with a middle dot in those places.

## clauses

```python
clauses(text: str) -> list[tuple[str, str]]
```

A contract in its clauses.

**Arguments**

- `text` (`str`): The whole text.

**Returns**

- `list[tuple[str, str]]`: The number or heading, and the words of each.

## _sentence

```python
_sentence(t: str, at: int, end: int) -> str
```

The sentence around a place, in its exact words.

**Arguments**

- `t` (`str`): The clause.
- `at` (`int`): Where the passage begins.
- `end` (`int`): Where it ends.

**Returns**

- `str`: The sentence, shortened with "..." when very long.

## risks

```python
risks(text: str, role: str='') -> list[dict]
```

The risky clauses, the heaviest first.

**Arguments**

- `text` (`str`): The contract.
- `role` (`str`): What you are, such as ``tenant``; clauses that bind you by name weigh more. Optional.

**Returns**

- `list[dict]`: ``name``, ``clause``, ``words``, ``why``, ``ask`` and ``weight``.

## one_sided

```python
one_sided(parts: list[tuple[str, str]], role: str) -> list[dict]
```

Whether only the other side may end it.

**Arguments**

- `parts` (`list[tuple[str, str]]`): The clauses.
- `role` (`str`): What you are.

**Returns**

- `list[dict]`: One entry, or none.

## missing

```python
missing(text: str, work: bool) -> list[tuple[str, str]]
```

What a normal contract has and this one hasn't.

**Arguments**

- `text` (`str`): The contract.
- `work` (`bool`): Whether something is made under it, so that ownership matters.

**Returns**

- `list[tuple[str, str]]`: What, and why it matters.

## contract_review

```python
contract_review(at: Any, text: str, m: dict) -> tuple[str, dict]
```

Read a contract from your side: a plain summary, the riskiest clauses in their exact words with the change to ask for, what is missing, and questions for a lawyer.

Say, for example: "review the contract lease.pdf, I am the tenant" or "read my contract offer.docx as the contractor in Maharashtra".

**Arguments**

- `at` (`Any`): Athena.
- `text` (`str`): The request with the file's name.
- `m` (`dict`): ``rest`` of it.

**Returns**

- `tuple[str, dict]`: The review.

**Raises**

- `ValueError`: When the file holds too little text.
