# modules/mnemosyne/quiz_engine.py

[Source](../../../../modules/mnemosyne/quiz_engine.py) · [Index](../../README.md)

Quiz generation from ingested content, with score-history tracking and a
per-subject strength/weakness map.

Wiring
------
The user-facing side lives in ``modules/mnemosyne/extensions.py``: the
``start_quiz`` / ``answer_quiz`` / ``quiz_performance`` intents (registered
in ``modules/hecate/intent_registry.py``) drive this engine, and a quiz is a
multi-turn conversation built on the orchestrator's existing slot-fill
mechanism (each question asks for an ``answer`` slot). This module stays
free of any orchestrator knowledge — it is generation, storage, scoring and
the pure helpers for formatting a question and parsing a spoken answer.

Source content
----------------
`generate_quiz` takes source TEXT directly (a list of strings) rather
than reaching into Athena's document index itself — that keeps this
module decoupled from Athena's internals and testable without a real RAG
index. The intended caller (once wired) is Athena's search/query results
feeding this function's `source_texts` parameter, per's "pull
N facts, generate multiple-choice via Ollama" — "pull" is the caller's
job; "generate" is this module's.

## _LLM

```python
class _LLM(Protocol)
```

Interface for LLM objects.

### _LLM.generate

```python
generate(prompt: str, fmt: Optional[str]=None) -> str
```

Write an answer; describes what the quiz needs from a language model.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.
- `fmt` (`Optional[str]`): The form of the answer, such as ``json``. Optional.

## QuizEngine

```python
class QuizEngine
```

Quiz engine.

### QuizEngine.__init__

```python
__init__(llm: _LLM, db_path: str, rng: Optional[random.Random]=None, shuffle_choices: bool=True) -> None
```

Initialise the ``QuizEngine``.

**Arguments**

- `llm` (`_LLM`): Language-model client.
- `db_path` (`str`): Path of the SQLite database file.
- `rng` (`Optional[random.Random]`): Random number generator. Optional.
- `shuffle_choices` (`bool`): Whether to mix the possible answers. Defaults to ``True``.

### QuizEngine.generate_quiz

```python
generate_quiz(source_texts: list[str], subject: str, n: int=5) -> list[dict]
```

Generate up to *n* multiple-choice questions from *source_texts*
and persist them under *subject*. Returns the stored questions
(each with an "id"), fewer than *n* if the model produced fewer
well-formed ones or none at all on a parse/generation failure —
never raises.

**Arguments**

- `source_texts` (`list[str]`): The texts to ask about.
- `subject` (`str`): The subject.
- `n` (`int`): How many questions to make. Defaults to ``5``.

**Returns**

- `list[dict]`: The generated quiz.

### QuizEngine._shuffled

```python
_shuffled(q: dict) -> dict
```

Shuffle the choices and remap correct_index to follow the right answer.

**Arguments**

- `q` (`dict`): The search query.

**Returns**

- `dict`: A dictionary with ``question``, ``choices`` and ``correct_index``.

### QuizEngine._validate_question

```python
_validate_question(q: Any) -> Optional[dict]
```

Reject a malformed generated question rather than storing garbage.

**Arguments**

- `q` (`Any`): The search query.

**Returns**

- `Optional[dict]`: A dictionary with ``question``, ``choices`` and ``correct_index``. None
  when there is nothing to give.

### QuizEngine.grade_answer

```python
grade_answer(question_id: int, chosen_index: int) -> Optional[bool]
```

Record an attempt and return whether it was correct, or None if
*question_id* doesn't exist (never raises for a bad id — a
misheard/garbled question reference shouldn't crash the quiz flow).

**Arguments**

- `question_id` (`int`): Identifier of the question.
- `chosen_index` (`int`): The number of the chosen answer.

**Returns**

- `Optional[bool]`: True if that was done, otherwise False.

### QuizEngine.get_question

```python
get_question(question_id: int) -> Optional[dict]
```

Read one question.

**Arguments**

- `question_id` (`int`): Identifier of the question.

**Returns**

- `Optional[dict]`: One question.

### QuizEngine.get_subject_trend

```python
get_subject_trend(subject: str, window: int=5) -> Optional[dict]
```

Is the learner improving in *subject*? Compares accuracy over the
most recent *window* attempts with the *window* before them.
Returns None until there are at least ``2 * window`` attempts —
a trend from fewer is noise, the same reasoning as min_attempts in
get_weakest_subjects.

**Arguments**

- `subject` (`str`): Is the learner improving in *subject*?
- `window` (`int`): Compares accuracy over the most recent *window* attempts with the *window* before
  them. Defaults to ``5``.

**Returns**

- `Optional[dict]`: A dictionary with ``recent``, ``earlier`` and ``direction``. None if
  ``len(series) < 2 * window``.

### QuizEngine.get_strength_weakness_map

```python
get_strength_weakness_map() -> dict[str, dict]
```

{subject: {attempts, correct, accuracy}} for every attempted subject.

**Returns**

- `dict[str, dict]`: What was collected, with ``str`` keys.

### QuizEngine.get_weakest_subjects

```python
get_weakest_subjects(top_n: int=3, min_attempts: int=3) -> list[tuple[str, dict]]
```

The *top_n* lowest-accuracy subjects with at least *min_attempts*
attempts, worst first — a single quiz answer isn't a "weakness",
it's noise; this is a rate, not an incident.

**Arguments**

- `top_n` (`int`): How many to give. Defaults to ``3``.
- `min_attempts` (`int`): Minimum attempts. Defaults to ``3``.

**Returns**

- `list[tuple[str, dict]]`: The *top_n* lowest-accuracy subjects with at least
  *min_attempts* attempts, worst first — a single quiz answer isn't a "weakness", it's
  noise; this is a rate, not an incident.

### QuizEngine.get_performance_summary

```python
get_performance_summary() -> str
```

Prose summary — the shape a morning-brief-style digest or a spoken answer would use.

**Returns**

- `str`: Prose summary — the shape a morning-brief-style digest or a spoken answer would
  use.

## format_question

```python
format_question(question: dict, number: int, total: int) -> str
```

'Question 2 of 5: ... A) ... B) ... C) ... D) ...' — readable aloud and on screen.

**Arguments**

- `question` (`dict`): The user's question.
- `number` (`int`): The number of the question.
- `total` (`int`): How many questions there were.

**Returns**

- `str`: The formatted question.

## is_skip

```python
is_skip(text: str) -> bool
```

Return whether skip.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `bool`: True if skip, otherwise False.

## parse_choice

```python
parse_choice(text: str, choices: list[str]) -> Optional[int]
```

Map a spoken/typed reply to a choice index, or None if it can't be
decided. Understands letters ("B", "option b", "it's c"), STT
homophones ("bee"), ordinals ("the second one", "3"), and the choice
text itself (exact, contained, or a close fuzzy match). Ambiguity is
None — the caller re-asks rather than guessing, since a wrongly
graded answer would corrupt the strength/weakness map.

**Arguments**

- `text` (`str`): The text to work on.
- `choices` (`list[str]`): The possible answers.

**Returns**

- `Optional[int]`: The parsed choice.
