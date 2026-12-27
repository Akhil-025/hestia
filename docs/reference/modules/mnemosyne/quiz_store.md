# modules/mnemosyne/quiz_store.py

[Source](../../../../modules/mnemosyne/quiz_store.py) · [Index](../../README.md)

SQLite storage for quiz questions and attempt history.

Kept separate from Mnemosyne's main database deliberately: quiz questions and
attempts are a genuinely different data shape (multiple-choice options,
correct-index, per-subject scoring) from Mnemosyne's key/value facts, and
Mnemosyne's schema.py and db.py are already large. A separate, small,
single-purpose store — mirroring MnemosyneDB's own conventions (stdlib
sqlite3, SafeConnection, row_factory=Row) so it reads as consistent with
the rest of the codebase rather than inventing a new pattern.

## QuizStore

```python
class QuizStore
```

Quiz store.

### QuizStore.__init__

```python
__init__(db_path: str) -> None
```

Initialise the ``QuizStore``.

**Arguments**

- `db_path` (`str`): Path of the SQLite database file.

### QuizStore.add_question

```python
add_question(subject: str, question: str, choices: list[str], correct_index: int, source_snippet: str='') -> int
```

Save a question.

**Arguments**

- `subject` (`str`): Subject line.
- `question` (`str`): The user's question.
- `choices` (`list[str]`): The possible answers.
- `correct_index` (`int`): The number of the right answer.
- `source_snippet` (`str`): The words it is based on. Defaults to ``''``.

**Returns**

- `int`: The number of the new entry.

### QuizStore.get_question

```python
get_question(question_id: int) -> Optional[dict]
```

Read one question.

**Arguments**

- `question_id` (`int`): Identifier of the question.

**Returns**

- `Optional[dict]`: One question. None if ``row is None``.

### QuizStore.get_questions_by_subject

```python
get_questions_by_subject(subject: str, limit: int=20) -> list[dict]
```

The questions on a subject.

**Arguments**

- `subject` (`str`): Subject line.
- `limit` (`int`): Maximum number of items to return. Defaults to ``20``.

**Returns**

- `list[dict]`: The questions on a subject.

### QuizStore.record_attempt

```python
record_attempt(question_id: int, subject: str, correct: bool, chosen_index: int) -> int
```

Save how a question was answered.

**Arguments**

- `question_id` (`int`): Identifier of the question.
- `subject` (`str`): Subject line.
- `correct` (`bool`): Whether the answer was right.
- `chosen_index` (`int`): The number of the chosen answer.

**Returns**

- `int`: The number of the new entry.

### QuizStore.get_subject_stats

```python
get_subject_stats() -> list[dict]
```

Per-subject attempt counts and accuracy, every subject ever attempted.

**Returns**

- `list[dict]`: The entries, each a ``dict``.

### QuizStore.get_subject_stats_over_time

```python
get_subject_stats_over_time(subject: str) -> list[dict]
```

Attempts for one subject in chronological order — the raw series
a "how am I trending" view or a future chart would consume.

**Arguments**

- `subject` (`str`): Subject line.

**Returns**

- `list[dict]`: Attempts for one subject in chronological order — the raw series a "how am I
  trending" view or a future chart would consume.
