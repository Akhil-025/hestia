# modules/dionysus/play_skills.py

[Source](../../../../modules/dionysus/play_skills.py) · [Index](../../README.md)

Games to play with Hestia in the chat or by voice, and the small deciders: dice, coins, teams, Secret Santa. While a game is
open its short answers ("a", "7", "rock") belong to it; twenty minutes later, or after "stop the game", they no longer do.

## _on

```python
_on() -> bool
```

Whether a game is open.

**Returns**

- `bool`: True for twenty minutes after the last move.

## _mine

```python
_mine(m: dict) -> bool
```

Whether some words are a move of the open game.

**Arguments**

- `m` (`dict`): ``a`` holds them.

**Returns**

- `bool`: True if so.

## _score

```python
_score(won: bool) -> str
```

Keep the result of a finished game.

**Arguments**

- `won` (`bool`): Whether you won.

**Returns**

- `str`: How often you have won it so far.

## _gallows

```python
_gallows() -> str
```

The word so far.

**Returns**

- `str`: Letters, gaps and what is left.

## marks

```python
marks(guess: str, word: str) -> str
```

How a guess fits: a letter in the right place, somewhere else, or not at all.

**Arguments**

- `guess` (`str`): Five letters.
- `word` (`str`): The secret word.

**Returns**

- `str`: Five squares.

## winner

```python
winner(b: str) -> str
```

Who has three in a row.

**Arguments**

- `b` (`str`): Nine places: X, O or a space.

**Returns**

- `str`: ``X``, ``O``, ``-`` for a draw, or "".

## best

```python
best(b: str, me: str='O') -> tuple[int, int]
```

The best move, found by looking at every game that can follow.

**Arguments**

- `b` (`str`): The board, with ``me`` to move.
- `me` (`str`): Whose turn it is. Defaults to ``'O'``.

**Returns**

- `tuple[int, int]`: 1, 0 or -1 for a win, a draw or a loss, and the place.

## _board

```python
_board(b: str) -> str
```

The board with numbers in the free places.

**Arguments**

- `b` (`str`): Nine places.

**Returns**

- `str`: Three lines.

## _ask

```python
_ask() -> str
```

The next riddle, emoji film or question.

**Returns**

- `str`: The words.

## game_move

```python
game_move(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A move in the open game.

Say, for example: "give me a hint".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` is the move; or ``stop``, ``up`` (give up), ``hint``, ``show``.

**Returns**

- `tuple[str, dict]`: How it goes on.

**Raises**

- `ValueError`: When no game is open, or the move isn't possible.

## _kind

```python
_kind(words: str) -> str
```

The game some words name.

**Arguments**

- `words` (`str`): The words.

**Returns**

- `str`: Of ``_TITLES``, or "".

## play

```python
play(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Start a game in the chat.

Say, for example: "let's play hangman".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``g`` is the game, ``s`` the subject of a quiz.

**Returns**

- `tuple[str, dict]`: The first question, or what can be played.

## trivia

```python
trivia(words: str='', n: int=10) -> list[dict]
```

Quiz questions: from Open Trivia when it answers, else from the built-in ones.

**Arguments**

- `words` (`str`): The subject as you said it. Defaults to ``''``.
- `n` (`int`): How many. Defaults to ``10``.

**Returns**

- `list[dict]`: As ``bank.quiz``.

## game_scores

```python
game_scores(di: Any, text: str, m: dict) -> tuple[str, dict]
```

How often you have won which game.

Say, for example: "my game scores".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The list.

**Raises**

- `ValueError`: When nothing was played.

## roll

```python
roll(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Dice, a coin, cards, a number, or the magic ball; drawn with the computer's own randomness.

Say, for example: "roll 2d6+3".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` dice such as ``2d6+3``, ``c`` how many cards, ``lo`` and ``hi``.

**Returns**

- `tuple[str, dict]`: What came.

**Raises**

- `ValueError`: With impossible dice or cards.

## names

```python
names(words: str) -> list[str]
```

Names or things out of a list in a sentence.

**Arguments**

- `words` (`str`): Such as "Riya, Arjun and Dev".

**Returns**

- `list[str]`: Each once.

## choose

```python
choose(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Let chance choose.

Say, for example: "pick one: pizza, dosa or momos".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``l`` the things, ``w`` what for.

**Returns**

- `tuple[str, dict]`: One of them.

**Raises**

- `ValueError`: With fewer than two.

## teams

```python
teams(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Split people into teams by chance; a number after a name is how strong they are, and then the teams are balanced.

Say, for example: "split Riya, Arjun, Dev and Isha into 2 teams".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``l`` the people, ``n`` how many teams.

**Returns**

- `tuple[str, dict]`: The parts.

**Raises**

- `ValueError`: With too few people.

## santa

```python
santa(people: list[str], apart: list[tuple[str, str]], rnd: Optional[random.Random]=None) -> dict[str, str]
```

Who gives to whom: nobody to themselves, and not to those they are kept apart from.

**Arguments**

- `people` (`list[str]`): The names.
- `apart` (`list[tuple[str, str]]`): Pairs that don't draw each other.
- `rnd` (`Optional[random.Random]`): For repeatable tests. Optional.

**Returns**

- `dict[str, str]`: Giver -> receiver.

**Raises**

- `ValueError`: When it can't be done.

## secret_santa

```python
secret_santa(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Draw names for presents. Each result goes into a file of its own, and I don't show them.

Say, for example: "draw secret santa for Riya, Arjun and Dev".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``l`` the people, ``no`` pairs to keep apart ("Riya and Arjun"), ``b`` the budget.

**Returns**

- `tuple[str, dict]`: Where the files are; never who drew whom.

**Raises**

- `ValueError`: With fewer than three people.

## fresh

```python
fresh(kind: str, rows: Any) -> Any
```

Something that hasn't come yet; when all have, they begin again.

**Arguments**

- `kind` (`str`): The pile.
- `rows` (`Any`): All of it.

**Returns**

- `Any`: One.

## party_prompt

```python
party_prompt(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A question, a dare, a film to mime, a trick: something for the round, never the same twice until all have come.

Say, for example: "truth or dare".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` is which; ``s`` bollywood, hollywood or actions for charades.

**Returns**

- `tuple[str, dict]`: One.

## scavenger_hunt

```python
scavenger_hunt(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A list of things to find or to photograph, with points.

Say, for example: "make a scavenger hunt".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``n`` how many.

**Returns**

- `tuple[str, dict]`: The list.

## bucket_list

```python
bucket_list(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Things to do once in your life.

Say, for example: "add skydiving to my bucket list".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` to add, ``d`` done.

**Returns**

- `tuple[str, dict]`: Things to do once in your life.

**Raises**

- `ValueError`: When it isn't on the list.

## fun_diary

```python
fun_diary(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Keep good moments in a line, and look back at the year.

Say, for example: "my year in fun".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` the moment, ``y`` a year.

**Returns**

- `tuple[str, dict]`: The moments, or the year.

**Raises**

- `ValueError`: When there is nothing yet.
