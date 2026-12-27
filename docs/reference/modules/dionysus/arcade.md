# modules/dionysus/arcade.py

[Source](../../../../modules/dionysus/arcade.py) · [Index](../../README.md)

The party room: guests join with their phones, the TV or a laptop shows the game, and this file keeps the rules. It knows
nothing about the web; ``core/party_web.py`` passes on who pressed what.

A room holds names and points and nothing else about anybody. It exists only while it is open, in memory. What a player may
see is decided here (``Game.view``), so that a secret word never reaches the wrong phone.

## clean

```python
clean(text: Any, most: int) -> str
```

Words from a guest, made harmless and short.

**Arguments**

- `text` (`Any`): What was typed.
- `most` (`int`): The most letters.

**Returns**

- `str`: One line without control characters.

## Game

```python
class Game
```

One game. Its phases follow each other when everybody has answered or the time is over.

### Game.__init__

```python
__init__(room: 'Room', options: dict) -> None
```

Prepare it.

**Arguments**

- `room` (`Room`): Where it is played.
- `options` (`dict`): What the host chose.

### Game.go

```python
go(phase: str, seconds: float=0) -> None
```

Enter a phase.

**Arguments**

- `phase` (`str`): Its name.
- `seconds` (`float`): How long; 0 for until the host goes on. Defaults to ``0``.

### Game.give

```python
give(pid: str, n: int) -> None
```

Give points.

**Arguments**

- `pid` (`str`): The player.
- `n` (`int`): How many.

### Game.here

```python
here() -> list[str]
```

Players who are in the room.

**Returns**

- `list[str]`: Their ids.

### Game.start

```python
start() -> None
```

Begin.

### Game.next

```python
next() -> None
```

The host goes on, or the time is over.

### Game.act

```python
act(pid: str, b: dict) -> None
```

A player pressed something.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): What.

### Game.host

```python
host(b: dict) -> None
```

The host pressed something besides "next".

**Arguments**

- `b` (`dict`): What.

### Game.view

```python
view(pid: str) -> dict
```

What somebody may see.

**Arguments**

- `pid` (`str`): The player; "" for the big screen.

**Returns**

- `dict`: The parts of the page.

### Game.left

```python
left(pid: str) -> None
```

A player went.

**Arguments**

- `pid` (`str`): The player.

## game

```python
game(cls: type[Game]) -> type[Game]
```

Register a game.

Say, for example: "let's play hangman".

**Arguments**

- `cls` (`type[Game]`): Its class.

**Returns**

- `type[Game]`: The same.

## Room

```python
class Room
```

A party that people join by phone.

### Room.__init__

```python
__init__(clock: Callable[[], float]=time.monotonic, rnd: Optional[random.Random]=None) -> None
```

Open a room.

**Arguments**

- `clock` (`Callable[[], float]`): Seconds; for tests. Defaults to ``time.monotonic``.
- `rnd` (`Optional[random.Random]`): For repeatable tests. Optional.

### Room.touch

```python
touch() -> None
```

Something changed.

### Room.over

```python
over() -> bool
```

Whether the room closed by itself.

**Returns**

- `bool`: True after ``HOURS``.

### Room.join

```python
join(code: str, name: str, where: str='') -> tuple[str, str]
```

Let somebody in.

**Arguments**

- `code` (`str`): What they typed.
- `name` (`str`): Their name.
- `where` (`str`): Their address, to slow down guessing. Defaults to ``''``.

**Returns**

- `tuple[str, str]`: Their id and their key.

**Raises**

- `PermissionError`: When the code is wrong, or too many wrong ones came.
- `ValueError`: When the room is full or locked, or the name is empty.

### Room.who

```python
who(key: str) -> str
```

The player with a key.

**Arguments**

- `key` (`str`): The name under which it is stored.

**Returns**

- `str`: Their id, or "".

### Room.leave

```python
leave(pid: str) -> None
```

Somebody goes, or is sent out.

**Arguments**

- `pid` (`str`): The player.

### Room.name

```python
name(pid: str) -> str
```

A player's name.

**Arguments**

- `pid` (`str`): The player.

**Returns**

- `str`: The name; "somebody" when they have gone.

### Room.play

```python
play(key: str, options: Optional[dict]=None) -> None
```

Start a game.

**Arguments**

- `key` (`str`): Of ``GAMES``.
- `options` (`Optional[dict]`): What the host chose. Optional.

**Raises**

- `ValueError`: When it doesn't exist or too few are there.

### Room.stop

```python
stop() -> None
```

End the game; the points stay.

### Room.tick

```python
tick() -> None
```

Let the time run out where it has.

### Room.act

```python
act(pid: str, b: dict) -> None
```

A player pressed something.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): What.

**Raises**

- `ValueError`: When it isn't possible now.

### Room._song

```python
_song(pid: str, b: dict) -> None
```

Wish for a song, or vote for one.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``title``, or ``vote`` with its number.

**Raises**

- `ValueError`: With too many wishes.

### Room.table

```python
table(points: Optional[Counter]=None) -> list[dict]
```

The points, best first.

**Arguments**

- `points` (`Optional[Counter]`): Of one game; the whole evening when omitted. Optional.

**Returns**

- `list[dict]`: ``id``, ``name`` and ``points``.

### Room.state

```python
state(pid: str='', host: bool=False) -> dict
```

What somebody may see now.

**Arguments**

- `pid` (`str`): The player; "" for the big screen. Defaults to ``''``.
- `host` (`bool`): Whether the host asks. Defaults to ``False``.

**Returns**

- `dict`: The page.

## Quiz

```python
class Quiz(Game)
```

Everybody answers on the phone; the faster, the more points.

### Quiz.start

```python
start() -> None
```

Take the questions and show the first.

### Quiz.rnd

```python
rnd() -> random.Random
```

The room's dice.

**Returns**

- `random.Random`: Them.

### Quiz.next

```python
next() -> None
```

From the question to the answer, and on to the next question.

### Quiz.act

```python
act(pid: str, b: dict) -> None
```

Take an answer; the first one counts.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``choice``.

### Quiz.view

```python
view(pid: str) -> dict
```

The question; the right answer only afterwards.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Tune

```python
class Tune(Quiz)
```

Thirty seconds of a song from Deezer; who sings it, or what is it called?

### Tune.start

```python
start() -> None
```

Begin with the songs that were looked up.

**Raises**

- `ValueError`: When there are none.

## Vote

```python
class Vote(Game)
```

Most likely to: everybody points at somebody.

### Vote.start

```python
start() -> None
```

Shuffle the sentences.

### Vote.next

```python
next() -> None
```

Vote, result, next.

### Vote.act

```python
act(pid: str, b: dict) -> None
```

Take a vote.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``player``.

### Vote.left

```python
left(pid: str) -> None
```

Forget the votes of and for somebody who went.

**Arguments**

- `pid` (`str`): The player.

### Vote.view

```python
view(pid: str) -> dict
```

The sentence, and the result without who voted for whom.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Rather

```python
class Rather(Game)
```

Would you rather; guess what most would say.

### Rather.start

```python
start() -> None
```

Shuffle the choices.

### Rather.next

```python
next() -> None
```

Choose, result, next.

### Rather.act

```python
act(pid: str, b: dict) -> None
```

Take a choice.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``choice``.

### Rather.view

```python
view(pid: str) -> dict
```

The two choices, and how the room is split.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Impostor

```python
class Impostor(Game)
```

Everybody has the word but one.

### Impostor.start

```python
start() -> None
```

Shuffle the words.

### Impostor.next

```python
next() -> None
```

Secret, talk, vote, result, next.

### Impostor.act

```python
act(pid: str, b: dict) -> None
```

Take a vote; nobody votes for themselves.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``player``.

### Impostor.left

```python
left(pid: str) -> None
```

Without the impostor the round ends.

**Arguments**

- `pid` (`str`): The player.

### Impostor.view

```python
view(pid: str) -> dict
```

The word for those who may know it.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Bluff

```python
class Bluff(Game)
```

A rare word: invent a meaning that others believe.

### Bluff.start

```python
start() -> None
```

Shuffle the words.

### Bluff.next

```python
next() -> None
```

Write, choose, result, next.

### Bluff.act

```python
act(pid: str, b: dict) -> None
```

Take a meaning or a choice.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``text`` or ``choice``.

**Raises**

- `ValueError`: When it is the truth, taken, or your own.

### Bluff.view

```python
view(pid: str) -> dict
```

The word, the meanings without their authors, then who wrote what.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Draw

```python
class Draw(Game)
```

One draws on the phone, the others guess.

### Draw.start

```python
start() -> None
```

Everybody draws in turn.

### Draw.next

```python
next() -> None
```

Draw, result, next painter.

### Draw.act

```python
act(pid: str, b: dict) -> None
```

A line of the painter, or a guess.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``line`` (colour, width and points from 0 to 1000), ``wipe``, or ``text``.

### Draw.left

```python
left(pid: str) -> None
```

Without the painter the round ends.

**Arguments**

- `pid` (`str`): The player.

### Draw.view

```python
view(pid: str) -> dict
```

The picture for all, the word for the painter.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Buzzer

```python
class Buzzer(Game)
```

Who is first? For questions you ask yourself.

### Buzzer.start

```python
start() -> None
```

Open the buzzers.

### Buzzer.next

```python
next() -> None
```

The next question.

### Buzzer.act

```python
act(pid: str, b: dict) -> None
```

Buzz.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``buzz``.

### Buzzer.host

```python
host(b: dict) -> None
```

Right gives a point; wrong lets the next one answer.

**Arguments**

- `b` (`dict`): ``right``.

### Buzzer.view

```python
view(pid: str) -> dict
```

Who buzzed.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## ticket

```python
ticket(rnd: random.Random) -> list[list[int]]
```

A ticket for tambola: three rows of nine, five numbers each, every column in its ten.

**Arguments**

- `rnd` (`random.Random`): The dice.

**Returns**

- `list[list[int]]`: Rows with 0 for an empty place.

## Tambola

```python
class Tambola(Game)
```

Housie: tickets on the phones, the big screen calls the numbers, and claims are checked by the machine.

### Tambola.start

```python
start() -> None
```

Hand out the tickets.

### Tambola.next

```python
next() -> None
```

Call a number.

### Tambola.host

```python
host(b: dict) -> None
```

Pause and go on.

**Arguments**

- `b` (`dict`): ``pause``.

### Tambola._has

```python
_has(pid: str, what: str) -> bool
```

Whether a claim is true.

**Arguments**

- `pid` (`str`): The player.
- `what` (`str`): Of ``PRIZES``.

**Returns**

- `bool`: True when all its numbers were called.

### Tambola.act

```python
act(pid: str, b: dict) -> None
```

Take a claim.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``claim``.

**Raises**

- `ValueError`: When it isn't true or is gone.

### Tambola.view

```python
view(pid: str) -> dict
```

The numbers for all, the ticket for its owner.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

### Tambola.left

```python
left(pid: str) -> None
```

Take the ticket back.

**Arguments**

- `pid` (`str`): The player.

## Mafia

```python
class Mafia(Game)
```

The village sleeps, the mafia chooses, the village votes.

### Mafia.start

```python
start() -> None
```

Deal the roles.

### Mafia._night

```python
_night() -> None
```

Everybody closes their eyes.

### Mafia._finished

```python
_finished() -> bool
```

End the game when one side has won.

**Returns**

- `bool`: True if so.

### Mafia.next

```python
next() -> None
```

Roles, night, day, vote, and again.

### Mafia.act

```python
act(pid: str, b: dict) -> None
```

A secret choice at night, or a vote.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``player``.

**Raises**

- `ValueError`: When the mafia points at itself.

### Mafia.left

```python
left(pid: str) -> None
```

Somebody goes home.

**Arguments**

- `pid` (`str`): The player.

### Mafia.view

```python
view(pid: str) -> dict
```

The news for all, your role for you, all roles at the end.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Charades

```python
class Charades(Game)
```

Two teams, a clock, and a title only the actor sees.

### Charades.start

```python
start() -> None
```

Make the teams.

### Charades.next

```python
next() -> None
```

Get ready, act, next actor.

### Charades.act

```python
act(pid: str, b: dict) -> None
```

The actor says guessed or skip.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``got`` or ``skip``.

### Charades.left

```python
left(pid: str) -> None
```

Without the actor the turn ends.

**Arguments**

- `pid` (`str`): The player.

### Charades.view

```python
view(pid: str) -> dict
```

The teams for all, the title for the actor.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.

## Match

```python
class Match(Game)
```

What do we watch? Everybody swipes until one film has all hearts.

### Match.start

```python
start() -> None
```

Shuffle the films.

### Match._best

```python
_best() -> list[tuple[int, int]]
```

Films by the number of yes.

**Returns**

- `list[tuple[int, int]]`: Yes and place, best first.

### Match.next

```python
next() -> None
```

The host ends the search.

### Match.act

```python
act(pid: str, b: dict) -> None
```

Yes or no to a film.

**Arguments**

- `pid` (`str`): The player.
- `b` (`dict`): ``film`` and ``yes``.

### Match.view

```python
view(pid: str) -> dict
```

Your next film; the best at the end.

**Arguments**

- `pid` (`str`): The player, or "".

**Returns**

- `dict`: The parts.
