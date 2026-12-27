# modules/dionysus/api_skills.py

[Source](../../../../modules/dionysus/api_skills.py) · [Index](../../README.md)

Leisure, from free public services: where a film can be streamed, the next episode, books, podcasts, radio, games, anime, similar
artists, sport, and a joke or a fact in between.

## _plain

```python
_plain(t: Any, sentences: int=2) -> str
```

The first sentences of a text, without tags.

**Arguments**

- `t` (`Any`): Perhaps HTML.
- `sentences` (`int`): How many. Defaults to ``2``.

**Returns**

- `str`: Plain text.

## _one

```python
_one(m: dict, *names: str) -> str
```

The first named part that is filled.

**Arguments**

- `m` (`dict`): The parts of the request.
- `*names` (`str`): Their names.

**Returns**

- `str`: The value, or "".

## _near

```python
_near(ch: Any) -> str
```

The country whose streaming services count.

**Arguments**

- `ch` (`Any`): Dionysus.

**Returns**

- `str`: Two letters.

## where_to_watch

```python
where_to_watch(di: Any, text: str, m: dict) -> tuple[str, dict]
```

The streaming services that have a film or series in your country.

Say, for example: "where can I watch Interstellar".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` is the title, ``s`` a service.

**Returns**

- `tuple[str, dict]`: Where it is.

**Raises**

- `ValueError`: When the title isn't known.

## trending

```python
trending(di: Any, text: str, m: dict) -> tuple[str, dict]
```

The films and series most people look at this week.

Say, for example: "what's trending this week".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` is films or series.

**Returns**

- `tuple[str, dict]`: The list.

## next_episode

```python
next_episode(di: Any, text: str, m: dict) -> tuple[str, dict]
```

When a series goes on.

Say, for example: "when is the next episode of Severance".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` is the series.

**Returns**

- `tuple[str, dict]`: The next and the last episode.

**Raises**

- `ValueError`: When the series isn't known.

## podcast

```python
podcast(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Podcasts about a subject.

Say, for example: "find a podcast about engineering".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is the subject.

**Returns**

- `tuple[str, dict]`: Podcasts about a subject.

**Raises**

- `ValueError`: When there is none.

## radio

```python
radio(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Radio stations you can listen to in the browser.

Say, for example: "find the radio station mirchi".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` is a name, language or style.

**Returns**

- `tuple[str, dict]`: The stations.

**Raises**

- `ValueError`: When there is none.

## book_facts

```python
book_facts(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Author, year, length, rating and subject of a book.

Say, for example: "look up the book Project Hail Mary".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` is the title.

**Returns**

- `tuple[str, dict]`: The text to say, and the data behind it.

**Raises**

- `ValueError`: When the book isn't known.

## anime

```python
anime(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Score, length and story of an anime.

Say, for example: "look up the anime Frieren".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` is the title.

**Returns**

- `tuple[str, dict]`: The facts.

**Raises**

- `ValueError`: When it isn't known.

## game

```python
game(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Facts about a game and where it is cheapest.

Say, for example: "tell me about the game Hades" or "let's play hangman".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` or ``c`` is the title.

**Returns**

- `tuple[str, dict]`: Facts and prices.

**Raises**

- `ValueError`: When it isn't known.

## free_games

```python
free_games(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Games you can keep for nothing if you take them now.

Say, for example: "free games this week".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: Games you can keep for nothing if you take them now.

**Raises**

- `ValueError`: When there is none.

## _same

```python
_same(a: str, b: str) -> bool
```

Whether two names are meant to be the same.

**Arguments**

- `a` (`str`): One name.
- `b` (`str`): The other.

**Returns**

- `bool`: True when one holds the other, without punctuation.

## find_song

```python
find_song(artist: str, track: str) -> Optional[dict]
```

A song at Deezer.

**Arguments**

- `artist` (`str`): The artist's name.
- `track` (`str`): The song.

**Returns**

- `Optional[dict]`: ``title``, ``artist``, ``album``, ``link``, ``preview`` and ``popularity``; None when Deezer has another song only.

## _song

```python
_song(r: dict) -> dict
```

A record of Deezer in our own form.

**Arguments**

- `r` (`dict`): The record.

**Returns**

- `dict`: As ``find_song``.

## _artist

```python
_artist(name: str) -> dict
```

An artist at Deezer.

**Arguments**

- `name` (`str`): The name.

**Returns**

- `dict`: The record.

**Raises**

- `ValueError`: When there is none.

## songs

```python
songs(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Songs of an artist, who sings one, the charts, and whole tracks that are free to hear.

Say, for example: "top songs of Arijit Singh".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` is an artist, ``s`` a song, ``c`` the charts, ``f`` a kind of free music.

**Returns**

- `tuple[str, dict]`: Songs of an artist, who sings one, the charts, and whole tracks that are
  free to hear.

**Raises**

- `ValueError`: When there is none.

## similar_artists

```python
similar_artists(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Artists that the same people listen to.

Say, for example: "artists like Prateek Kuhad".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``a`` is the artist.

**Returns**

- `tuple[str, dict]`: Artists that the same people listen to.

**Raises**

- `ValueError`: When the artist isn't known.

## _cricket

```python
_cricket() -> tuple[str, dict]
```

Matches of today, those that are on first.

**Returns**

- `tuple[str, dict]`: The scores.

**Raises**

- `ValueError`: When there is none.

## _f1

```python
_f1(text: str) -> tuple[str, dict]
```

Formula 1: the points, the last result or the next race.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `tuple[str, dict]`: The answer.

## sport

```python
sport(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Cricket, football and Formula 1.

Say, for example: "live cricket score".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): Which sport.

**Returns**

- `tuple[str, dict]`: Scores or a table.

**Raises**

- `ValueError`: When the sport isn't one of these.

## fun

```python
fun(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A joke, a fact, a piece of advice or a quote.

Say, for example: "tell me a fun fact".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` is which.

**Returns**

- `tuple[str, dict]`: One of them.
