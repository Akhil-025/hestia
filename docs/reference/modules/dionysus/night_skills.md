# modules/dionysus/night_skills.py

[Source](../../../../modules/dionysus/night_skills.py) · [Index](../../README.md)

The evening itself: the party room for everybody's phones and the TV, a tune quiz with real songs, a playlist with a rise and
a landing, karaoke, and drinks with a look at what you can't have.

## tunes

```python
tunes(kind: str, n: int=8) -> list[dict]
```

Questions for "name that tune": half a minute of a song and four titles.

**Arguments**

- `kind` (`str`): An artist or a kind of music; the charts when empty.
- `n` (`int`): How many. Defaults to ``8``.

**Returns**

- `list[dict]`: ``q``, ``options``, ``right``, ``sound`` and ``note``; empty when Deezer has too little.

## begin

```python
begin(di: Any, key: str, about: str='') -> str
```

Start a game in the room, with questions from the internet where it needs them.

**Arguments**

- `di` (`Any`): Dionysus.
- `key` (`str`): Of ``arcade.GAMES``.
- `about` (`str`): The subject, artist or kind. Defaults to ``''``.

**Returns**

- `str`: The game's title.

**Raises**

- `ValueError`: When no room is open, or the game can't be played now.

## _link

```python
_link(di: Any) -> str
```

Where phones find the room.

**Arguments**

- `di` (`Any`): Dionysus.

**Returns**

- `str`: The address, or "" when only this computer can reach me.

## party_room

```python
party_room(di: Any, text: str, m: dict) -> Any
```

The room that guests enter with a code on their phones. Opening it lets people without a key reach the party, and only that, so I ask first.

Say, for example: "open the party room".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``close``, ``tv`` or ``who``.

**Returns**

- `Any`: The code and the address, or a question.

**Raises**

- `ValueError`: When the room is closed, or no TV is on.

## party_game

```python
party_game(di: Any, text: str, m: dict) -> tuple[str, dict]
```

Start a game on everybody's phones.

Say, for example: "start tambola in the party room".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``g`` the game, ``a`` what about; ``stop`` or ``next``.

**Returns**

- `tuple[str, dict]`: What was started.

**Raises**

- `ValueError`: When the game or the room is missing.

## party_playlist

```python
party_playlist(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A playlist that begins calm, peaks in the third quarter and lands softly.

Say, for example: "make a party playlist with bollywood for 3 hours".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``k`` artists or kinds of music, ``h`` hours.

**Returns**

- `tuple[str, dict]`: The songs, and a page with links.

**Raises**

- `ValueError`: When Deezer finds too little.

## karaoke

```python
karaoke(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A link to the karaoke version of a song, or songs that everybody can join in.

Say, for example: "karaoke for Tum Hi Ho".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` the song.

**Returns**

- `tuple[str, dict]`: The link.

## _parts

```python
_parts(d: dict) -> list[tuple[str, str]]
```

What goes into a drink.

**Arguments**

- `d` (`dict`): A record of TheCocktailDB.

**Returns**

- `list[tuple[str, str]]`: What and how much, in millilitres where it was in ounces.

## _apollo

```python
_apollo(di: Any, d: dict) -> tuple[bool, str]
```

What Apollo says about a drink.

**Arguments**

- `di` (`Any`): Dionysus.
- `d` (`dict`): The drink.

**Returns**

- `tuple[bool, str]`: Whether an allergy rules it out, and his words.

## drink

```python
drink(di: Any, text: str, m: dict) -> tuple[str, dict]
```

A drink by name, or drinks from what is there, with and without alcohol. Apollo looks at allergies and medicines first.

Say, for example: "suggest a cocktail" or "how do I make a mojito".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``d`` a name; ``w`` what is there; ``soft`` for no alcohol.

**Returns**

- `tuple[str, dict]`: The recipe, or a list.

**Raises**

- `ValueError`: When nothing is found.

## drink_count

```python
drink_count(di: Any, text: str, m: dict) -> tuple[str, dict]
```

How much alcohol some drinks hold, and how long the body needs. It never says that somebody may drive.

Say, for example: "how much alcohol is in 3 beers".

**Arguments**

- `di` (`Any`): Dionysus.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` the drinks.

**Returns**

- `tuple[str, dict]`: Grams and hours.

**Raises**

- `ValueError`: When I don't know the drink.
