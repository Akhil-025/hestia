# modules/dionysus/engine.py

[Source](../../../../modules/dionysus/engine.py) · [Index](../../README.md)

Dionysus, who looks after films, music, outings and fun.

He recommends something that fits your taste, plans evenings, keeps lists and remembers what you
didn't like.

## _normalise_recommendations

```python
_normalise_recommendations(value, intent: str) -> list
```

Local models sometimes return the recommendations as one string, a list of strings or null instead of a
list of objects; the formatters then crashed with AttributeError / TypeError. Always a list of dicts here:
'Inception (2010)' becomes {"title": "Inception", "year": "2010"}, 'Nujabes - Aruarian Dance' becomes
{"artist": "Nujabes", "track": "Aruarian Dance"}.

**Arguments**

- `value`: The value to work on.
- `intent` (`str`): Intent name.

**Returns**

- `list`: The cleaned recommendations.

## _not_found

```python
_not_found(text: str) -> str
```

Say that nothing was found, or that nobody could be asked.

**Arguments**

- `text` (`str`): What to say when the search itself worked.

**Returns**

- `str`: The reply.

## DionysusEngine

```python
class DionysusEngine(BaseModule)
```

Dionysus engine.

### DionysusEngine.__init__

```python
__init__(ollama_cfg: dict=None, browser_agent=None, memory=None, llm=None, mood_aware: bool=True, dismiss_expire_days: Optional[float]=_DEFAULT_DISMISS_EXPIRE_DAYS)
```

Initialise the ``DionysusEngine``.

**Arguments**

- `ollama_cfg` (`dict`): Ollama settings (``model``, ``host``, ``port``). Optional.
- `browser_agent`: Controls a browser without a window. Optional.
- `memory`: Unused; kept so older callers still work. Saved places and preferences come from
  Mnemosyne through the Query Port. Optional.
- `llm`: Language-model client. Optional.
- `mood_aware` (`bool`): Whether your mood influences suggestions. Defaults to ``True``.
- `dismiss_expire_days` (`Optional[float]`): The dismiss expire days. Defaults to
  ``_DEFAULT_DISMISS_EXPIRE_DAYS``.

### DionysusEngine.on_risk_raised

```python
on_risk_raised(envelope: dict) -> None
```

Propose a recharge break when the Oracle raises a burnout risk.

The proposal is a plan that waits for the user; Chronos books the time
only after they say yes. At most one proposal per week.

**Arguments**

- `envelope` (`dict`): The ``risk.raised`` event.

### DionysusEngine.attach_apollo

```python
attach_apollo(apollo) -> None
```

Kept so older wiring still runs; it does nothing.

A logged mood now comes from Apollo's ``recent_mood`` query, so Dionysus
keeps no reference to Apollo.

**Arguments**

- `apollo`: Ignored.

### DionysusEngine.attach_chronos

```python
attach_chronos(chronos) -> None
```

Kept so older wiring still runs; it does nothing.

Recharge routines are booked by Chronos through a plan step
(``set_reminder``), so Dionysus keeps no reference to Chronos.

**Arguments**

- `chronos`: Ignored.

### DionysusEngine.open_room

```python
open_room() -> Any
```

Open the party room, unless it is open.

**Returns**

- `Any`: The party room.

### DionysusEngine.begin_game

```python
begin_game(key: str, about: str='') -> str
```

Start a game in the room.

**Arguments**

- `key` (`str`): Which.
- `about` (`str`): The subject, the artist or the kind. Defaults to ``''``.

**Returns**

- `str`: Its title.

### DionysusEngine.show_party

```python
show_party() -> int
```

Put the big screen on the TV.

**Returns**

- `int`: On how many TVs.

**Raises**

- `ValueError`: When none is on.

### DionysusEngine._dismissed

```python
_dismissed(type_: str) -> list[str]
```

The titles you didn't want, as long as that still counts.

**Arguments**

- `type_` (`str`): Which kind it is.

**Returns**

- `list[str]`: The titles you didn't want, as long as that still counts.

### DionysusEngine._mood_hint

```python
_mood_hint(entities: dict, kind: str)
```

Recent logged mood to use when the request itself gave none.

Returns None (use the request as-is) if mood-awareness is off,
Apollo isn't attached, the user said a mood/genre, the query names
something specific, or no mood was logged in the last 48 hours.
Otherwise ``{"mood", "prompt", "header", "low_trend"}``.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `kind` (`str`): Kind of item.

**Returns**

- A dictionary with ``mood``, ``prompt``, ``low_trend`` and ``header``. None when there is
  nothing to give.

### DionysusEngine.can_handle

```python
can_handle(intent: str) -> bool
```

Return whether this module handles *intent*.

**Arguments**

- `intent` (`str`): Intent name.

**Returns**

- `bool`: True if this module handles *intent*, otherwise False.

### DionysusEngine.query_activity_options

```python
query_activity_options(params: dict) -> dict
```

Things on your open lists and what kind of activity fits now.

**Arguments**

- `params` (`dict`): What to ask about.

**Returns**

- `dict`: A state, the time and the values.

### DionysusEngine.handle

```python
handle(intent: str, entities: dict, context: dict) -> dict
```

Send a request to the method that answers it.

**Arguments**

- `intent` (`str`): Intent name.
- `entities` (`dict`): Entities the NLU extracted for this request.
- `context` (`dict`): Conversation context (recent turns, user details and similar).

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._list_add

```python
_list_add(entities: dict) -> dict
```

Answer requests such as "add dune to my watchlist".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._show_list

```python
_show_list(entities: dict) -> dict
```

Answer requests such as "what's on my watchlist".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._show_finished

```python
_show_finished(kind: Optional[str], raw: str) -> dict
```

Say what you finished this month or year.

**Arguments**

- `kind` (`Optional[str]`): Kind of item.
- `raw` (`str`): Your own words.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._finish_item

```python
_finish_item(entities: dict) -> dict
```

Answer requests such as "i finished dune, 4 stars".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine.get_context

```python
get_context() -> dict
```

Share nothing with other modules in advance; they ask when they need something.

**Returns**

- `dict`: What other modules may know; empty when there is nothing.

### DionysusEngine._dismiss_recommendation

```python
_dismiss_recommendation(entities: dict) -> dict
```

Answer requests such as "don't suggest Inception again".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._mark_seen

```python
_mark_seen(entities: dict) -> dict
```

Answer requests such as "I already watched The Matrix".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._ollama_call

```python
_ollama_call(prompt: str) -> str
```

Ask the language model for suggestions as JSON.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The finished text.

### DionysusEngine._ollama_text

```python
_ollama_text(prompt: str) -> str
```

Ask the language model for plain text.

**Arguments**

- `prompt` (`str`): Prompt sent to the language model.

**Returns**

- `str`: The finished text.

### DionysusEngine._parse

```python
_parse(raw: str, intent: str) -> Optional[dict]
```

Read what the language model wrote; None when it isn't usable.

**Arguments**

- `raw` (`str`): What the language model wrote.
- `intent` (`str`): Intent name.

**Returns**

- `Optional[dict]`: The parsed value.

### DionysusEngine._recommend_movie

```python
_recommend_movie(entities: dict, surprise: bool=False) -> dict
```

Answer requests such as "recommend a movie for tonight".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `surprise` (`bool`): Whether to choose something outside your usual taste. Defaults to
  ``False``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._fetch_omdb

```python
_fetch_omdb(title: str, year: str) -> Optional[dict]
```

Look up a film in OMDb, if a key is set.

**Arguments**

- `title` (`str`): Title text.
- `year` (`str`): The year.

**Returns**

- `Optional[dict]`: A film in OMDb. None if ``not OMDB_KEY`` or ``Exception`` is caught.

### DionysusEngine._rating_note

```python
_rating_note(omdb: dict) -> str
```

OMDB free tier doesn't give streaming — note availability from ratings.

**Arguments**

- `omdb` (`dict`): What the film service knows.

**Returns**

- `str`: OMDB free tier doesn't give streaming — note availability from ratings.

### DionysusEngine._resolve_area

```python
_resolve_area(area: str) -> str
```

Turn "", "near me", "nearby" into the user's live location label.

**Arguments**

- `area` (`str`): The place as you said it.

**Returns**

- `str`: The finished text.

### DionysusEngine._find_restaurant

```python
_find_restaurant(entities: dict) -> dict
```

Answer requests such as "suggest a restaurant near me".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._recommend_music

```python
_recommend_music(entities: dict, surprise: bool=False) -> dict
```

Answer requests such as "recommend some music for studying".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `surprise` (`bool`): Whether to choose something outside your usual taste. Defaults to
  ``False``.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._find_song

```python
_find_song(artist: str, track: str) -> Optional[dict]
```

A song at Deezer, which needs no key.

**Arguments**

- `artist` (`str`): The artist's name.
- `track` (`str`): The name of the song.

**Returns**

- `Optional[dict]`: ``link``, ``preview`` and ``popularity`` from 0 to 100; None when it isn't there.

### DionysusEngine._plan_outing

```python
_plan_outing(entities: dict) -> dict
```

Answer requests such as "help me plan an outing this weekend".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._safe_meal

```python
_safe_meal(cuisine: Optional[str]=None) -> tuple[Optional[dict], set]
```

A dish without anything you're allergic to in its name.

**Arguments**

- `cuisine` (`Optional[str]`): Such as ``"Indian"``. Optional.

**Returns**

- `tuple[Optional[dict], set]`: The dish, or None if none turned up, and what was avoided.

### DionysusEngine._recommend_recipe

```python
_recommend_recipe(entities: dict) -> dict
```

Suggest a meal or cocktail via TheMealDB / TheCocktailDB (both
free, community test key "1" — fine for hobby/personal-scale
use). New intent: `recommend_recipe`.

Say, for example: "suggest a meal for dinner" or "give me an Indian meal idea".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._find_events

```python
_find_events(entities: dict) -> dict
```

Events in the user's city via web search (BookMyShow / Insider style
listings). Results are search hits, not verified listings, and the reply
says so. Each hit is logged as type "event" so it can be dismissed,
marked seen, or given more/less-like-this feedback like anything else.

Say, for example: "any live music events this weekend" or "what's happening in Bandra on
Saturday".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._group_name

```python
_group_name(entities: dict) -> str
```

The group that a request means; "friends" without a name.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `str`: The group that a request means; "friends" without a name.

### DionysusEngine._set_outing_preferences

```python
_set_outing_preferences(entities: dict) -> dict
```

Remember what one person said: availability, likes, dislikes, budget.

Say, for example: "Asha is free sat evening and sunday afternoon, she likes thai".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._plan_group_outing

```python
_plan_group_outing(entities: dict) -> dict
```

Answer requests such as "when is everyone free".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._clear_group_outing

```python
_clear_group_outing(entities: dict) -> dict
```

Forget a group's plan, or one person in it.

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._what_fits

```python
_what_fits(entities: dict) -> dict
```

What kind of thing fits right now, from your free time, fun budget, sleep and mood.

Say, for example: "what can I do tonight that fits my day".

**Arguments**

- `entities` (`dict`): Unused.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._surprise_me

```python
_surprise_me(entities: dict) -> dict
```

Movies (default) or music picked on purpose from outside the user's
recent taste, to counter recommendation staleness.

Say, for example: "surprise me with a movie" or "surprise me with some music I wouldn't
normally listen to".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Movies (default) or music picked on purpose from outside the user's recent taste,
  to counter recommendation staleness.

### DionysusEngine._taste_block

```python
_taste_block(type_: str, surprise: bool=False) -> str
```

Extra prompt lines built from the user's own feedback and,
for "surprise me", a request to step outside their recent picks.

**Arguments**

- `type_` (`str`): Which kind it is.
- `surprise` (`bool`): Whether to choose something outside your usual taste. Defaults to
  ``False``.

**Returns**

- `str`: Extra prompt lines built from the user's own feedback and, for "surprise me", a
  request to step outside their recent picks.

### DionysusEngine._give_feedback

```python
_give_feedback(entities: dict, value: int) -> dict
```

Answer requests such as "less like this".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.
- `value` (`int`): The value to work on.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._schedule_recharge

```python
_schedule_recharge(entities: dict) -> dict
```

A repeating "recharge" downtime block, created as a Chronos reminder.

Say, for example: "schedule a weekend recharge, every Saturday at 5pm for 2 hours".

**Arguments**

- `entities` (`dict`): Entities the NLU extracted for this request.

**Returns**

- `dict`: Response dict with the reply text under ``response``.

### DionysusEngine._format_outing

```python
_format_outing(result: dict) -> str
```

Write the plan for an outing as text.

**Arguments**

- `result` (`dict`): Result to inspect.

**Returns**

- `str`: The formatted outing.

## _is_generic_request

```python
_is_generic_request(raw_query) -> bool
```

True when the query names nothing specific (no genre, title, artist or
mood word), so a logged mood is a fair thing to go on.

**Arguments**

- `raw_query`: Your own words.

**Returns**

- `bool`: True if the query names nothing specific (no genre, title, artist or mood word), so a
  logged mood is a fair thing to go on, otherwise False.

## _list_kind

```python
_list_kind(value, raw: str='', default: Optional[str]='watch') -> Optional[str]
```

watch / read / play / listen from an entity or the user's words.

**Arguments**

- `value`: The value to work on.
- `raw` (`str`): Your own words. Defaults to ``''``.
- `default` (`Optional[str]`): Value to fall back to. Defaults to ``'watch'``.

**Returns**

- `Optional[str]`: The text.

## _clean_title

```python
_clean_title(value) -> str
```

Tidy a title.

**Arguments**

- `value`: The value to work on.

**Returns**

- `str`: The cleaned title.

## _scale

```python
_scale(v: float, out_of: float=5.0) -> Optional[float]
```

A rating on a 1-5 scale, to the nearest half star.

**Arguments**

- `v` (`float`): The value.
- `out_of` (`float`): The highest possible rating. Defaults to ``5.0``.

**Returns**

- `Optional[float]`: A rating on a 1-5 scale, to the nearest half star. None if ``not 0 < v <=
  5``.

## _parse_rating

```python
_parse_rating(value, raw: str='') -> Optional[float]
```

A 1-5 rating from the rating entity ("4", "8/10") or the user's words ("4 stars", "8 out of 10", "loved it").
A bare number in the sentence is not a rating ("finished season 2"); it needs stars or a scale.

**Arguments**

- `value`: The value to work on.
- `raw` (`str`): The rating as you said it. Defaults to ``''``.

**Returns**

- `Optional[float]`: The parsed rating.

## _stars

```python
_stars(rating: Optional[float]) -> str
```

Write a rating.

**Arguments**

- `rating` (`Optional[float]`): Your rating.

**Returns**

- `str`: A rating.

## _days_since

```python
_days_since(ts) -> int
```

The days since a moment.

**Arguments**

- `ts`: The time.

**Returns**

- `int`: The days since a moment.

## _norm_type

```python
_norm_type(value) -> Optional[str]
```

Read what kind of thing is meant: film, book, game or music.

**Arguments**

- `value`: The value to work on.

**Returns**

- `Optional[str]`: What kind of thing is meant.

## _number

```python
_number(match) -> float
```

Read an amount such as "2k".

**Arguments**

- `match`: What was found in the request.

**Returns**

- `float`: An amount such as "2k".

## _to_rupees

```python
_to_rupees(value) -> Optional[float]
```

A rupee amount from whatever the model wrote ("400", "₹300-500", "free").
Ranges use the upper end so estimates err on the high side.

**Arguments**

- `value`: The value to work on.

**Returns**

- `Optional[float]`: A rupee amount from whatever the model wrote ("400", "₹300-500", "free").
  None if ``value is None or isinstance(value, bool)``.

## _outing_total

```python
_outing_total(result: dict) -> Optional[float]
```

Sum of the per-slot cost estimates, or None if no slot gave one.

**Arguments**

- `result` (`dict`): Result to inspect.

**Returns**

- `Optional[float]`: Sum of the per-slot cost estimates, or None if no slot gave one.

## _parse_budget

```python
_parse_budget(raw) -> Optional[dict]
```

``{"amount": per-person rupees | None, "tier": cheap/mid/premium | None}``
from text like "under 1500", "2k for two", or "cheap"; None if neither.

**Arguments**

- `raw`: The budget as you said it.

**Returns**

- `Optional[dict]`: The parsed budget.

## _range_text

```python
_range_text(lo, hi) -> str
```

Write a price range.

**Arguments**

- `lo`: The lower end.
- `hi`: The upper end.

**Returns**

- `str`: A price range.

## _budget_note

```python
_budget_note(info: Optional[dict]) -> str
```

Say what a budget covers.

**Arguments**

- `info` (`Optional[dict]`): What is known about the budget.

**Returns**

- `str`: The finished text.

## _price_in_text

```python
_price_in_text(text: str) -> Optional[float]
```

A per-person price stated in a search-result title, if there is one.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[float]`: A per-person price stated in a search-result title, if there is one. None
  if ``not m``.

## _restaurant_estimate

```python
_restaurant_estimate(title: str) -> Optional[dict]
```

A rough per-person band for one search-result title, or None.

Only what the title itself says is used: a price band written as ₹/$
symbols, or a word such as "fine dining". A title that states an amount
returns None (the amount is already on the line), and a title that says
nothing returns None rather than a guess. ``low``/``high`` are rupees per
person; ``high`` is None for an open-ended premium band.

**Arguments**

- `title` (`str`): Title text.

**Returns**

- `Optional[dict]`: A dictionary with ``basis``, ``level``, ``tier``, ``low`` and ``high``.

## _estimate_text

```python
_estimate_text(est: dict) -> str
```

Say what something will roughly cost and how sure that is.

**Arguments**

- `est` (`dict`): The estimate.

**Returns**

- `str`: The computed text.

## _estimate_verdict

```python
_estimate_verdict(est: dict, budget_info: Optional[dict]) -> str
```

How an estimated band sits against the stated budget ('' if no budget).

**Arguments**

- `est` (`dict`): The estimate.
- `budget_info` (`Optional[dict]`): What the evening may cost.

**Returns**

- `str`: The computed verdict.
