# modules/prometheus/market_skills.py

[Source](../../../../modules/prometheus/market_skills.py) · [Index](../../README.md)

Markets, seen from the outside: companies that show a reason to buy this week, what changed at your competitors, and a hard question
weighed from both sides. Only public pages are read; nobody is contacted, and no account is made anywhere.

## page

```python
page(engine: Any, url: str) -> Any
```

A public page as the navigator reads it, without sentences that give orders to an assistant.

**Arguments**

- `engine` (`Any`): Prometheus.
- `url` (`str`): The address.

**Returns**

- `Any`: The page, or None when it can't be read or isn't public.

## look_up

```python
look_up(engine: Any, queries: list[tuple], n: int=8) -> list[Any]
```

Several searches at once.

**Arguments**

- `engine` (`Any`): Prometheus.
- `queries` (`list[tuple]`): Words, focus (``web`` or ``news``) and time limit of each.
- `n` (`int`): Results of each. Defaults to ``8``.

**Returns**

- `list[Any]`: The results in turn, each address once.

**Raises**

- `ValueError`: When nothing answers because there is no internet.

## company

```python
company(title: str) -> str
```

The company a headline is about.

**Arguments**

- `title` (`str`): Such as "Acme Pumps opens new plant in Pune".

**Returns**

- `str`: Its name, or "" when the headline doesn't begin with one.

## signal_in

```python
signal_in(text: str) -> str
```

Which reason to buy a text shows.

**Arguments**

- `text` (`str`): A headline or passage.

**Returns**

- `str`: A key of the signals, or "".

## first_mail

```python
first_mail(name: str, what: str, headline: str, kind: str) -> str
```

A first message that opens with what happened there, under 80 words.

**Arguments**

- `name` (`str`): The company.
- `what` (`str`): What you sell.
- `headline` (`str`): What happened.
- `kind` (`str`): The signal.

**Returns**

- `str`: The text.

## find_leads

```python
find_leads(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Companies that show a reason to buy now, each with the proof, whom to write to, a fit score and a first mail.

Say, for example: "find leads for vibration sensors sold to pump makers". "I sell vibration sensors to pump makers; my best customers are
Asha Pumps, Ravi Motors" makes me look for what happened at those before they bought.

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``what`` and ``who``; what you said last when empty.

**Returns**

- `tuple[str, dict]`: The companies, the best fit first.

**Raises**

- `ValueError`: When it isn't clear what you sell, or nothing has proof.

## snapshot

```python
snapshot(engine: Any, rival: dict) -> dict[str, dict]
```

The pages of a competitor as they are now.

**Arguments**

- `engine` (`Any`): Prometheus.
- `rival` (`dict`): ``urls`` with the first being the home page.

**Returns**

- `dict[str, dict]`: ``home``, ``prices``, ``jobs`` and ``reviews`` where found, each with ``url`` and ``lines``.

## changes

```python
changes(old: dict[str, dict], new: dict[str, dict]) -> list[dict]
```

What is really different between two snapshots; small changes of wording, counters and dates don't count.

**Arguments**

- `old` (`dict[str, dict]`): The earlier one.
- `new` (`dict[str, dict]`): The later one.

**Returns**

- `list[dict]`: ``part``, ``kind`` (``price``, ``job``, ``new`` or ``gone``), ``before``, ``after`` and ``url``.

## rival_add

```python
rival_add(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Begin or stop to watch a competitor's public pages.

Say, for example: "watch the competitor Ravi Sensors: example.com, example.com/pricing".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``name`` and ``u``, the addresses; or ``name2`` to stop.

**Returns**

- `tuple[str, dict]`: What is watched.

**Raises**

- `ValueError`: When it isn't watched, or an address isn't public.

## rival_report

```python
rival_report(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Real changes on your competitors' public pages since the last look, before and after, apart from what they might mean.

Say, for example: "what changed at my competitors".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): Unused.

**Returns**

- `tuple[str, dict]`: The changes; one line when nothing important did.

**Raises**

- `ValueError`: When none is watched.

## origin

```python
origin(got: Any) -> dict
```

Who made a page, of what kind it is, and who paid when it says so.

**Arguments**

- `got` (`Any`): The page.

**Returns**

- `dict`: ``by``, ``kind``, ``weight`` (1 to 3), ``date``, ``paid`` and ``method``.

## same_study

```python
same_study(pages: list) -> list[int]
```

Which pages repeat the same study.

**Arguments**

- `pages` (`list`): Pages with ``text``.

**Returns**

- `list[int]`: For each page the place of the first that rests on the same source: a shared DOI, or two or more shared unusual figures.

## weigh_evidence

```python
weigh_evidence(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

A question answered from both sides: at least eight sources opened, repeats of one study counted once, and how sure to be.

Say, for example: "weigh the evidence: do heat pumps pay off in a mild climate".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``q``.

**Returns**

- `tuple[str, dict]`: The answer in three sentences, both cases, confidence, and where it comes from.

**Raises**

- `ValueError`: When too few sources can be opened.
