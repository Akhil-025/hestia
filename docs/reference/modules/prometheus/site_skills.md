# modules/prometheus/site_skills.py

[Source](../../../../modules/prometheus/site_skills.py) · [Index](../../README.md)

A site taken apart: what it is built with, how well it is made, who watches you there, dead links, what its terms take from you,
whether a shop deserves your money, where a short link leads, and whether a service is having a bad day.

## _head

```python
_head(got: web.Got) -> str
```

Headers and page in one text to search.

**Arguments**

- `got` (`web.Got`): The page.

**Returns**

- `str`: The text.

## site_built

```python
site_built(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What a site is made with, from its own traces.

Say, for example: "what is example.com built with".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: The techniques by kind.

## site_trackers

```python
site_trackers(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Who else learns of a visit.

Say, for example: "who is tracking me on example.com".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: Companies, what they do, and the cookies set at once.

## audit

```python
audit(got: web.Got) -> dict[str, tuple[int, list[str]]]
```

Judge a page from what it sends.

**Arguments**

- `got` (`web.Got`): The page.

**Returns**

- `dict[str, tuple[int, list[str]]]`: Points of 100 and what to improve, for speed, findability, access and safety.

## site_audit

```python
site_audit(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Speed, findability, access and safety of a page, with what to do.

Say, for example: "audit example.com".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: Points and the list of work.

## broken_links

```python
broken_links(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Try every link of a page.

Say, for example: "find broken links on example.com".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the address.

**Returns**

- `tuple[str, dict]`: Those that lead nowhere.

## terms

```python
terms(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

What you give away with "I agree".

Say, for example: "what's in the terms of Spotify".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is a service or the address of its terms.

**Returns**

- `tuple[str, dict]`: The points that matter.

**Raises**

- `ValueError`: When nobody has read them.

## outage

```python
outage(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether a service, or the internet of a country, is in trouble.

Say, for example: "is github down".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``s`` is a service, ``c`` a country.

**Returns**

- `tuple[str, dict]`: What its own status page says.

**Raises**

- `ValueError`: When it has none that I know.

## clean

```python
clean(url: str) -> str
```

A link without the parts that only follow you.

**Arguments**

- `url` (`str`): The link.

**Returns**

- `str`: The same place, shorter.

## link_expand

```python
link_expand(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Follow a link without opening it in your browser, and strip what follows you.

Say, for example: "where does https://bit.ly/3xyz go".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the link.

**Returns**

- `tuple[str, dict]`: Where it ends.

## _born

```python
_born(name: str) -> Optional[datetime]
```

When a domain was registered.

**Arguments**

- `name` (`str`): The domain.

**Returns**

- `Optional[datetime]`: The day, or None when it isn't known.

## shop_check

```python
shop_check(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Signs that a shop is honest, and signs that it isn't.

Say, for example: "is shopdeals.example.com a real shop".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is the shop.

**Returns**

- `tuple[str, dict]`: Both lists and what they add up to.

## domain_ideas

```python
domain_ideas(engine: Any, text: str, m: dict) -> tuple[str, dict]
```

Whether a name is free, or free names for an idea.

Say, for example: "suggest domain names for a bicycle workshop".

**Arguments**

- `engine` (`Any`): Prometheus.
- `text` (`str`): The request.
- `m` (`dict`): ``u`` is a domain, ``n`` an idea.

**Returns**

- `tuple[str, dict]`: The free ones.

**Raises**

- `ValueError`: When there is no name to try.
