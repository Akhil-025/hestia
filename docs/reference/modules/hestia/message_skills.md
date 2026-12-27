# modules/hestia/message_skills.py

[Source](../../../../modules/hestia/message_skills.py) · [Index](../../README.md)

Short messages to your own phone or channels (ntfy, Discord, Slack) and your Notion pages. Whatever others can read asks first.
They are here and not in Hermes, because Hermes only runs with a Google account.

## push

```python
push(core: Any, text: str, m: dict) -> tuple[str, dict]
```

Push a message to your own phone with ntfy.

Say, for example: "push to my phone: the print is done".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``t`` is the message.

**Returns**

- `tuple[str, dict]`: That it is sent.

**Raises**

- `ValueError`: When there is no message or the topic is easy to guess.

## post_channel

```python
post_channel(core: Any, text: str, m: dict) -> Any
```

Post to your Discord or Slack channel, after your yes.

Say, for example: "post to discord: meeting moved to 5".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``w`` is where, ``t`` the message.

**Returns**

- `Any`: The question, or that it is posted.

**Raises**

- `ValueError`: When something is missing or the address isn't one of theirs.

## _title

```python
_title(page: dict) -> str
```

The title of a Notion page or table.

**Arguments**

- `page` (`dict`): The record.

**Returns**

- `str`: Its title.

## notion

```python
notion(core: Any, text: str, m: dict) -> Any
```

Find pages in Notion, or add a line to the page you chose.

Say, for example: "search notion for thesis".

**Arguments**

- `core` (`Any`): Hestia.
- `text` (`str`): The request.
- `m` (`dict`): ``q`` to find, ``t`` to add.

**Returns**

- `Any`: Pages, a question, or that it is saved.

**Raises**

- `ValueError`: When nothing is asked or found.
