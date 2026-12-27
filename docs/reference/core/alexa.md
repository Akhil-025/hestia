# core/alexa.py

[Source](../../../core/alexa.py) · [Index](../README.md)

Hestia on an Amazon Echo: "Alexa, ask my hestia what is on today".

Amazon sends what you said to an address on the internet and speaks what comes back. That address is a tunnel you start yourself
(``docs/DEVICES.md``, Part 10), and it leads to a small server of its own on this computer. Nothing but the Echo's requests can be
reached there: not the web pages, not the other addresses.

Off by default. When it is on, every request must

* carry Amazon's signature, made with a certificate for ``echo-api.amazon.com``,
* be at most 150 seconds old,
* come from your own skill (``alexa.skill_id``).

An Echo doesn't tell Hestia who is speaking. So the modules in ``alexa.keep_private`` (money, mail, health and more) don't answer
there, a "yes" only counts for a question asked on that Echo, and the laptop can't be changed from it.

## slug

```python
slug(start: str) -> str
```

Name the intent for a beginning; Alexa allows letters and underscores only.

**Arguments**

- `start` (`str`): The beginning, such as ``remind me``.

**Returns**

- `str`: The intent's name, such as ``Say_remind_me``.

## model

```python
model(invocation: str='my hestia') -> dict
```

The description of the skill that is pasted into Amazon's developer console.

**Arguments**

- `invocation` (`str`): What you call Hestia towards Alexa; Amazon wants two words. Defaults to ``'my hestia'``.

**Returns**

- `dict`: The interaction model, ready to be written as JSON.

**Raises**

- `ValueError`: If the name has fewer than two words, capitals, or a word that Alexa keeps for itself.

## Refused

```python
class Refused(Exception)
```

A request that isn't from Amazon, is too old or belongs to another skill.

## certificate_url

```python
certificate_url(url: str) -> str
```

Accept an address only where Amazon keeps its certificates.

**Arguments**

- `url` (`str`): The address that came with the request.

**Returns**

- `str`: The tidied address.

**Raises**

- `Refused`: If it is any other address.

## _fetch

```python
_fetch(url: str) -> bytes
```

Fetch a certificate.

**Arguments**

- `url` (`str`): Its address.

**Returns**

- `bytes`: The certificates as text (PEM).

## _roots

```python
_roots() -> list
```

The certificate authorities that browsers trust.

**Returns**

- `list`: Their certificates.

## check_chain

```python
check_chain(pem: bytes, now: datetime, roots: Iterable[Any]) -> Any
```

Follow the certificates from the signer up to an authority that browsers trust.

**Arguments**

- `pem` (`bytes`): The signer's certificate, followed by those that vouch for it.
- `now` (`datetime`): The present time.
- `roots` (`Iterable[Any]`): The trusted authorities.

**Returns**

- `Any`: The signer's certificate.

**Raises**

- `Refused`: If a certificate is missing, outdated, or made out to somebody else.

## Gatekeeper

```python
class Gatekeeper
```

Checks that a request comes from Amazon, is fresh and is meant for your skill.

### Gatekeeper.__init__

```python
__init__(skill_id: str, fetch: Callable[[str], bytes]=_fetch, roots: Callable[[], list]=_roots, clock: Callable[[], float]=time.time) -> None
```

Set up the checks.

**Arguments**

- `skill_id` (`str`): Your skill's number at Amazon.
- `fetch` (`Callable[[str], bytes]`): Fetches a certificate; for tests. Defaults to ``_fetch``.
- `roots` (`Callable[[], list]`): Gives the trusted authorities; for tests. Defaults to ``_roots``.
- `clock` (`Callable[[], float]`): Gives the time; for tests. Defaults to ``time.time``.

### Gatekeeper.check

```python
check(body: bytes, address: str, signature: str) -> dict
```

Check a request.

**Arguments**

- `body` (`bytes`): What was sent, exactly as it came.
- `address` (`str`): Where the certificate is (``SignatureCertChainUrl``).
- `signature` (`str`): The signature (``Signature-256``).

**Returns**

- `dict`: The request.

**Raises**

- `Refused`: If anything is wrong with it.

## spoken

```python
spoken(text: str) -> str
```

Make an answer fit for being read out: no signs, and not endless.

**Arguments**

- `text` (`str`): The answer.

**Returns**

- `str`: At most ``MOST`` characters, cut after a sentence.

## reply

```python
reply(text: str, stay: bool=False, again: str='') -> dict
```

Write an answer in the form that Alexa reads.

**Arguments**

- `text` (`str`): What to say; nothing is said when it is empty.
- `stay` (`bool`): Whether to go on listening. Defaults to ``False``.
- `again` (`str`): What to ask when nobody answers. Defaults to ``''``.

**Returns**

- `dict`: The answer for Alexa.

## AlexaSkill

```python
class AlexaSkill
```

What Hestia answers on an Echo.

### AlexaSkill.__init__

```python
__init__(config: Optional[dict], process: Callable[[str], str], *, pending: Optional[Callable[[], bool]]=None, wait: float=WAIT, gatekeeper: Optional[Gatekeeper]=None) -> None
```

Set up the skill; ``start`` opens its server.

**Arguments**

- `config` (`Optional[dict]`): The part ``alexa`` of the settings.
- `process` (`Callable[[str], str]`): Answers a request.
- `pending` (`Optional[Callable[[], bool]]`): Says whether something waits for your yes. Optional.
- `wait` (`float`): How many seconds an answer may take before Alexa says that it takes longer. Defaults to ``WAIT``.
- `gatekeeper` (`Optional[Gatekeeper]`): Checks requests; for tests. Optional.

### AlexaSkill.silent

```python
silent(module: str, intent: str='') -> bool
```

Whether something stays unsaid on an Echo. The orchestrator asks this before any module answers.

**Arguments**

- `module` (`str`): The module's name.
- `intent` (`str`): What is asked. Defaults to ``''``.

**Returns**

- `bool`: True for private modules and intents, and for most of Hestia's own abilities.

### AlexaSkill._work

```python
_work(text: str) -> tuple[str, bool]
```

Answer a request as one that came from an Echo.

**Arguments**

- `text` (`str`): The request.

**Returns**

- `tuple[str, bool]`: What to say, and whether Hestia waits for an answer.

### AlexaSkill._told

```python
_told(session: str, job: Future, stay: bool) -> dict
```

Give an answer, or say that it takes a moment.

**Arguments**

- `session` (`str`): The conversation.
- `job` (`Future`): The work.
- `stay` (`bool`): Whether to go on listening afterwards.

**Returns**

- `dict`: The answer for Alexa.

### AlexaSkill.handle

```python
handle(data: dict) -> dict
```

Answer a checked request.

**Arguments**

- `data` (`dict`): The request from Amazon.

**Returns**

- `dict`: The answer for Alexa.

### AlexaSkill._confirm

```python
_confirm(word: str) -> tuple[str, bool]
```

Pass on a yes or no to the question that was asked on this Echo.

**Arguments**

- `word` (`str`): ``yes`` or ``no``.

**Returns**

- `tuple[str, bool]`: What to say, and whether Hestia waits for another answer.

### AlexaSkill.app

```python
app() -> Any
```

Build the small server: one address, and only for Amazon.

**Returns**

- `Any`: The Flask app.

### AlexaSkill.start

```python
start() -> bool
```

Open the server for the tunnel, on this computer only.

**Returns**

- `bool`: True if it runs; False when Alexa is off or the settings aren't complete.

### AlexaSkill.stop

```python
stop() -> None
```

Close the server.

### AlexaSkill.status

```python
status() -> str
```

Say whether your Echo can reach Hestia, and what is missing.

**Returns**

- `str`: One or two sentences.
