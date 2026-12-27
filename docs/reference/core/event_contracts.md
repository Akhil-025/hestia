# core/event_contracts.py

[Source](../../../core/event_contracts.py) · [Index](../README.md)

Event contracts: one JSON file per event type in ``contracts/events/``.

A contract names the event's canonical type (``noun.past_tense_verb``, such as
``habit.completed``), the module that owns it, the bus topic it is published on,
its schema version, how sensitive its payload is, and the payload's fields.

Rules the contracts enforce:

* Only the owner may publish a type. ``alert.raised`` is the one shared type
  (owner ``*``): every module raises alerts and Hestia delivers them.
* Payloads carry references and the few fields subscribers need, never whole
  records.

Validation is deliberately small (required keys, JSON types, enums) so it needs
no extra dependency and runs on every publish without measurable cost.

## EventContract

```python
class EventContract
```

One event type's contract.

### EventContract.topic_for

```python
topic_for(source: str) -> str
```

Return the bus topic this event uses when published by *source*.

**Arguments**

- `source` (`str`): The publishing module.

**Returns**

- `str`: The topic, with ``*`` replaced by the publisher for shared types.

### EventContract.may_publish

```python
may_publish(source: str) -> bool
```

Return whether *source* is allowed to publish this type.

**Arguments**

- `source` (`str`): The publishing module.

**Returns**

- `bool`: True if *source* owns the type or the type is shared, otherwise False.

### EventContract.validate_payload

```python
validate_payload(payload: Any) -> list[str]
```

Check *payload* against the contract.

**Arguments**

- `payload` (`Any`): The event payload.

**Returns**

- `list[str]`: Problems found; empty when the payload is valid.

## ContractRegistry

```python
class ContractRegistry
```

All event contracts, looked up by type or by topic.

### ContractRegistry.__init__

```python
__init__(directory: Path=CONTRACTS_DIR) -> None
```

Load every ``*.json`` contract in *directory*.

**Arguments**

- `directory` (`Path`): Folder holding the contract files. Defaults to ``CONTRACTS_DIR``.

### ContractRegistry._load

```python
_load() -> None
```

Read and check the contract files; problems go to ``self.errors``.

### ContractRegistry.types

```python
types() -> list[str]
```

Return every contracted event type.

**Returns**

- `list[str]`: Type names, sorted.

### ContractRegistry.get

```python
get(type_name: str) -> Optional[EventContract]
```

Return the contract for *type_name*.

**Arguments**

- `type_name` (`str`): Canonical event type, such as ``habit.completed``.

**Returns**

- `Optional[EventContract]`: The contract, or None when the type has none.

### ContractRegistry.for_topic

```python
for_topic(topic: str) -> Optional[EventContract]
```

Return the contract published on *topic*.

**Arguments**

- `topic` (`str`): Bus topic, such as ``artemis.habit_completed``.

**Returns**

- `Optional[EventContract]`: The contract, or None when the topic has none.

### ContractRegistry.resolve

```python
resolve(source: str, event: str) -> Optional[EventContract]
```

Find the contract for an event *source* publishes as *event*.

*event* may be the canonical type (``alert.raised``) or the module-local
name (``alert_raised``).

**Arguments**

- `source` (`str`): The publishing module.
- `event` (`str`): Event name as passed to ``publish``.

**Returns**

- `Optional[EventContract]`: The matching contract, or None.

## _from_doc

```python
_from_doc(doc: dict) -> Optional[EventContract]
```

Build a contract from its parsed JSON.

**Arguments**

- `doc` (`dict`): The parsed contract file.

**Returns**

- `Optional[EventContract]`: The contract, or None when a required key is missing.

## registry

```python
registry() -> ContractRegistry
```

Return the shared contract registry, loading it on first use.

**Returns**

- `ContractRegistry`: The process-wide registry.
