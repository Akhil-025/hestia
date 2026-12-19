"""
core/event_contracts.py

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
"""
from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

CONTRACTS_DIR = Path(__file__).resolve().parent.parent / "contracts" / "events"
SENSITIVITIES = ("normal", "private", "secret")
_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$")
_JSON_TYPES = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list, tuple),
}


@dataclass(frozen=True)
class EventContract:
    """One event type's contract."""

    type_name: str
    owner: str
    topic: str
    schema_version: int
    sensitivity: str
    description: str
    required: tuple[str, ...] = ()
    properties: dict[str, dict] = field(default_factory=dict)

    def topic_for(self, source: str) -> str:
        """Return the bus topic this event uses when published by *source*.

        Args:
            source (str): The publishing module.

        Returns:
            str: The topic, with ``*`` replaced by the publisher for shared types.
        """
        return self.topic.replace("*", source, 1) if self.topic.startswith("*.") else self.topic

    def may_publish(self, source: str) -> bool:
        """Return whether *source* is allowed to publish this type.

        Args:
            source (str): The publishing module.

        Returns:
            bool: True if *source* owns the type or the type is shared, otherwise False.
        """
        return self.owner in ("*", source)

    def validate_payload(self, payload: Any) -> list[str]:
        """Check *payload* against the contract.

        Args:
            payload (Any): The event payload.

        Returns:
            list[str]: Problems found; empty when the payload is valid.
        """
        if not isinstance(payload, dict):
            return [f"{self.type_name}: payload must be an object, got {type(payload).__name__}"]
        errors = [f"{self.type_name}: missing required field {k!r}" for k in self.required if k not in payload]
        for key, spec in self.properties.items():
            if key not in payload or payload[key] is None:
                continue
            want = spec.get("type")
            ok_types = _JSON_TYPES.get(want)
            val = payload[key]
            if ok_types and (not isinstance(val, ok_types) or (want in ("integer", "number") and isinstance(val, bool))):
                errors.append(f"{self.type_name}: field {key!r} should be {want}, got {type(val).__name__}")
            if "enum" in spec and val not in spec["enum"]:
                errors.append(f"{self.type_name}: field {key!r} must be one of {spec['enum']}, got {val!r}")
        return errors


class ContractRegistry:
    """All event contracts, looked up by type or by topic."""

    def __init__(self, directory: Path = CONTRACTS_DIR) -> None:
        """Load every ``*.json`` contract in *directory*.

        Args:
            directory (Path): Folder holding the contract files. Defaults to ``CONTRACTS_DIR``.
        """
        self.directory = Path(directory)
        self._by_type: dict[str, EventContract] = {}
        self._by_topic: dict[str, EventContract] = {}
        self.errors: list[str] = []
        self._load()

    def _load(self) -> None:
        """Read and check the contract files; problems go to ``self.errors``."""
        if not self.directory.is_dir():
            return
        for path in sorted(self.directory.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self.errors.append(f"{path.name}: unreadable ({exc})")
                continue
            c = _from_doc(doc)
            if c is None:
                self.errors.append(f"{path.name}: missing type_name, owner or topic")
                continue
            problems = []
            if path.stem != c.type_name:
                problems.append(f"file name should be {c.type_name}.json")
            if not _TYPE_RE.match(c.type_name):
                problems.append("type_name must look like noun.verb")
            if c.sensitivity not in SENSITIVITIES:
                problems.append(f"sensitivity must be one of {SENSITIVITIES}")
            if c.type_name in self._by_type:
                problems.append("duplicate type_name")
            if problems:
                self.errors.extend(f"{path.name}: {p}" for p in problems)
                continue
            self._by_type[c.type_name] = c
            if "*" not in c.topic:
                self._by_topic[c.topic] = c

    def types(self) -> list[str]:
        """Return every contracted event type.

        Returns:
            list[str]: Type names, sorted.
        """
        return sorted(self._by_type)

    def get(self, type_name: str) -> Optional[EventContract]:
        """Return the contract for *type_name*.

        Args:
            type_name (str): Canonical event type, such as ``habit.completed``.

        Returns:
            Optional[EventContract]: The contract, or None when the type has none.
        """
        return self._by_type.get(type_name)

    def for_topic(self, topic: str) -> Optional[EventContract]:
        """Return the contract published on *topic*.

        Args:
            topic (str): Bus topic, such as ``artemis.habit_completed``.

        Returns:
            Optional[EventContract]: The contract, or None when the topic has none.
        """
        c = self._by_topic.get(topic)
        if c is not None:
            return c
        module, _, event = topic.partition(".")
        for shared in self._by_type.values():
            if shared.owner == "*" and shared.topic == f"*.{event}":
                return shared
        return None

    def resolve(self, source: str, event: str) -> Optional[EventContract]:
        """Find the contract for an event *source* publishes as *event*.

        *event* may be the canonical type (``alert.raised``) or the module-local
        name (``alert_raised``).

        Args:
            source (str): The publishing module.
            event (str): Event name as passed to ``publish``.

        Returns:
            Optional[EventContract]: The matching contract, or None.
        """
        return self._by_type.get(event) or self.for_topic(f"{source}.{event}")


def _from_doc(doc: dict) -> Optional[EventContract]:
    """Build a contract from its parsed JSON.

    Args:
        doc (dict): The parsed contract file.

    Returns:
        Optional[EventContract]: The contract, or None when a required key is missing.
    """
    if not isinstance(doc, dict) or not all(doc.get(k) for k in ("type_name", "owner", "topic")):
        return None
    payload = doc.get("payload") or {}
    return EventContract(
        type_name=str(doc["type_name"]),
        owner=str(doc["owner"]),
        topic=str(doc["topic"]),
        schema_version=int(doc.get("schema_version", 1)),
        sensitivity=str(doc.get("sensitivity", "normal")),
        description=str(doc.get("description", "")),
        required=tuple(payload.get("required") or ()),
        properties=dict(payload.get("properties") or {}),
    )


_registry: Optional[ContractRegistry] = None
_lock = threading.Lock()


def registry() -> ContractRegistry:
    """Return the shared contract registry, loading it on first use.

    Returns:
        ContractRegistry: The process-wide registry.
    """
    global _registry
    with _lock:
        if _registry is None:
            _registry = ContractRegistry()
            for err in _registry.errors:
                logger.warning("Event contract problem: %s", err)
        return _registry
