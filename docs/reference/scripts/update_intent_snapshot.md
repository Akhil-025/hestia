# scripts/update_intent_snapshot.py

[Source](../../../scripts/update_intent_snapshot.py) · [Index](../README.md)

Maintains tests/snapshots/intent_snapshot.json: every intent Hecate can route, and the module it routes to.
tests/test_intent_snapshot.py fails if any intent in the snapshot disappears or moves to another module, so a
refactor can't silently remove a feature. New intents are always allowed; run this script to record them.

    python scripts/update_intent_snapshot.py            # add new intents, keep everything already recorded
    python scripts/update_intent_snapshot.py --check    # exit 1 if the registry and snapshot differ
    python scripts/update_intent_snapshot.py --allow-removal   # also drop intents that no longer exist (deliberate!)

## current_registry

```python
current_registry(root: Path=ROOT) -> dict[str, str]
```

The intents as they are now.

**Arguments**

- `root` (`Path`): Root directory to start from. Defaults to ``ROOT``.

**Returns**

- `dict[str, str]`: The intents as they are now.

## current_version

```python
current_version(root: Path=ROOT) -> str
```

The present version of the registry.

**Arguments**

- `root` (`Path`): Root directory to start from. Defaults to ``ROOT``.

**Returns**

- `str`: The present version of the registry.

## load_snapshot

```python
load_snapshot(path: Path=SNAPSHOT) -> dict[str, str]
```

Read the snapshot that the tests compare with.

**Arguments**

- `path` (`Path`): Filesystem path to work on. Defaults to ``SNAPSHOT``.

**Returns**

- `dict[str, str]`: The snapshot that the tests compare with.

## diff

```python
diff(snapshot: dict[str, str], registry: dict[str, str]) -> dict[str, list]
```

Name the intents that were added, removed or moved.

**Arguments**

- `snapshot` (`dict[str, str]`): The intents as they were.
- `registry` (`dict[str, str]`): The intents as they are now.

**Returns**

- `dict[str, list]`: A dictionary with ``added``, ``removed`` and ``moved``.

## main

```python
main(argv=None) -> int
```

Bring the snapshot up to date after an intended change.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
