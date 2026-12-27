# scripts/build_manifests.py

[Source](../../../scripts/build_manifests.py) · [Index](../README.md)

Refresh the generated parts of every module's ``manifest.yaml`` (intents,
published and subscribed events, autonomy defaults, the list of tables) and
regenerate ``config/ownership.yaml``.

    python scripts/build_manifests.py           # update the files
    python scripts/build_manifests.py --check   # exit 1 if anything is out of date

Hand-written fields (domain, owned nouns, table nouns, queries, jobs, health
checks) are kept. A new table gets the noun ``unassigned`` until you fill it
in; the boundary tests refuse that.

## refreshed

```python
refreshed(module: str) -> mf.Manifest
```

Return *module*'s manifest with its generated fields brought up to date.

**Arguments**

- `module` (`str`): Module name.

**Returns**

- `mf.Manifest`: The refreshed manifest (not yet written).

## main

```python
main(argv=None) -> int
```

Update or check the manifests and the ownership map.

**Arguments**

- `argv`: Command-line arguments (defaults to ``sys.argv``). Optional.

**Returns**

- `int`: 0 when everything is (now) up to date, 1 when ``--check`` found differences.
