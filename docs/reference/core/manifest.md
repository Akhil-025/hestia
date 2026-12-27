# core/manifest.py

[Source](../../../core/manifest.py) · [Index](../README.md)

Module manifests: each module's ``manifest.yaml`` says what it owns and how it
cooperates. ``config/ownership.yaml`` is generated from all of them and is the
single noun-to-owner map.

A manifest has two kinds of fields.

Written by hand (the module's declaration):

* ``domain``: one sentence describing the module's area.
* ``owns_nouns``: the things it is the system of record for.
* ``never_owns``: requests it must hand to another module.
* ``tables``: for each table it creates, the noun the table holds.
* ``legacy_tables``: tables still created in the module's older database only
  so their new owner can copy the rows across; maps each to that owner.
* ``reads_nouns``: nouns other modules own that this module only reads,
  through the Query Port (the Oracle reads habits and moods). A read-only
  intent may name them.
* ``data_paths``: files and folders it writes, relative to ``data/``.
* ``queries_exposed``: read-only questions other modules may ask
  (``core/query_port.py``), each ``{name, description, version}``.
* ``heartbeat_jobs``: scheduled work it wants, each ``{name, cadence, quiet_hours}``.
* ``health_checks``: what "healthy" means for it.

Generated from the code by ``scripts/build_manifests.py`` (so they can never
drift): ``intents``, ``publishes``, ``subscribes`` and ``autonomy_defaults``.
The boundary tests (``tests/test_boundaries.py``) fail when a generated field is
out of date.

## Manifest

```python
class Manifest
```

One module's manifest.

### Manifest.to_doc

```python
to_doc() -> dict
```

Return the manifest as a plain dict in file order.

**Returns**

- `dict`: The fields to write to ``manifest.yaml``.

## manifest_path

```python
manifest_path(module: str, root: Path=ROOT) -> Path
```

Return where *module*'s manifest lives.

**Arguments**

- `module` (`str`): Module name (``core`` for Hestia's own module).
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `Path`: The ``manifest.yaml`` path.

## load

```python
load(path: Path) -> Manifest
```

Read one manifest file.

**Arguments**

- `path` (`Path`): The ``manifest.yaml`` file.

**Returns**

- `Manifest`: The manifest.

**Raises**

- `ValueError`: If the file has no ``module`` key.

## load_all

```python
load_all(root: Path=ROOT) -> dict[str, Manifest]
```

Read every module's manifest that exists.

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, Manifest]`: Manifests by module name.

## save

```python
save(manifest: Manifest) -> None
```

Write a manifest back to its file.

**Arguments**

- `manifest` (`Manifest`): The manifest to write.

## module_files

```python
module_files(module: str, root: Path=ROOT) -> list[Path]
```

Return the Python files that belong to *module*.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `list[Path]`: Source files, sorted.

## scan_tables

```python
scan_tables(module: str, root: Path=ROOT) -> dict[str, list[str]]
```

Find the SQL tables *module* creates.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, list[str]]`: Table name to the files (relative to *root*) that create it.

## _class_dict_attr

```python
_class_dict_attr(tree: ast.AST, attr: str) -> dict[str, Any]
```

Collect string-keyed dict literals assigned to class attribute *attr*.

**Arguments**

- `tree` (`ast.AST`): Parsed module source.
- `attr` (`str`): Attribute name, such as ``EVENT_SUBSCRIPTIONS``.

**Returns**

- `dict[str, Any]`: The merged literal entries.

## scan_subscriptions

```python
scan_subscriptions(module: str, root: Path=ROOT) -> list[str]
```

Find the event patterns *module* subscribes to.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `list[str]`: Sorted subscription patterns from ``EVENT_SUBSCRIPTIONS``.

## scan_queries

```python
scan_queries(module: str, root: Path=ROOT) -> dict[str, str]
```

Find the queries *module* declares in ``QUERIES``.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, str]`: Query name to handler method name.

## scan_query_docs

```python
scan_query_docs(module: str, root: Path=ROOT) -> dict[str, str]
```

Find *module*'s declared queries with the first line of each handler's docstring.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, str]`: Query name to description.

## scan_publishes

```python
scan_publishes(module: str, root: Path=ROOT) -> list[str]
```

Find the events *module* publishes, as canonical types where a contract exists.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `list[str]`: Sorted event types (or ``module.event`` topics without a contract).

## autonomy_summary

```python
autonomy_summary(intents: list[str]) -> dict[str, list[str]]
```

Group *intents* by their default autonomy level.

**Arguments**

- `intents` (`list[str]`): Registry intent names.

**Returns**

- `dict[str, list[str]]`: Level label (``L0 suggest`` ... ``L3 silent``) to sorted intents; empty levels omitted.

## generated_fields

```python
generated_fields(module: str, root: Path=ROOT) -> dict[str, Any]
```

Compute the generated manifest fields for *module* from the code.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, Any]`: ``intents``, ``publishes``, ``subscribes`` and ``autonomy_defaults``.

## build_ownership

```python
build_ownership(manifests: dict[str, Manifest]) -> dict[str, Any]
```

Build the ownership map from all manifests.

**Arguments**

- `manifests` (`dict[str, Manifest]`): Manifests by module name.

**Returns**

- `dict[str, Any]`: ``nouns`` (noun to owner), ``intents`` (intent to owner), ``tables``
  (``module.table`` to noun) and ``events`` (event type to owner).

## ownership_text

```python
ownership_text(manifests: dict[str, Manifest]) -> str
```

Render ``config/ownership.yaml``.

**Arguments**

- `manifests` (`dict[str, Manifest]`): Manifests by module name.

**Returns**

- `str`: The file's text.

## find_manifest

```python
find_manifest(module: str, root: Path=ROOT) -> Optional[Manifest]
```

Return *module*'s manifest, or None when it has none.

**Arguments**

- `module` (`str`): Module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `Optional[Manifest]`: *module*'s manifest, or None when it has none.
