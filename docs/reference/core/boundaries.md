# core/boundaries.py

[Source](../../../core/boundaries.py) · [Index](../README.md)

The checks that keep modules from overlapping. Each check returns a set of
violation strings; ``tests/test_boundaries.py`` compares them with
``config/boundary_baseline.yaml``.

The baseline lists the overlaps that exist today and are scheduled to be
removed. It may only shrink: a new violation fails the build, and so does a
baseline entry that has already been fixed (delete it from the file).

Checks:

1. ``imports``: a module importing another module (or ``main``/``web_ui``),
   or keeping another module it was handed (``self.x = other_module`` in a
   constructor or ``attach_*`` method).
2. ``intent_ownership``: every registered intent has exactly one owner with a
   manifest, and every manifest lists exactly the registry's intents.
3. ``near_duplicate_intents``: two modules' intents with the same action name,
   or whose example phrasings overlap heavily.
4. ``single_writer``: a module writing a SQL table it does not declare.
5. ``event_contracts``: contracts that are malformed, events published without
   a contract or by a non-owner, subscriptions to events nobody publishes.
6. ``nouns``: tables without a noun, nouns owned by another module, nouns
   claimed twice; ``intent_nouns``: intents that act on another module's noun.
7. ``aliases``: phrase aliases and renamed intents that no longer resolve.

## _rel

```python
_rel(p: Path, root: Path) -> str
```

Path of *p* relative to *root*, with forward slashes.

**Arguments**

- `p` (`Path`): A path inside *root*.
- `root` (`Path`): The project root.

**Returns**

- `str`: The relative path.

## _domain_modules

```python
_domain_modules() -> list[str]
```

Modules whose code lives in their own folder (every module except ``core``).

**Returns**

- `list[str]`: Module names.

## import_violations

```python
import_violations(root: Path=ROOT) -> set[str]
```

Modules that import, or are handed, another module.

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `set[str]`: ``"<module> imports <other> in <file>"`` and ``"<module> holds <other> in <file>"`` entries.

## intent_ownership_violations

```python
intent_ownership_violations(manifests: dict[str, mf.Manifest]) -> set[str]
```

Intents without exactly one owner, or manifests out of step with the registry.

**Arguments**

- `manifests` (`dict[str, mf.Manifest]`): Manifests by module name.

**Returns**

- `set[str]`: One entry per problem.

## _action

```python
_action(intent: str) -> str
```

The intent name without its module prefix.

**Arguments**

- `intent` (`str`): Registry intent name.

**Returns**

- `str`: The bare action, such as ``add_goal``.

## near_duplicate_intents

```python
near_duplicate_intents(root: Path=ROOT, threshold: float=NEAR_DUP_THRESHOLD) -> set[str]
```

Pairs of intents in different modules that look like the same request.

Two signals: the same multi-word action name (``add_goal`` and ``pluto_add_goal``), or
example phrasings in ``config/nlu_examples.yaml`` whose word sets overlap by
at least *threshold* (Jaccard). Word overlap keeps the check fast and offline.

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.
- `threshold` (`float`): Similarity at or above which a pair is flagged. Defaults to ``NEAR_DUP_THRESHOLD``.

**Returns**

- `set[str]`: ``"<intent> ~ <intent>"`` entries, each pair in sorted order.

## single_writer_violations

```python
single_writer_violations(manifests: dict[str, mf.Manifest], root: Path=ROOT) -> set[str]
```

SQL writes to tables a module does not declare as its own.

**Arguments**

- `manifests` (`dict[str, mf.Manifest]`): Manifests by module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `set[str]`: ``"<module> writes <table> in <file>"`` entries.

## event_contract_violations

```python
event_contract_violations(manifests: dict[str, mf.Manifest], root: Path=ROOT) -> set[str]
```

Problems with event contracts, publishers and subscribers.

**Arguments**

- `manifests` (`dict[str, mf.Manifest]`): Manifests by module name.
- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `set[str]`: One entry per problem.

## noun_violations

```python
noun_violations(manifests: dict[str, mf.Manifest]) -> set[str]
```

Tables whose noun is missing or owned elsewhere, and nouns claimed twice.

**Arguments**

- `manifests` (`dict[str, mf.Manifest]`): Manifests by module name.

**Returns**

- `set[str]`: One entry per problem.

## intent_noun_violations

```python
intent_noun_violations(manifests: dict[str, mf.Manifest]) -> set[str]
```

Intents that act on a noun another module owns (``take_note`` in core while Mnemosyne owns notes).

The intent's action words are matched against owned nouns, two-word nouns
first. An intent that names one of its own module's nouns is fine, and so
is a read-only intent naming a noun its manifest lists under ``reads_nouns``.

**Arguments**

- `manifests` (`dict[str, mf.Manifest]`): Manifests by module name.

**Returns**

- `set[str]`: ``"<intent> (<module>) acts on <noun>, which <owner> owns"`` entries.

## alias_violations

```python
alias_violations(root: Path=ROOT) -> set[str]
```

Phrase aliases or intent renames that no longer resolve to a registered intent.

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `set[str]`: One entry per problem.

## load_renames

```python
load_renames(root: Path=ROOT) -> dict[str, str]
```

Read ``config/intent_renames.yaml`` (old intent name to new).

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, str]`: The renames; empty when the file is missing.

## run_all

```python
run_all(root: Path=ROOT, manifests: Optional[dict[str, mf.Manifest]]=None) -> dict[str, set[str]]
```

Run every boundary check.

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.
- `manifests` (`Optional[dict[str, mf.Manifest]]`): Manifests to check; read from *root* when omitted. Optional.

**Returns**

- `dict[str, set[str]]`: Violations per check name.

## load_baseline

```python
load_baseline(root: Path=ROOT) -> dict[str, set[str]]
```

Read ``config/boundary_baseline.yaml``.

**Arguments**

- `root` (`Path`): Project root. Defaults to ``ROOT``.

**Returns**

- `dict[str, set[str]]`: Known violations per check name.

## compare

```python
compare(current: dict[str, set[str]], baseline: dict[str, set[str]]) -> tuple[dict, dict]
```

Split violations into new ones and fixed ones.

**Arguments**

- `current` (`dict[str, set[str]]`): Violations found now.
- `baseline` (`dict[str, set[str]]`): Known violations.

**Returns**

- `tuple[dict, dict]`: ``(new, fixed)``: violations not in the baseline, and baseline entries no longer found.
