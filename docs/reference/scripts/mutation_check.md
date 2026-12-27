# scripts/mutation_check.py

[Source](../../../scripts/mutation_check.py) · [Index](../README.md)

A small mutation tester for Hestia's critical logic.

A test that passes proves little if it would *still* pass after the code it
covers was broken. This script breaks the code on purpose, one change at a
time ("a mutant"): flip a comparison, swap and/or, drop a `not`, nudge a
number, make a function return None. Then it runs the tests. A mutant the
tests catch is *killed*; one that slips through is a *survivor*, and each
survivor names a line your tests don't actually pin down.

    python scripts/mutation_check.py modules/hecate/engine.py \
        --tests tests/test_hecate.py tests/test_registry_contract.py \
                tests/test_hecate_routing_tiers.py
    python scripts/mutation_check.py core/intent_aliases.py --tests tests/test_intent_aliases.py --max 40
    python scripts/mutation_check.py FILE --list          # show the mutants, run nothing

Options: ``--max N`` (random sample of N mutants, ``--seed`` fixes it),
``--min-score 0.8`` (exit 1 below that kill rate), ``--runner CMD`` (default
``python -m pytest -x -q``; the test files are appended).

Each mutant's cached bytecode is deleted before its test run (see
``drop_bytecode``) so the tests really execute the mutated source.

Safety: the file is changed *in place* while mutants run. The original is first
copied to ``<file>.mutbak`` and restored in a ``finally`` block, and if a
previous run was killed mid-way the leftover backup is restored before
anything else happens. Don't edit the file while this runs, and run it on a
clean git tree so ``git diff`` stays a second safety net. Mutants are written
with ``ast.unparse``, so comments and layout are lost while a mutant is live;
the original text is what gets restored.

Not every survivor is a gap: some mutants are equivalent (a changed number in a
log message, a swapped comparison that can't change behaviour). Read the list
rather than chasing 100%. Mark a line ``# pragma: no mutate`` to exclude it.
Docstrings, logging calls and ``__repr__``/``__str__`` bodies are skipped
automatically. Timeouts count as killed, since an infinite loop is a change a
test run would notice.

## Mutant

```python
class Mutant
```

Mutant record.

## _skipped_lines

```python
_skipped_lines(tree: ast.AST, source: str) -> set[int]
```

Lines never mutated: docstrings, logging/print calls, __repr__, pragmas.

**Arguments**

- `tree` (`ast.AST`): The source, already taken apart.
- `source` (`str`): Where the data came from.

**Returns**

- `set[int]`: Lines never mutated: docstrings, logging/print calls, __repr__, pragmas.

## _Mutator

```python
class _Mutator(ast.NodeTransformer)
```

Walks the tree in a fixed order. With ``target=None`` it only counts
candidates; with a target index it applies exactly that one change.

### _Mutator.__init__

```python
__init__(skip: set[int], target: Optional[int]=None) -> None
```

Initialise the ``_Mutator``.

**Arguments**

- `skip` (`set[int]`): Whether to skip.
- `target` (`Optional[int]`): The target to act on. Optional.

### _Mutator._hit

```python
_hit(node: ast.AST, description: str) -> bool
```

Count a possible fault, and say whether it is the one to make now.

**Arguments**

- `node` (`ast.AST`): Graph or syntax-tree node.
- `description` (`str`): What it is about.

**Returns**

- `bool`: True for yes, False for no.

### _Mutator.visit_Compare

```python
visit_Compare(node: ast.Compare)
```

Swap a comparison.

**Arguments**

- `node` (`ast.Compare`): Graph or syntax-tree node.

**Returns**

- The changed part of the source.

### _Mutator.visit_BoolOp

```python
visit_BoolOp(node: ast.BoolOp)
```

Visit bool op.

**Arguments**

- `node` (`ast.BoolOp`): Graph or syntax-tree node.

**Returns**

- What came out of it.

### _Mutator.visit_UnaryOp

```python
visit_UnaryOp(node: ast.UnaryOp)
```

Visit unary op.

**Arguments**

- `node` (`ast.UnaryOp`): Graph or syntax-tree node.

**Returns**

- What came out of it.

### _Mutator.visit_BinOp

```python
visit_BinOp(node: ast.BinOp)
```

Visit bin op.

**Arguments**

- `node` (`ast.BinOp`): Graph or syntax-tree node.

**Returns**

- What came out of it.

### _Mutator.visit_Constant

```python
visit_Constant(node: ast.Constant)
```

Change a number, or turn a yes into a no.

**Arguments**

- `node` (`ast.Constant`): Graph or syntax-tree node.

**Returns**

- The changed part of the source.

### _Mutator.visit_If

```python
visit_If(node: ast.If)
```

Turn a condition round.

**Arguments**

- `node` (`ast.If`): Graph or syntax-tree node.

**Returns**

- The changed part of the source.

### _Mutator.visit_Return

```python
visit_Return(node: ast.Return)
```

Return nothing instead of a result.

**Arguments**

- `node` (`ast.Return`): Graph or syntax-tree node.

**Returns**

- Nothing instead of a result.

## list_mutants

```python
list_mutants(source: str) -> list[Mutant]
```

List the small faults that could be put into a file.

**Arguments**

- `source` (`str`): Where the data came from.

**Returns**

- `list[Mutant]`: The small faults that could be put into a file.

## apply_mutant

```python
apply_mutant(source: str, index: int) -> str
```

Source with exactly mutant *index* applied. Raises ``IndexError`` if
there is no such mutant, ``SyntaxError`` if the result doesn't parse.

**Arguments**

- `source` (`str`): Where the data came from.
- `index` (`int`): Its number in the list.

**Returns**

- `str`: Source with exactly mutant *index* applied.

**Raises**

- `IndexError`: If ``index >= m.count``.

## recover_backup

```python
recover_backup(path: str) -> bool
```

Restore *path* from a leftover backup (a previous run was killed).

**Arguments**

- `path` (`str`): Where the file is.

**Returns**

- `bool`: True if that was done, otherwise False.

## drop_bytecode

```python
drop_bytecode(path: str) -> None
```

Delete *path*'s cached bytecode.

Python trusts a ``.pyc`` whose recorded mtime (whole seconds) and size match
the source. Mutants are written within the same second, and many have the
same size as the file they replace (``1.0`` -> ``2.0``), so without this a
run can silently execute the *previous* mutant or the original: false kills
and false survivors alike.

**Arguments**

- `path` (`str`): Delete *path*'s cached bytecode.

## subprocess_runner

```python
subprocess_runner(command: list[str], tests: list[str], timeout: float) -> Callable[[], bool]
```

A callable returning True when the tests PASS (the mutant survived).

**Arguments**

- `command` (`list[str]`): The program that runs the tests.
- `tests` (`list[str]`): The test files to run.
- `timeout` (`float`): Timeout in seconds.

**Returns**

- `Callable[[], bool]`: A callable returning True when the tests PASS (the mutant survived).

## Result

```python
class Result
```

Result record.

### Result.score

```python
score() -> float
```

The share of faults that the tests noticed.

**Returns**

- `float`: The share of faults that the tests noticed.

## run_mutants

```python
run_mutants(path: str, runner: Callable[[], bool], *, max_mutants: Optional[int]=None, seed: int=0, progress: Callable[[str], None]=lambda s: None) -> Result
```

Mutate *path* one change at a time, calling ``runner()`` after each.

``runner()`` must return True when the test suite passes. The unmutated
file is checked first: if its tests already fail there is nothing to
measure and ``baseline_ok`` is False. The file is always restored.

**Arguments**

- `path` (`str`): Where the file is.
- `runner` (`Callable[[], bool]`): Runs the tests; True when they pass.
- `max_mutants` (`Optional[int]`): Maximum mutants. Optional.
- `seed` (`int`): Random seed. Defaults to ``0``.
- `progress` (`Callable[[str], None]`): Is told how far it is. Defaults to ``lambda s: None``.

**Returns**

- `Result`: The ``Result``.

## format_result

```python
format_result(path: str, r: Result) -> str
```

Write which faults the tests didn't notice.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `r` (`Result`): The result.

**Returns**

- `str`: The formatted result.

## main

```python
main(argv: Optional[list[str]]=None) -> int
```

Put small faults into a file one by one, and see whether the tests notice.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
