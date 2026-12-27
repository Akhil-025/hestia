# scripts/eval_intents.py

[Source](../../../scripts/eval_intents.py) · [Index](../README.md)

Confusion-matrix eval over hestia_test_prompts.md as a golden dataset.

Why parse a markdown file instead of hand-writing a fixture
-------------------------------------------------------------
`hestia_test_prompts.md` already exists, was written by hand specifically
to probe the NLU's known weak spots (it says so in its own header — "built
from god_function.md and config/nlu_prompt.txt... the exact ambiguity
traps the codebase's own comments call out"), and a chunk of it already
carries explicit ground truth in the prose: lines like

    - "List my habits" → must be `list_habits`, never `get_goals`

are annotations a human already made. Re-typing those into a second
fixture file would just create a second copy that can silently drift from
the first. So this script parses the existing file instead.

What actually has ground truth
-------------------------------
Not every line in the file does, and this script is honest about that
rather than inventing labels:

- **Section 1** ("Per-Module Sanity Checks"): every bullet under a
  `**ModuleName (...)**` header is a MODULE-level expectation — the
  query should route to that module. Entity/exact-intent correctness
  isn't checked here, just "did it land in the right god's hands."
- **Section 2** ("Boundary Cases the Devs Already Know Are Fragile"):
  lines with an explicit "→ `intent_name`" (optionally "must be
  `X`, never `Y`") are INTENT-level expectations — the exact
  intent, not just the module.
- **Everything else** (Sections 3-10: ambiguous routing, cross-module
  synthesis, negation/repair, low-confidence/refusal, security, voice-
  specific, load/consistency) is deliberately NOT scored pass/fail. The
  file's own text says so — "Phrases that plausibly belong to more than
  one god," "Test both readings" — grading those against a single
  correct answer would be fabricating ground truth the file's author
  explicitly declined to assert. Those are still run and logged, in a
  separate `manual_review` section of the report, because the actual
  classification is genuinely useful to look at by eye.

Usage
-----
    python scripts/eval_intents.py                  # full run against Ollama
    python scripts/eval_intents.py --threshold 0.75  # CI gate, non-zero exit below it
    python scripts/eval_intents.py --dataset-only    # parser smoke test, no NLU calls

CI integration: exits 1 if accuracy falls below --threshold (default 0.7)
on the scored (module + intent) cases, OR if Ollama is unreachable and
--require-ollama is passed. Without that flag, an unreachable Ollama exits
0 with a warning — see the module docstring rationale in
tests/test_eval_parser.py's companion test file for why the parser itself
(the part that never needs Ollama) is what CI actually gates on by
default, with the live-model run as an opt-in, not a hard CI requirement
for a project with no CI Ollama instance.

## _build_unprefixed_lookup

```python
_build_unprefixed_lookup() -> dict[str, str]
```

Map an intent's bare, module-prefix-stripped form back to its one
registered (prefixed) name — e.g. "rewrite_style" -> "orpheus_rewrite_style".

hestia_test_prompts.md's "→ `intent_name`" annotations were written in
the bare, conceptual form ("rewrite_style"), while
intent_registry.py's actual keys carry the module prefix
("orpheus_rewrite_style") — see CONTRIBUTING.md's checklist item 2 for
why that prefix convention exists. Without resolving one to the other
here, this script would flag a perfectly correct classification as a
failure just because the markdown and the registry write the same
intent's name two different ways.

A bare form shared by two different modules' intents (ambiguous) is
deliberately left unresolved — falling through to "no match found" is
safer than guessing which module's version a hand-written annotation
meant.

**Returns**

- `dict[str, str]`: What was collected, with ``str`` keys.

## _resolve_intent

```python
_resolve_intent(name: str) -> str
```

Resolve a bare intent name to its registered form; pass through
already-registered or unresolvable names unchanged.

**Arguments**

- `name` (`str`): Name to use.

**Returns**

- `str`: A bare intent name to its registered form.

## EvalCase

```python
class EvalCase
```

Eval case record.

## CaseResult

```python
class CaseResult
```

Case result record.

## EvalReport

```python
class EvalReport
```

Eval report record.

### EvalReport.scored

```python
scored() -> list[CaseResult]
```

The sentences that were judged by the program.

**Returns**

- `list[CaseResult]`: The sentences that were judged by the program.

### EvalReport.manual

```python
manual() -> list[CaseResult]
```

The sentences that a person has to judge.

**Returns**

- `list[CaseResult]`: The sentences that a person has to judge.

### EvalReport.accuracy

```python
accuracy() -> float
```

The share of right answers.

**Returns**

- `float`: The share of right answers.

### EvalReport.confusion

```python
confusion() -> dict[str, dict[str, int]]
```

{expected: {actual: count}} over intent-level cases only.

**Returns**

- `dict[str, dict[str, int]]`: What was collected, with ``str`` keys.

### EvalReport.format

```python
format() -> str
```

Write how many requests were understood.

**Returns**

- `str`: The formatted text.

## parse_golden_dataset

```python
parse_golden_dataset(path: str | Path=_DEFAULT_DATASET) -> list[EvalCase]
```

Parse hestia_test_prompts.md into EvalCase objects.

Deterministic and needs no network/LLM access — see
tests/test_eval_parser.py for the tests that exercise this function
directly against the real file, in CI, every run.

**Arguments**

- `path` (`str | Path`): Filesystem path to work on. Defaults to ``_DEFAULT_DATASET``.

**Returns**

- `list[EvalCase]`: The parsed golden dataset.

## run_eval

```python
run_eval(nlu, hecate, cases: list[EvalCase], active_modules: list[str]) -> EvalReport
```

Classify every case through the real NLU + Hecate and score it.

`nlu` and `hecate` are duck-typed (HestiaNLU / HecateEngine instances)
so this can be driven by a fake in tests without booting Ollama.

**Arguments**

- `nlu`: The part that understands requests.
- `hecate`: Hecate, who decides which module answers.
- `cases` (`list[EvalCase]`): The test sentences.
- `active_modules` (`list[str]`): The modules that are switched on.

**Returns**

- `EvalReport`: The group it belongs to.

## _main

```python
_main(argv: Optional[list[str]]=None) -> int
```

Test the understanding of requests from the command line.

**Arguments**

- `argv` (`Optional[list[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
