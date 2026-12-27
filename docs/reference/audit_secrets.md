# audit_secrets.py

[Source](../../audit_secrets.py) · [Index](README.md)

Look for passwords and keys that would be published by mistake.

The script goes through the files and compares what it finds with those that were already reviewed. It
can run before each commit and stop it when something new turns up.

## fingerprint_for

```python
fingerprint_for(filepath: str, secret_type: str, line: str) -> str
```

Name a finding by file, kind and line, so that an accepted one is recognised later without
storing the secret.

**Arguments**

- `filepath` (`str`): Path of the file to work on.
- `secret_type` (`str`): What kind of secret it is.
- `line` (`str`): One line of text.

**Returns**

- `str`: A finding by file.

## is_allowed_file

```python
is_allowed_file(filename: str) -> bool
```

Return whether allowed file.

**Arguments**

- `filename` (`str`): Name of the file.

**Returns**

- `bool`: True if allowed file, otherwise False.

## is_allowlisted

```python
is_allowlisted(key: str, value: str) -> bool
```

Return whether allowlisted.

**Arguments**

- `key` (`str`): Lookup key.
- `value` (`str`): The value to work on.

**Returns**

- `bool`: True if allowlisted, otherwise False.

## shannon_entropy

```python
shannon_entropy(data: str) -> float
```

Measure how random a text is; keys and passwords score high, words low.

**Arguments**

- `data` (`str`): Input data.

**Returns**

- `float`: What was measured.

## scan_file

```python
scan_file(filepath: str) -> List[Secret]
```

Search one file for known kinds of keys and for lines with random-looking text.

**Arguments**

- `filepath` (`str`): Path of the file to work on.

**Returns**

- `List[Secret]`: The entries, each a ``Secret``.

## scan_directory

```python
scan_directory(root: str) -> List[Secret]
```

Search every file below a folder.

**Arguments**

- `root` (`str`): Root directory to start from.

**Returns**

- `List[Secret]`: The entries, each a ``Secret``.

## in_scan_scope

```python
in_scan_scope(path: str) -> bool
```

Whether the whole-repo scan would have looked at this file.

Per-file mode follows the same scope, so pre-commit and CI agree: tests/
(full of deliberate fake secrets) and root docs are not scanned.

**Arguments**

- `path` (`str`): Filesystem path to work on.

**Returns**

- `bool`: True if the whole-repo scan would have looked at this file, otherwise False.

## scan_paths

```python
scan_paths(paths: Iterable[str]) -> List[Secret]
```

Scan just these files (what pre-commit passes: the staged files).

**Arguments**

- `paths` (`Iterable[str]`): The files.

**Returns**

- `List[Secret]`: The entries, each a ``Secret``.

## scan_repo

```python
scan_repo() -> List[Secret]
```

Search the usual code, config and data folders of Hestia.

**Returns**

- `List[Secret]`: The entries, each a ``Secret``.

## load_baseline

```python
load_baseline(path: Optional[str]) -> Set[str]
```

Fingerprints of findings already reviewed and accepted.

**Arguments**

- `path` (`Optional[str]`): Filesystem path to work on.

**Returns**

- `Set[str]`: Fingerprints of findings already reviewed and accepted.

## write_baseline

```python
write_baseline(path: str, secrets: List[Secret]) -> None
```

Save the present findings as accepted, so that only new ones are reported from now on.

**Arguments**

- `path` (`str`): Filesystem path to work on.
- `secrets` (`List[Secret]`): The secrets that were found.

## blocking

```python
blocking(secrets: List[Secret], fail_on: str, baseline: Set[str]) -> List[Secret]
```

Findings at or above ``fail_on`` that the baseline has not accepted.

**Arguments**

- `secrets` (`List[Secret]`): The secrets that were found.
- `fail_on` (`str`): How serious a find must be to stop the commit.
- `baseline` (`Set[str]`): Secrets that were already known at the last check.

**Returns**

- `List[Secret]`: Findings at or above ``fail_on`` that the baseline has not accepted.

## build_parser

```python
build_parser() -> argparse.ArgumentParser
```

Describe the options of the command line.

**Returns**

- `argparse.ArgumentParser`: The options of the command line.

## main

```python
main(argv: Optional[List[str]]=None) -> int
```

Run the scan from the command line and end with 1 when something was found.

**Arguments**

- `argv` (`Optional[List[str]]`): Command-line arguments (defaults to ``sys.argv``).

**Returns**

- `int`: The exit code: 0 when all went well.
