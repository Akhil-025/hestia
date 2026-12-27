# scripts/rotate_secrets.py

[Source](../../../scripts/rotate_secrets.py) · [Index](../README.md)

Secrets rotation checklist with expiry warnings.

    python scripts/rotate_secrets.py                  # status table (same as `status`)
    python scripts/rotate_secrets.py status --strict  # exit 1 if anything is due/overdue
    python scripts/rotate_secrets.py checklist telegram   # how to rotate one secret
    python scripts/rotate_secrets.py record telegram      # "I rotated it today"
    python scripts/rotate_secrets.py record telegram --date 2026-09-01
    python scripts/rotate_secrets.py make-data-key        # new key (printed once)
    python scripts/rotate_secrets.py reencrypt            # encrypt old rows / move to the newest key

It only ever shows whether a secret is *set* and how old it is. Values are never
printed. Rotation dates live in data/secrets_rotation.json (data/ is gitignored).
Nothing here changes a secret for you; each checklist says where to rotate it.

Ages count from the date you ran `record`. A secret that is set but has no
recorded date is reported as "unknown age" and counts as due, because "never
rotated since I set it up" is exactly what this script exists to surface.

## SecretSpec

```python
class SecretSpec
```

Secret spec record.

## load_state

```python
load_state(path: Path=STATE_PATH) -> Dict[str, str]
```

Read when each key was last changed.

**Arguments**

- `path` (`Path`): Filesystem path to work on. Defaults to ``STATE_PATH``.

**Returns**

- `Dict[str, str]`: When each key was last changed.

## save_state

```python
save_state(state: Dict[str, str], path: Path=STATE_PATH) -> None
```

Save when each key was last changed.

**Arguments**

- `state` (`Dict[str, str]`): Current state.
- `path` (`Path`): Filesystem path to work on. Defaults to ``STATE_PATH``.

## _load_dotenv_into

```python
_load_dotenv_into(env: Dict[str, str], path: Path) -> Dict[str, str]
```

Merge simple KEY=VALUE lines of a .env file under the real environment.

**Arguments**

- `env` (`Dict[str, str]`): The environment variables; the real ones when left out.
- `path` (`Path`): Filesystem path to work on.

**Returns**

- `Dict[str, str]`: What was collected, with ``str`` keys.

## Row

```python
class Row
```

Row record.

## _parse_date

```python
_parse_date(text: str) -> Optional[date]
```

Read a date; None when it isn't one.

**Arguments**

- `text` (`str`): The text to work on.

**Returns**

- `Optional[date]`: The parsed date.

## evaluate

```python
evaluate(env: Dict[str, str], state: Dict[str, str], today: date, specs: List[SecretSpec]=SECRETS) -> List[Row]
```

Work out which keys should be changed.

**Arguments**

- `env` (`Dict[str, str]`): The environment variables; the real ones when left out.
- `state` (`Dict[str, str]`): Current state.
- `today` (`date`): Today's date (injectable for tests).
- `specs` (`List[SecretSpec]`): The keys to look after. Defaults to ``SECRETS``.

**Returns**

- `List[Row]`: Which keys should be changed.

## google_token_row

```python
google_token_row(path: Path, now: datetime) -> Optional[Row]
```

Google OAuth token: a refresh token that is missing or an access-token expiry far in the past.

**Arguments**

- `path` (`Path`): Filesystem path to work on.
- `now` (`datetime`): Current time (injectable for tests).

**Returns**

- `Optional[Row]`: Google OAuth token: a refresh token that is missing or an access-token expiry
  far in the past. None if ``not path.is_file()``.

## render

```python
render(rows: List[Row]) -> str
```

Write the state of the keys as a table.

**Arguments**

- `rows` (`List[Row]`): Database rows.

**Returns**

- `str`: The state of the keys as a table.

## cmd_status

```python
cmd_status(args, env, today, state) -> int
```

Show which keys should be changed.

**Arguments**

- `args`: Parsed command-line arguments.
- `env`: The environment variables; the real ones when left out.
- `today`: Today's date (injectable for tests).
- `state`: Current state.

**Returns**

- `int`: Which keys should be changed.

## cmd_checklist

```python
cmd_checklist(args, **_) -> int
```

Show how to change one key.

**Arguments**

- `args`: Parsed command-line arguments.
- `**_`: Anything else; not used.

**Returns**

- `int`: How to change one key.

## cmd_record

```python
cmd_record(args, today, state, state_path, **_) -> int
```

Note that a key was changed.

**Arguments**

- `args`: Parsed command-line arguments.
- `today`: Today's date (injectable for tests).
- `state`: Current state.
- `state_path`: The file that remembers the last run.
- `**_`: Anything else; not used.

**Returns**

- `int`: The exit code: 0 when all went well.

## cmd_make_data_key

```python
cmd_make_data_key(**_) -> int
```

Make a new key for encrypting the data.

**Arguments**

- `**_`: Anything else; not used.

**Returns**

- `int`: A new key for encrypting the data.

## cmd_reencrypt

```python
cmd_reencrypt(args, env, **_) -> int
```

Encrypt existing plain rows, or move old-key rows to the primary key.

**Arguments**

- `args`: Parsed command-line arguments.
- `env`: The environment variables; the real ones when left out.
- `**_`: Anything else; not used.

**Returns**

- `int`: The exit code: 0 when all went well.

## build_parser

```python
build_parser() -> argparse.ArgumentParser
```

Describe the options of the command line.

**Returns**

- `argparse.ArgumentParser`: The options of the command line.

## main

```python
main(argv: Optional[List[str]]=None, today: Optional[date]=None) -> int
```

Look after keys and passwords, from the command line.

**Arguments**

- `argv` (`Optional[List[str]]`): Command-line arguments (defaults to ``sys.argv``).
- `today` (`Optional[date]`): Today's date (injectable for tests). Optional.

**Returns**

- `int`: The exit code: 0 when all went well.
