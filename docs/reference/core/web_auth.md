# core/web_auth.py

[Source](../../../core/web_auth.py) · [Index](../README.md)

core/web_auth.py - password login for the web UI.

The web UI already had an optional shared API key (``X-API-Key``). That is
fine for scripts but awkward for a person: the key sits in session storage and
nothing signs you out. This adds the thing HEARTH.txt asked for - a password,
a login page and a signed session cookie - and leaves the API key working
alongside it for scripts.

Pieces
------
``PasswordAuth``   checks a password (hashed, or plain from the environment)
                   and throttles repeated wrong guesses per client address.
``resolve_secret_key``  where the cookie-signing key comes from.
``safe_next``      keeps "?next=" from becoming an open redirect.

Nothing here knows about Flask; ``web_ui.py`` does the cookie handling.

Setting a password
------------------
Preferred: ``python scripts/hash_web_password.py`` prints a hash to paste into
``webui.password_hash`` in laptop_config.yaml (the file never holds the
password itself). Also accepted: the ``HESTIA_WEB_PASSWORD`` environment
variable, or ``webui.password`` (plain text in a file that is easy to commit
by accident - it works, and logs a warning).

## PasswordAuth

```python
class PasswordAuth
```

Password auth.

### PasswordAuth.__init__

```python
__init__(password: Optional[str]=None, password_hash: Optional[str]=None, *, max_failures: int=5, lockout_seconds: float=60.0, clock=time.monotonic) -> None
```

Initialise the ``PasswordAuth``.

**Arguments**

- `password` (`Optional[str]`): The password. Optional.
- `password_hash` (`Optional[str]`): The password's hash. Optional.
- `max_failures` (`int`): Maximum failures. Defaults to ``5``.
- `lockout_seconds` (`float`): How long nobody can sign in after too many wrong passwords.
  Defaults to ``60.0``.
- `clock`: Clock function returning the current time. Defaults to ``time.monotonic``.

### PasswordAuth.enabled

```python
enabled() -> bool
```

Whether a password is set.

**Returns**

- `bool`: True if a password is set, otherwise False.

### PasswordAuth.verify

```python
verify(candidate: str) -> bool
```

True if *candidate* is the password. Constant-time for plain text.

**Arguments**

- `candidate` (`str`): The password that was entered.

**Returns**

- `bool`: True if *candidate* is the password, otherwise False.

### PasswordAuth.locked_for

```python
locked_for(ip: str) -> int
```

Seconds left on *ip*'s lockout (0 = not locked).

**Arguments**

- `ip` (`str`): The address of the device that asks.

**Returns**

- `int`: Seconds left on *ip*'s lockout (0 = not locked).

### PasswordAuth.record_failure

```python
record_failure(ip: str) -> int
```

Count a wrong password. Returns lockout seconds (0 = none yet).

**Arguments**

- `ip` (`str`): The address of the device that asks.

**Returns**

- `int`: How many a wrong password.

### PasswordAuth.record_success

```python
record_success(ip: str) -> None
```

Forget the failed attempts of an address after a right password.

**Arguments**

- `ip` (`str`): The address of the device that asks.

## resolve_secret_key

```python
resolve_secret_key(configured: Optional[str], key_file: Optional[str]) -> str
```

The key that signs session cookies.

Order: an explicit setting (``webui.secret_key`` / ``HESTIA_WEB_SECRET``),
then a key generated once and kept in *key_file* (so a restart does not
sign everyone out), then a throwaway in-memory key if the file cannot be
written. A throwaway key only means logging in again after a restart.

**Arguments**

- `configured` (`Optional[str]`): The key from the settings, if one is set.
- `key_file` (`Optional[str]`): Path of the key.

**Returns**

- `str`: The key that signs session cookies.

## safe_next

```python
safe_next(target: Optional[str], default: str='/') -> str
```

A post-login redirect target that stays on this site.

Only a plain path is allowed. ``//evil.example``, ``https://evil.example``
and ``/\evil.example`` (browsers treat the backslash as a slash) fall back
to *default*.

**Arguments**

- `target` (`Optional[str]`): The target to act on.
- `default` (`str`): ``//evil.example``, ``https://evil.example`` and ``/\evil.example`` (browsers treat the
  backslash as a slash) fall back to *default*.

**Returns**

- `str`: A post-login redirect target that stays on this site.
