# scripts/hash_web_password.py

[Source](../../../scripts/hash_web_password.py) · [Index](../README.md)

scripts/hash_web_password.py - make a value for ``webui.password_hash``.

    python scripts/hash_web_password.py

Asks for a password (nothing is echoed), then prints one line to paste into
config/laptop_config.yaml under ``webui:``. The config file then holds only a
salted hash, never the password.

Whoever gets the hash can try to guess the password offline, so pick a
passphrase that is long rather than clever.

## main

```python
main() -> int
```

Ask for a password and print its hash for the config.

**Returns**

- `int`: The exit code: 0 when all went well.
