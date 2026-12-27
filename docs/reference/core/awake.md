# core/awake.py

[Source](../../../core/awake.py) · [Index](../README.md)

Keeps the computer Hestia runs on from falling asleep by itself, so your other devices can always reach it. The screen may
still switch off. Closing a laptop's lid, or an empty battery, still puts it to sleep.

## keep_awake

```python
keep_awake() -> Optional[Any]
```

Ask the system not to sleep while this process runs.

**Returns**

- `Optional[Any]`: Something to hold on to, or None when the system offers no way.
