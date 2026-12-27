# core/hot_reload.py

[Source](../../../core/hot_reload.py) · [Index](../README.md)

File-change watching: tune `config/nlu_prompt.txt` (and
detect changes to `config/laptop_config.yaml`) without a full restart.

Design
------
mtime polling on a daemon thread, not inotify/watchdog. Hestia is a
single-user personal assistant checking two small text files; a filesystem
event library is a dependency and a platform-support surface (inotify is
Linux-only) for a problem a 3-second poll solves with zero new
dependencies and identical practical latency for a human hand-editing a
file in an editor.

Scope, honestly stated
-----------------------
- `config/nlu_prompt.txt`: fully hot-reloaded. `HestiaNLU.reload_prompt()`
  re-reads the file, rebuilds the JSON schema sent to Ollama, re-runs the
  registry drift check, and invalidates the classification cache (a cached
  answer classified under the OLD prompt must not survive a prompt
  change). This is the safe half — the prompt is pure input to a
  stateless call, so reloading it has no ordering dependencies on
  anything else in the process.

- `config/laptop_config.yaml`: NOT fully hot-applied, and this file does
  not pretend otherwise. Most keys there (`database.path`, `ollama.host`,
  every module's own config block) are read exactly once, at construction
  time, by code scattered across `HestiaBuilder`'s dozen `build_*`
  methods — reapplying a change to `ollama.port` after the fact would mean
  tearing down and rebuilding live Ollama connections, in-flight module
  state, and the orchestrator's registration, which is a much bigger
  change than "tune a prompt" and is legitimately out of scope for a
  hot-reload feature. What IS implemented: the change is detected,
  re-validated with `core.config_validation` exactly as it would be at
  startup, and logged with a diff of which top-level sections changed —
  so at minimum you find out immediately that a restart is needed, and
  whether the edit you just made would even pass validation, instead of
  only discovering either on the next restart.

## FileWatcher

```python
class FileWatcher
```

Polls one file's mtime on a daemon thread and calls *on_change* when
it changes.

`on_change` receives no arguments and is called on the watcher thread,
not the caller's — it must be safe to call from a background thread
(both `HestiaNLU.reload_prompt` and the config-diff logger used here
are). Any exception it raises is caught and logged: a broken reload
handler must silence itself, not silence the entire watcher.

### FileWatcher.__init__

```python
__init__(path: str | Path, on_change: Callable[[], None], poll_seconds: float=_DEFAULT_POLL_SECONDS) -> None
```

Initialise the ``FileWatcher``.

**Arguments**

- `path` (`str | Path`): Filesystem path to work on.
- `on_change` (`Callable[[], None]`): Polls one file's mtime on a daemon thread and calls *on_change*
  when it changes.
- `poll_seconds` (`float`): How many seconds between two looks at the file. Defaults to
  ``_DEFAULT_POLL_SECONDS``.

### FileWatcher._current_mtime

```python
_current_mtime() -> Optional[float]
```

Read when the watched file last changed.

**Returns**

- `Optional[float]`: When the watched file last changed. None if ``OSError`` is caught.

### FileWatcher.start

```python
start() -> None
```

Idempotent: calling start() on an already-running watcher is a no-op.

### FileWatcher.stop

```python
stop(timeout: float=2.0) -> None
```

Stop watching the file.

**Arguments**

- `timeout` (`float`): Timeout in seconds. Defaults to ``2.0``.

### FileWatcher._run

```python
_run() -> None
```

Look at the file again and again until told to stop.

### FileWatcher.check_once

```python
check_once() -> bool
```

Check the file once, synchronously, firing `on_change` if it
changed since the last check. Returns whether it fired.

Exposed publicly (not just via the polling loop) so tests can
drive the watcher deterministically instead of racing a real
background thread against a sleep.

**Returns**

- `bool`: True for yes, False for no.
