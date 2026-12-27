# core/heartbeat.py

[Source](../../../core/heartbeat.py) · [Index](../README.md)

The regular work that happens without being asked.

Once in a while the heartbeat looks after reminders, the morning summary, copies of the databases,
training and everything that modules planned. A task that fails is logged and doesn't stop the others.
``HEARTBEAT.md`` describes the tasks.

## HestiaHeartbeat

```python
class HestiaHeartbeat
```

Hestia heartbeat.

### HestiaHeartbeat.__init__

```python
__init__(interval: int=1800, mnemosyne=None, diagnostics=None, apollo=None, maintenance=None, artemis=None, prometheus=None, pluto=None, classifier=None, jobs_only=False, hermes=None, backup=None, metrics_dir=None, logs_dir=None, log_retention_days=30)
```

Initialise the ``HestiaHeartbeat``.

**Arguments**

- `interval` (`int`): How many seconds between two looks. Defaults to ``1800``.
- `mnemosyne`: The Mnemosyne memory engine. Optional.
- `diagnostics`: Keeps the figures for the status page. Optional.
- `apollo`: The Apollo health engine. Optional.
- `maintenance`: Looks after the databases. Optional.
- `artemis`: The Artemis habit engine. Optional.
- `prometheus`: The Prometheus web engine. Optional.
- `pluto`: The Pluto finance engine. Optional.
- `classifier`: The fast classifier. Optional.
- `jobs_only` (`bool`): Whether to do only the regular jobs and leave reminders alone.
  Defaults to ``False``.
- `hermes`: The Hermes email and calendar engine. Optional.
- `backup`: Makes the nightly copies. Optional.
- `metrics_dir`: Path of the metrics folder. Optional.
- `logs_dir`: Path of the logs folder. Optional.
- `log_retention_days` (`int`): How many days the logs are kept. Defaults to ``30``.

### HestiaHeartbeat.start

```python
start() -> None
```

Begin the regular work in the background.

### HestiaHeartbeat.stop

```python
stop() -> None
```

End the regular work.

### HestiaHeartbeat._tick

```python
_tick() -> None
```

Do the regular work, wait, and do it again.

### HestiaHeartbeat._run_heartbeat

```python
_run_heartbeat() -> None
```

Do everything that is due: reminders, upkeep, the modules' own jobs and the tasks in ``HEARTBEAT.md``.

### HestiaHeartbeat._maybe_run_artemis_checkins

```python
_maybe_run_artemis_checkins() -> None
```

Tell you about habits you are about to miss, if Artemis thinks one is worth a word.

### HestiaHeartbeat._maybe_run_pluto_budget_alerts

```python
_maybe_run_pluto_budget_alerts() -> None
```

Speak a budget alert when a category newly crosses 80% or its limit.

PlutoEngine remembers what it has already announced (per month and
category) and holds alerts during its quiet hours, so this is safe on every tick.

### HestiaHeartbeat._maybe_run_pluto_bill_alerts

```python
_maybe_run_pluto_bill_alerts() -> None
```

Speak a reminder for saved bills due within 3 days or overdue.

PlutoEngine remembers what it has said (once per bill and month's cycle) and holds reminders
during its quiet hours, so this is safe on every tick.

### HestiaHeartbeat._maybe_run_pluto_goal_alerts

```python
_maybe_run_pluto_goal_alerts() -> None
```

Speak a savings-goal nudge: due soon, overdue, or well behind schedule.

PlutoEngine remembers what it has said (once per goal and case, behind-schedule at most monthly)
and holds nudges during its quiet hours, so this is safe on every tick.

### HestiaHeartbeat._maybe_run_pluto_price_alerts

```python
_maybe_run_pluto_price_alerts() -> None
```

Speak a price-move or headline alert for held/watched stocks.

Opt-in and self-throttled inside PlutoEngine (about every 30 minutes,
quiet hours respected), so this is safe on every tick.

### HestiaHeartbeat._maybe_run_pluto_risk_alerts

```python
_maybe_run_pluto_risk_alerts() -> None
```

Speak a portfolio risk-limit breach (single holding, asset class, crypto, liquidity) once a day.

Self-throttled and quiet-hours aware inside Pluto's RiskManager, and network-free, so safe on every tick.

### HestiaHeartbeat._maybe_run_hermes_digest

```python
_maybe_run_hermes_digest() -> None
```

Speak the morning email digest once a day.

HermesEngine keeps the schedule (digest_time, once per day, a window
so a late laptop start doesn't read a "morning" digest at night), so
this is safe to call on every tick. Off unless hermes.digest_time is set.

### HestiaHeartbeat._maybe_run_prometheus_checks

```python
_maybe_run_prometheus_checks() -> None
```

Re-check watched web pages and speak any alerts.

Each watch has its own interval and PrometheusEngine decides what is
due, so this is safe to call on every tick. Alerts raised in the
engine's quiet hours are held there and come out on a later tick.

### HestiaHeartbeat._maybe_run_apollo_checkins

```python
_maybe_run_apollo_checkins() -> None
```

Tell you what Apollo noticed about sleep, water or mood.

### HestiaHeartbeat._maybe_run_mnemosyne_jobs

```python
_maybe_run_mnemosyne_jobs() -> None
```

Episode clustering, Obsidian sync, paper check.

The cadence of each job (hourly / 30 min / daily) lives in
MnemosyneEngine.run_background_jobs, so this is safe to call on
every tick. A heartbeat built with a bare mock (as in the existing
tests) or an older engine without the method simply skips it.

### HestiaHeartbeat._maybe_run_module_jobs

```python
_maybe_run_module_jobs() -> None
```

Run ``run_background_jobs()`` on every module listed in ``background_modules``.

Each module keeps its own cadence (Athena checks papers once a day), so
this is safe on every tick. A failing module is logged and the others
still run.

### HestiaHeartbeat._maybe_run_db_backup

```python
_maybe_run_db_backup() -> None
```

Once a day (from the configured hour on), snapshot and verify every SQLite database, and prune old snapshots.

DBBackup remembers whether today's run completed, so this is safe on every tick and catches up after the machine
was asleep overnight. A database that was busy is retried on the next tick. A failure is logged and spoken once.

### HestiaHeartbeat._maybe_log_metrics

```python
_maybe_log_metrics(every_seconds: float=3600.0) -> None
```

At most once an hour, one INFO line with per-module call counts, errors and latency (core/metrics.py), plus a
WARNING for each module that fails often, is slow or keeps being skipped by its circuit breaker. Silent when no
module has been called. Never raises: this is bookkeeping, not a feature.

**Arguments**

- `every_seconds` (`float`): How many seconds must lie between two notes. Defaults to
  ``3600.0``.

### HestiaHeartbeat._maybe_prune_logs

```python
_maybe_prune_logs() -> None
```

Once a day, delete log files older than log_retention_days (the newest few of each kind are always kept).
Never raises.

### HestiaHeartbeat._maybe_run_self_check

```python
_maybe_run_self_check() -> None
```

Daily self-check (core/self_check.py) in the 0-5am off-peak window, after DB maintenance. Silent:
findings it couldn't fix appear in the Hestia inbox.

### HestiaHeartbeat._maybe_run_db_maintenance

```python
_maybe_run_db_maintenance() -> None
```

SQLite housekeeping in the 0-5am off-peak window.

Runs at most once per day here (DBMaintenance additionally limits
each database to once a week). If a database was busy the day is not
marked done, so the next tick inside the window retries.

### HestiaHeartbeat._evaluate_task

```python
_evaluate_task(task: str) -> None
```

Do one line of ``HEARTBEAT.md`` when its time has come.

**Arguments**

- `task` (`str`): The name of the job.

### HestiaHeartbeat._morning_brief

```python
_morning_brief() -> None
```

Greet you with the day, the weather, the agenda and what is due.

### HestiaHeartbeat._maybe_run_low_confidence_review

```python
_maybe_run_low_confidence_review() -> None
```

Run the nightly low-confidence review once per calendar day,
during the same off-peak window as the nightly
summary above (0-5am) so it doesn't compete with active daytime
use for whatever's making the classification calls.

Mirrors `_last_brief_date`'s date-tracking exactly: an in-memory
"have I already run today" flag, not a HEARTBEAT.md checkbox —
see the note above `_run_heartbeat` for why tasks track their own
firing state instead of the file being rewritten.

### HestiaHeartbeat._maybe_retrain_classifier

```python
_maybe_retrain_classifier() -> None
```

Retrain the intent classifier at most once every 7 days, off-peak.
Skipped quietly when there is no classifier or too
little new data; a failed run leaves the previous model serving.

### HestiaHeartbeat._maybe_run_weekly_accuracy_review

```python
_maybe_run_weekly_accuracy_review() -> None
```

Run the per-intent accuracy review once every 7 days,
in the same off-peak window as the other nightly jobs.

Unlike `_last_brief_date`/`_last_review_date`'s "already ran
today" check, this tracks a 7-day gap rather than a calendar day —
a weekly job that instead fired once per calendar week would run
twice in quick succession across a week boundary (Sunday night,
then Monday morning) and then not again for six days, which is a
worse cadence than a straightforward rolling week.
