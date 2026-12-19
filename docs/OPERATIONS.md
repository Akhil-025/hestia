# Operating Hestia

Everything here is about keeping an installation healthy and keeping the code safe to change. Nothing in it changes what Hestia does for you.

## Undo, the Hestia inbox, focus mode, daily score

- "undo that" puts back what the last destructive action (delete notes, forget a fact, remove a habit, goal, bill,
  face data...) removed, for 30 minutes (`undo.window_minutes`); "what can I undo" lists them. Only the removed rows
  come back; anything written since is kept.
- "what needs my attention": reminders, bills, streaks at risk, reviews due, changed pages and held alerts, from
  every module. "mark everything as seen" clears it. Stored in `data/inbox.db`.
- "focus mode for 2 hours" / "deep work mode": alerts are held (reminders still come through unless
  `focus.allow_reminders: false`).
- "what's my score today": habits, water and spending for today, with the parts shown.

## Plans, autonomy, alerts and rules

- "what plans are waiting for me" lists proposals (from modules, Pluto's autopilot, rules) and plans paused at a
  step that needs a yes; "approve plan 3f2a", "show plan 3f2a", "cancel plan 3f2a", "undo the plan you just ran".
  Plans live in `data/hecate/plans.db` and survive a restart.
- "what can you do without asking me" shows each action's level and the trust it has earned; "you can log water
  without asking" raises one (never above "confirm" for sending, paying, deleting or external calls); "ask me
  before logging water" puts it back. Stored in `data/hecate/autonomy.json`.
- "what needs my attention most" ranks what modules raised; "stop reading out price alerts" / "read out price
  alerts again". At most `attention.max_spoken_per_hour` are spoken; urgent ones always are. State is in
  `data/attention.json`.
- "when I finish a focus session, log a glass of water", "list my rules", "delete rule 2". Rules are in
  `data/event_rules.json`; a rule fires at most once a minute and never on events its own action raised.
- A focus session from Artemis turns do-not-disturb on for its length (`focus.hold_notifications: false` to stop).
- Moved data is copied once on start: reminders, holidays and places from Mnemosyne to Chronos, paper topics to
  Athena, goals from Mnemosyne to Artemis, Pluto's decision journal to Ares. The old tables stay untouched.

## What does Hestia keep about me? (`core/data_inventory.py`)

    python -m core.data_inventory          # by module: databases, tables, row counts, dates covered, sizes
    python -m core.data_inventory --json

Or ask "what data do you store about me". Counts and dates only, never contents.

## Export everything, checkpoints and restore (`core/data_export.py`)

    python -m core.data_export export                     # data/exports/hestia_export_<time>.zip
    python -m core.data_export checkpoint "before X"      # labelled; never pruned automatically
    python -m core.data_export verify <archive.zip>       # checksums + SQLite integrity of every database
    python -m core.data_export restore <archive.zip> --yes   # stop Hestia first; current data is exported first
    python -m core.data_export prune --keep 5

Secrets are never exported. Stop Hestia before exporting if you need the ChromaDB index files to be exactly
consistent; the SQLite databases are always consistent snapshots.

## Logs

`HESTIA_LOG_FORMAT=json` gives one JSON object per line; `HESTIA_LOG_FILE=logs/hestia.log` adds a rotating file
(`HESTIA_LOG_MAX_MB`, `HESTIA_LOG_BACKUPS`). Old files in `logs/` are deleted daily after `logging.retention_days`
(default 30; the newest three of each kind are kept). By hand: `python -m core.log_setup prune --days 30 --dry-run`.

When one module fails 3 times in 10 minutes you get a single alert (spoken, and on Telegram if it is on), then
nothing more about that module for an hour; tune or disable under `metrics.alerts`.

## Is it healthy? (`core/status.py`)

    python -m core.status                 # every check, with a quick Ollama probe
    python -m core.status --no-network    # skip the probe
    python -m core.status --deep          # also a full integrity check of every database
    python -m core.status --json

Ask Hestia "run a system health check" (the `system_health` intent), or poll `GET /health/status` (states and short details only;
no paths, database names or secrets). It reports what quietly stops working: backups that stopped, a full disk, missing libraries,
tax figures past their review date, an oversized NLU prompt, a module that fails often or is slow.

## Backups (`core/db_backup.py`)

The databases under `data/` are the only copy of your expenses, goals, bills and memories.

* A verified snapshot of every `*.db` is taken once a day, from `backup.start_hour` (default 02:00) on, and catches up if the laptop was asleep.
  Snapshots live in `data/backups/<database>/`, are integrity-checked before they are kept, and the newest `backup.keep` (default 7) are retained.
* They are SQLite online-backup snapshots, so they are consistent even while Hestia is writing.
* A failed backup is logged and spoken once; a database that was busy is retried on the next tick.

        python -m core.db_backup run
        python -m core.db_backup list
        python -m core.db_backup selftest     # backs up, restores into a temp folder and compares table by table: proof restore works
        python -m core.db_backup verify data/backups/<db>/<file>.db.bak
        python -m core.db_backup restore data/backups/<db>/<file>.db.bak data/<db>.db --yes     # STOP HESTIA FIRST
        python -m core.db_backup prune        # apply the retention rules now

  Retention is tiered: the newest `backup.keep` (7), plus the newest of each of the last `backup.keep_weekly` (4) weeks and
  `backup.keep_monthly` (6) months. Set `backup.mirror_dir` to a second disk and each verified snapshot is copied there and
  verified again; a failed mirror copy is spoken and shown by `python -m core.status`.

  A restore verifies the backup, keeps `<db>.before-restore-<time>` as a safety copy, and removes stale `-wal`/`-shm` files. Run `selftest`
  now and then, and copy `data/backups/` to another disk (set `backup.dir`) so one dead disk is not the end.

## Tax and scheme figures (`config/india_rules.yaml`)

Slabs, rebates, surcharge, capital-gains rates, the Cost Inflation Index, deduction limits, PPF/EPF rates, gratuity limit and advance-tax dates are data,
not code. **After each Budget (February) and on 1 April:** edit the YAML, update `financial_year`, `as_of` and `review_by`, update the matching defaults in
`modules/pluto/rules.py` (`tests/test_pluto_rules.py` fails until the two agree), and run the tests. After `review_by`, tax answers add a "figures may be out of
date" note and `core.status` warns. A broken or partial YAML falls back, section by section, to the built-in defaults with a logged warning.
`python -m modules.pluto.rules check` validates the file and shows the review date; `diff` lists what you changed from the defaults.

## Dependencies

`requirements.txt` stays the human-edited list. `scripts/freeze_lock.py` records the exact versions of everything in it, as installed where Hestia works:

    python scripts/freeze_lock.py            # write requirements.lock (do this after a green test run)
    python scripts/freeze_lock.py --check    # exit 1 if the environment has drifted from the lock
    pip install -r requirements.lock         # reproduce it elsewhere, in a fresh venv

Unpinned libraries do move under you: with a current pandas, numpy and chromadb a few tests behave differently than on the machine they were written on.

## Line endings

The tree mixes CRLF and LF files (and two files mix both). `python scripts/setup_repo_hygiene.py` reports it; `--gitattributes` creates a `.gitattributes`
only if you have none; `--normalize --apply` rewrites mixed files to their majority ending. In git, follow with `git add --renormalize .`.

## Changing the code safely

* **Feature guard.** `tests/snapshots/intent_snapshot.json` lists every routable intent and its module. `tests/test_intent_snapshot.py` fails if one disappears or
  moves, and if intents changed without a `REGISTRY_VERSION` bump. `python scripts/update_intent_snapshot.py` records additions.
* **Routing guard.** `tests/snapshots/hecate_decisions.json` holds a digest of Hecate's decisions over a large grid (every intent, confidence, query shape, module set, with and
  without the classifier). Hecate's tiers are one method each; any change in a decision fails `tests/test_hecate_golden.py`. After an *intended* routing change:
  `python tests/hecate_golden.py --update`.
* **Wiring guard.** `tests/test_orchestrator_wiring_order.py` pins the order modules are registered in (first match wins), for every combination of optional modules.
* **No silent failures.** `tests/test_no_silent_broad_except.py` fails on `except Exception: pass`; log it instead.
* **Adding an intent.** `python scripts/new_intent.py --module pluto --intent pluto_my_thing --example "do my thing" --alias "my thing"` edits the registry (and bumps the
  version), the NLU prompt, the aliases and the snapshot, regenerates `nlu_examples.yaml`, and prints the handler stub you still need to write.

## Performance (`core/metrics.py`)

The orchestrator records every module call: count, errors, circuit-breaker skips and latency (p50, p95, max) per module and per intent, in memory. The heartbeat logs one
`module metrics:` line an hour (and a warning for a module that fails over 20% of calls or has a p95 over 5 s); `core.status` and `system_health` show the same.
With `metrics.persist` (on by default) that line is also appended to `data/metrics/metrics-<date>.jsonl` (30 days kept);
`python -m core.metrics report --days 7` shows the trend per module.

## Pluto Risk (`modules/pluto/risk.py`)

Edit `config/pluto_risk.yaml` to change how investment types map to asset classes, the stress scenarios, liquidity days,
default limits, the benchmark (Nifty 50 by default) and the risk-free rate. A broken section falls back to the built-in
default with a logged warning. Price history is cached for an hour. Your own limits are stored in Pluto's database.

## Importing step counts (Apollo)

"Import my steps from <file>" reads any of these:

- a CSV with a date column and a steps column (any order; extra columns are ignored);
- a Google Fit Takeout export: the daily-activity CSVs or the "All data" JSON;
- an Android Health Connect export database (`.db`);
- a `.zip` containing any of the above.

Days are placed in your own timezone. When the same day appears in two files (Takeout ships both an all-days CSV and
per-day files), the larger figure is kept, and totals from different apps are kept apart rather than added together.
