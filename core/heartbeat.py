"""The regular work that happens without being asked.

Once in a while the heartbeat looks after reminders, the morning summary, copies of the databases,
training and everything that modules planned. A task that fails is logged and doesn't stop the others.
``HEARTBEAT.md`` describes the tasks.
"""

# core/heartbeat.py 

import threading
import time
import os
import sys
from datetime import datetime, date
from core.event_bus import bus

import logging

logger = logging.getLogger(__name__)

class HestiaHeartbeat:
    """Hestia heartbeat."""
    def __init__(self, interval: int = 1800, mnemosyne=None, diagnostics=None,
                 apollo=None, maintenance=None, artemis=None, prometheus=None,
                 pluto=None, classifier=None, jobs_only=False, hermes=None,
                 backup=None, metrics_dir=None, logs_dir=None, log_retention_days=30):
        """Initialise the ``HestiaHeartbeat``.

        Args:
            interval (int): How many seconds between two looks. Defaults to ``1800``.
            mnemosyne: The Mnemosyne memory engine. Optional.
            diagnostics: Keeps the figures for the status page. Optional.
            apollo: The Apollo health engine. Optional.
            maintenance: Looks after the databases. Optional.
            artemis: The Artemis habit engine. Optional.
            prometheus: The Prometheus web engine. Optional.
            pluto: The Pluto finance engine. Optional.
            classifier: The fast classifier. Optional.
            jobs_only (bool): Whether to do only the regular jobs and leave reminders alone.
                Defaults to ``False``.
            hermes: The Hermes email and calendar engine. Optional.
            backup: Makes the nightly copies. Optional.
            metrics_dir: Path of the metrics folder. Optional.
            logs_dir: Path of the logs folder. Optional.
            log_retention_days (int): How many days the logs are kept. Defaults to ``30``.
        """
        self.interval = interval
        # HermesEngine gives a once-a-day email digest. Optional,
        # like artemis: a heartbeat built without it never runs the check.
        self.hermes = hermes
        # The trained intent classifier is retrained weekly from
        # new labels and confident log lines. Optional, like the rest.
        self.classifier = classifier
        self._last_classifier_retrain_date = None
        self.mnemosyne = mnemosyne
        # Optional: a heartbeat built without one (as in the
        # existing tests) simply never runs the review job, same as any
        # other feature gated on an injected collaborator elsewhere in
        # this codebase (see CoreModule's diagnostics param).
        self.diagnostics = diagnostics
        # ApolloEngine supplies hydration,
        # weekly-summary, goal-pace and burnout check-ins. Optional, like
        # diagnostics: a heartbeat built without it simply skips them.
        self.apollo = apollo
        # ArtemisEngine supplies smart habit nudges. Optional, like apollo.
        self.artemis = artemis
        # PrometheusEngine re-checks watched web pages. Optional,
        # like artemis: a heartbeat built without it never runs the check.
        self.prometheus = prometheus
        # PlutoEngine raises budget alerts (80% / over). Optional, like artemis.
        self.pluto = pluto
        # Core.db_maintenance.DBMaintenance (optional).
        self.maintenance = maintenance
        # core.db_backup.DBBackup (optional): a verified snapshot of every SQLite database once a day.
        self.backup = backup
        # Where the hourly metrics line is also appended as JSON (core/metrics.py); None keeps metrics in memory only.
        self.metrics_dir = metrics_dir
        # Old files in the logs folder are deleted once a day (core/log_setup.py); None turns it off.
        self.logs_dir = logs_dir
        self.log_retention_days = int(log_retention_days or 0)
        self._last_log_prune_date = None
        self._last_metrics_log = None         # monotonic seconds of the last log line; None until the first (see _maybe_log_metrics)
        self._last_maintenance_date = None
        self.self_check = None                # () -> core.self_check.Report, attached by main.py
        self._last_self_check_date = None
        self._running = False
        self._thread = threading.Thread(target=self._tick, daemon=True)
        self._last_brief_date = None          # tracks date of last morning brief
        self._last_review_date = None         # tracks date of last low-confidence review
        self._last_weekly_review_date = None  # tracks date of last per-intent accuracy review
        self._reminder_last_fired: dict = {}  # task_text -> timestamp
        # Set to False by main.py once ChronosEngine's own scheduler has taken
        # over reminder delivery, so a one-shot reminder is
        # never announced by both.
        self.handle_reminders = True

    def start(self) -> None:
        """Begin the regular work in the background."""
        self._running = True
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        """End the regular work."""
        self._running = False

    def _tick(self) -> None:
        """Do the regular work, wait, and do it again."""
        while self._running:
            self._run_heartbeat()
            time.sleep(self.interval)

    def _run_heartbeat(self) -> None:
        """Do everything that is due: reminders, upkeep, the modules' own jobs and the tasks in ``HEARTBEAT.md``.
        """
        # One-shot reminders, only when Chronos's own scheduler is off. They live in Chronos's database
        # (``reminder_store``); an older setup without it still reads them from Mnemosyne.
        source = getattr(self, "reminder_store", None) or self.mnemosyne
        if source and self.handle_reminders:
            reminders = source.get_due_reminders()
            for rid, text in reminders:
                bus.emit("speak", {"text": f"Reminder: {text}", "priority": "urgent"})
                source.mark_reminder_done(rid)

        # Once a day, review the last day's low-confidence
        # classifications and queue them for manual labelling. Checked
        # unconditionally here (like the reminder check above) rather than
        # only when a matching line exists in HEARTBEAT.md — this is a
        # standing observability feature, not a user-authored task, and
        # shouldn't depend on remembering to add a line for it.
        self._maybe_run_low_confidence_review()
        self._maybe_run_weekly_accuracy_review()
        self._maybe_retrain_classifier()
        self._maybe_run_apollo_checkins()
        self._maybe_run_artemis_checkins()
        self._maybe_run_db_backup()          # before maintenance, so a VACUUM never runs on a database with no fresh backup
        self._maybe_run_db_maintenance()
        self._maybe_run_self_check()
        self._maybe_run_mnemosyne_jobs()
        self._maybe_run_module_jobs()
        self._maybe_run_prometheus_checks()
        self._maybe_run_pluto_budget_alerts()
        self._maybe_run_pluto_goal_alerts()
        self._maybe_run_pluto_bill_alerts()
        self._maybe_run_pluto_price_alerts()
        self._maybe_run_pluto_risk_alerts()
        self._maybe_run_hermes_digest()
        self._maybe_log_metrics()
        self._maybe_prune_logs()

        try:
            root = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(root, os.pardir))
            heartbeat_path = os.path.join(project_root, "HEARTBEAT.md")

            if not os.path.exists(heartbeat_path):
                return

            with open(heartbeat_path, "r", encoding="utf-8") as f:
                lines = f.readlines()

            # NOTE: `- [ ] ` here does not mean "one-time to-do" — every
            # matching line is a *recurring* condition that gets
            # re-evaluated on every tick, and this code intentionally never
            # rewrites the file to check a box off. Each task's own
            # in-memory state (see `_last_brief_date`, `_reminder_last_fired`
            # below) is what controls how often it actually fires. See
            # HEARTBEAT.md for the same note aimed at anyone editing tasks.
            for line in lines:
                if line.startswith("- [ ] "):
                    task = line[6:].strip()
                    self._evaluate_task(task)

        except Exception:
            logging.getLogger(__name__).debug("ignored error in _run_heartbeat", exc_info=True)

    # Apollo hooks, in the order they're checked. Each returns text to speak
    # or None; the cadence, quiet hours, caps and sent-markers all live in
    # ApolloEngine (persisted in its DB), so this loop stays trivial.
    _APOLLO_HOOKS = (
        "check_hydration_nudge",
        "check_weekly_summary",
        "check_burnout",
        "check_goal_pace_reminder",
    )

    def _maybe_run_artemis_checkins(self) -> None:
        """Tell you about habits you are about to miss, if Artemis thinks one is worth a word."""
        hook = getattr(self.artemis, "check_habit_nudges", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Artemis habit nudge check failed.")
            return
        if isinstance(text, str) and text.strip():
            bus.emit("speak", {"text": text})

    def _maybe_run_pluto_budget_alerts(self) -> None:
        """Speak a budget alert when a category newly crosses 80% or its limit.

        PlutoEngine remembers what it has already announced (per month and
        category) and holds alerts during its quiet hours, so this is safe on every tick.
        """
        hook = getattr(self.pluto, "check_budget_alerts", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Pluto budget alert check failed.")
            return
        if isinstance(text, str) and text.strip():
            if getattr(self, "attention", None) is None:   # else Pluto's alert.raised reaches it
                bus.emit("speak", {"text": text})

    def _maybe_run_pluto_bill_alerts(self) -> None:
        """Speak a reminder for saved bills due within 3 days or overdue.

        PlutoEngine remembers what it has said (once per bill and month's cycle) and holds reminders
        during its quiet hours, so this is safe on every tick.
        """
        hook = getattr(self.pluto, "check_bill_alerts", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Pluto bill alert check failed.")
            return
        if isinstance(text, str) and text.strip():
            if getattr(self, "attention", None) is None:   # else Pluto's alert.raised reaches it
                bus.emit("speak", {"text": text})

    def _maybe_run_pluto_goal_alerts(self) -> None:
        """Speak a savings-goal nudge: due soon, overdue, or well behind schedule.

        PlutoEngine remembers what it has said (once per goal and case, behind-schedule at most monthly)
        and holds nudges during its quiet hours, so this is safe on every tick.
        """
        hook = getattr(self.pluto, "check_goal_alerts", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Pluto goal alert check failed.")
            return
        if isinstance(text, str) and text.strip():
            if getattr(self, "attention", None) is None:   # else Pluto's alert.raised reaches it
                bus.emit("speak", {"text": text})

    def _maybe_run_pluto_price_alerts(self) -> None:
        """Speak a price-move or headline alert for held/watched stocks.

        Opt-in and self-throttled inside PlutoEngine (about every 30 minutes,
        quiet hours respected), so this is safe on every tick.
        """
        hook = getattr(self.pluto, "check_price_alerts", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Pluto price alert check failed.")
            return
        if isinstance(text, str) and text.strip():
            if getattr(self, "attention", None) is None:   # else Pluto's alert.raised reaches it
                bus.emit("speak", {"text": text})

    def _maybe_run_pluto_risk_alerts(self) -> None:
        """Speak a portfolio risk-limit breach (single holding, asset class, crypto, liquidity) once a day.

        Self-throttled and quiet-hours aware inside Pluto's RiskManager, and network-free, so safe on every tick.
        """
        hook = getattr(self.pluto, "check_risk_alerts", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Pluto risk alert check failed.")
            return
        if isinstance(text, str) and text.strip():
            if getattr(self, "attention", None) is None:   # else Pluto's alert.raised reaches it
                bus.emit("speak", {"text": text})

    def _maybe_run_hermes_digest(self) -> None:
        """Speak the morning email digest once a day.

        HermesEngine keeps the schedule (digest_time, once per day, a window
        so a late laptop start doesn't read a "morning" digest at night), so
        this is safe to call on every tick. Off unless hermes.digest_time is set.
        """
        hook = getattr(self.hermes, "check_email_digest", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Hermes email digest check failed.")
            return
        if isinstance(text, str) and text.strip():
            bus.emit("speak", {"text": text})

    def _maybe_run_prometheus_checks(self) -> None:
        """Re-check watched web pages and speak any alerts.

        Each watch has its own interval and PrometheusEngine decides what is
        due, so this is safe to call on every tick. Alerts raised in the
        engine's quiet hours are held there and come out on a later tick.
        """
        hook = getattr(self.prometheus, "check_web_monitors", None)
        if not callable(hook):
            return
        try:
            text = hook()
        except Exception:
            logging.getLogger(__name__).exception("Prometheus page check failed.")
            return
        if isinstance(text, str) and text.strip():
            bus.emit("speak", {"text": text})

    def _maybe_run_apollo_checkins(self) -> None:
        """Tell you what Apollo noticed about sleep, water or mood."""
        if self.apollo is None:
            return
        log = logging.getLogger(__name__)
        for name in self._APOLLO_HOOKS:
            hook = getattr(self.apollo, name, None)
            if not callable(hook):
                continue
            try:
                text = hook()
            except Exception:
                log.exception("Apollo check-in %s failed.", name)
                continue
            if isinstance(text, str) and text.strip():
                bus.emit("speak", {"text": text})

    def _maybe_run_mnemosyne_jobs(self) -> None:
        """Episode clustering, Obsidian sync, paper check.

        The cadence of each job (hourly / 30 min / daily) lives in
        MnemosyneEngine.run_background_jobs, so this is safe to call on
        every tick. A heartbeat built with a bare mock (as in the existing
        tests) or an older engine without the method simply skips it.
        """
        job = getattr(self.mnemosyne, "run_background_jobs", None) if self.mnemosyne else None
        if not callable(job):
            return
        try:
            job()
        except Exception:
            logger.exception("Mnemosyne background jobs failed.")

    def _maybe_run_module_jobs(self) -> None:
        """Run ``run_background_jobs()`` on every module listed in ``background_modules``.

        Each module keeps its own cadence (Athena checks papers once a day), so
        this is safe on every tick. A failing module is logged and the others
        still run.
        """
        for module in list(getattr(self, "background_modules", None) or []):
            job = getattr(module, "run_background_jobs", None)
            if not callable(job):
                continue
            try:
                job()
            except Exception:
                logger.exception("%s background jobs failed.", getattr(module, "name", type(module).__name__))

    def _maybe_run_db_backup(self) -> None:
        """Once a day (from the configured hour on), snapshot and verify every SQLite database, and prune old snapshots.

        DBBackup remembers whether today's run completed, so this is safe on every tick and catches up after the machine
        was asleep overnight. A database that was busy is retried on the next tick. A failure is logged and spoken once.
        """
        if self.backup is None:
            return
        log = logging.getLogger(__name__)
        now = datetime.now()
        try:
            if not self.backup.due(now):
                return
            report = self.backup.run(now)
        except Exception:
            log.exception("Database backup failed.")
            return
        if (not report.ok and not report.needs_retry) or getattr(report, "mirror_errors", None):
            bus.emit("speak", {"text": "Warning: a database backup failed. " + report.summary()})

    def _maybe_log_metrics(self, every_seconds: float = 3600.0) -> None:
        """At most once an hour, one INFO line with per-module call counts, errors and latency (core/metrics.py), plus a
        WARNING for each module that fails often, is slow or keeps being skipped by its circuit breaker. Silent when no
        module has been called. Never raises: this is bookkeeping, not a feature.

        Args:
            every_seconds (float): How many seconds must lie between two notes. Defaults to
                ``3600.0``.
        """
        try:
            last = self._last_metrics_log
            if last is not None and time.monotonic() - last < every_seconds:
                return
            from core.metrics import METRICS
            snap = METRICS.snapshot()
            if not snap.get("total_calls") and not snap.get("total_rejected"):
                return
            self._last_metrics_log = time.monotonic()
            log = logging.getLogger(__name__)
            log.info("module metrics: %s", METRICS.summary())
            for problem in METRICS.problems():
                log.warning("module metrics: %s", problem)
            if self.metrics_dir:
                METRICS.persist(self.metrics_dir)
        except Exception:
            logging.getLogger(__name__).debug("could not log module metrics", exc_info=True)

    def _maybe_prune_logs(self) -> None:
        """Once a day, delete log files older than log_retention_days (the newest few of each kind are always kept).
        Never raises.
        """
        if not self.logs_dir or self.log_retention_days <= 0:
            return
        today = datetime.now().date()
        if self._last_log_prune_date == today:
            return
        self._last_log_prune_date = today
        try:
            from core.log_setup import prune_logs
            gone = prune_logs(self.logs_dir, keep_days=self.log_retention_days)
            if gone:
                logging.getLogger(__name__).info("deleted %d log file(s) older than %d days", len(gone),
                                                 self.log_retention_days)
        except Exception:
            logging.getLogger(__name__).debug("log pruning failed", exc_info=True)

    def _maybe_run_self_check(self) -> None:
        """Daily self-check (core/self_check.py) in the 0-5am off-peak window, after DB maintenance. Silent:
        findings it couldn't fix appear in the Hestia inbox.
        """
        if self.self_check is None:
            return
        now = datetime.now()
        if not (0 <= now.hour < 5) or self._last_self_check_date == now.date():
            return
        self._last_self_check_date = now.date()
        try:
            report = self.self_check()
            logging.getLogger(__name__).info("%s", report.summary())
        except Exception:
            logging.getLogger(__name__).exception("Self-check failed.")

    def _maybe_run_db_maintenance(self) -> None:
        """SQLite housekeeping in the 0-5am off-peak window.

        Runs at most once per day here (DBMaintenance additionally limits
        each database to once a week). If a database was busy the day is not
        marked done, so the next tick inside the window retries.
        """
        if self.maintenance is None:
            return
        now = datetime.now()
        if not (0 <= now.hour < 5):
            return
        if self._last_maintenance_date == now.date():
            return
        log = logging.getLogger(__name__)
        try:
            results = self.maintenance.run()
        except Exception:
            log.exception("DB maintenance failed.")
            return
        if not self.maintenance.needs_retry(results):
            self._last_maintenance_date = now.date()

    def _evaluate_task(self, task: str) -> None:
        """Do one line of ``HEARTBEAT.md`` when its time has come.

        Args:
            task (str): The name of the job.
        """
        task_lower = task.lower()
        now = datetime.now()

        if "nightly summary" in task_lower:
            if 0 <= now.hour <= 5:
                if self.mnemosyne and self.mnemosyne.summariser:
                    bus.emit("mnemosyne_summarise", {})
            return

        if "morning brief" in task_lower:
            if 7 <= now.hour <= 9:
                today = date.today()
                if self._last_brief_date != today:
                    self._last_brief_date = today
                    self._morning_brief()
            return

        if "reminder:" in task_lower:
            idx = task_lower.find("reminder:")
            reminder_text = task[idx + 9:].strip()
            if not reminder_text:
                return

            # Cooldown: don't re-fire the same reminder within 4 hours
            last = self._reminder_last_fired.get(reminder_text, 0)
            cooldown = 4 * 3600  # 4 hours in seconds
            if time.time() - last < cooldown:
                return

            self._reminder_last_fired[reminder_text] = time.time()
            bus.emit("speak", {"text": reminder_text})   # a HEARTBEAT.md nudge, not a reminder: focus mode holds it
            return

        bus.emit("heartbeat_unhandled_task", {"task": task})

    def _morning_brief(self) -> None:
        """Greet you with the day, the weather, the agenda and what is due."""
        now = datetime.now()
        date_str = now.strftime("Today is %A, %B %d, %Y. The time is %I:%M %p.")
        bus.emit("speak", {"text": "Good morning! Here is your morning brief."})
        bus.emit("speak", {"text": date_str})
        # spaced-repetition cards due today. Spoken before the
        # full brief is generated so it is never lost if that step fails.
        study = getattr(self.mnemosyne, "get_study_brief", None) if self.mnemosyne else None
        if callable(study):
            try:
                line = study()
            except Exception:
                logger.exception("Study brief failed.")
                line = ""
            if isinstance(line, str) and line.strip():
                bus.emit("speak", {"text": line})
        # Facts the decay job flagged as stale.
        stale = getattr(self.mnemosyne, "get_stale_brief", None) if self.mnemosyne else None
        if callable(stale):
            try:
                line = stale()
            except Exception:
                logger.exception("Stale-facts brief failed.")
                line = ""
            if isinstance(line, str) and line.strip():
                bus.emit("speak", {"text": line})
        # What the attention engine ranked highest since yesterday (alerts, risks, follow-ups, goals at risk).
        att = getattr(self, "attention", None)
        if att is not None:
            try:
                lines = att.brief_lines(3)
            except Exception:
                logger.exception("Attention brief failed.")
                lines = []
            if lines:
                bus.emit("speak", {"text": "Needs your attention: " + " ".join(lines)})
        bus.emit("morning_brief_requested", {})

    def _maybe_run_low_confidence_review(self) -> None:
        """
        Run the nightly low-confidence review once per calendar day,
        during the same off-peak window as the nightly
        summary above (0-5am) so it doesn't compete with active daytime
        use for whatever's making the classification calls.

        Mirrors `_last_brief_date`'s date-tracking exactly: an in-memory
        "have I already run today" flag, not a HEARTBEAT.md checkbox —
        see the note above `_run_heartbeat` for why tasks track their own
        firing state instead of the file being rewritten.
        """
        if self.diagnostics is None:
            return

        now = datetime.now()
        if not (0 <= now.hour <= 5):
            return

        today = date.today()
        if self._last_review_date == today:
            return
        self._last_review_date = today

        try:
            added = self.diagnostics.write_review_queue()
        except Exception:
            logger.exception("Low-confidence review job failed.")
            return

        if added:
            logger.info(
                "Nightly review: %d new low-confidence classification(s) "
                "queued for manual labelling.", added,
            )
            bus.emit(
                "low_confidence_review_ready",
                {"count": added, "summary": self.diagnostics.review_queue_summary()},
            )
        else:
            logger.debug("Nightly review: nothing new to queue.")

    def _maybe_retrain_classifier(self) -> None:
        """Retrain the intent classifier at most once every 7 days, off-peak.
        Skipped quietly when there is no classifier or too
        little new data; a failed run leaves the previous model serving.
        """
        if self.classifier is None or not getattr(self.classifier, "enabled", False):
            return
        now = datetime.now()
        if not (0 <= now.hour <= 5):
            return
        today = date.today()
        last = self._last_classifier_retrain_date
        if last is not None and (today - last).days < 7:
            return
        self._last_classifier_retrain_date = today
        try:
            result = self.classifier.retrain_if_needed()
        except Exception:
            logger.exception("Classifier retrain job failed.")
            return
        logger.info("Classifier retrain check: %s", result.get("skipped") or result)

    def _maybe_run_weekly_accuracy_review(self) -> None:
        """
        Run the per-intent accuracy review once every 7 days,
        in the same off-peak window as the other nightly jobs.

        Unlike `_last_brief_date`/`_last_review_date`'s "already ran
        today" check, this tracks a 7-day gap rather than a calendar day —
        a weekly job that instead fired once per calendar week would run
        twice in quick succession across a week boundary (Sunday night,
        then Monday morning) and then not again for six days, which is a
        worse cadence than a straightforward rolling week.
        """
        if self.diagnostics is None:
            return

        now = datetime.now()
        if not (0 <= now.hour <= 5):
            return

        today = date.today()
        if (
            self._last_weekly_review_date is not None
            and (today - self._last_weekly_review_date).days < 7
        ):
            return
        self._last_weekly_review_date = today

        try:
            summary = self.diagnostics.weekly_accuracy_summary()
            worst = self.diagnostics.worst_performing_intents()
        except Exception:
            logger.exception("Weekly accuracy review job failed.")
            return

        logger.info("Weekly accuracy review:\n%s", summary)
        flagged = [w for w in worst if w[1]["flagged_wrong"] > 0]
        if flagged:
            bus.emit(
                "weekly_accuracy_review_ready",
                {"summary": summary, "worst": flagged},
            )