"""
modules/oracle/engine.py

The Oracle: the only place where data from several modules is combined. It
answers "what is likely to happen" and "what goes with what" across domains;
everything inside one domain stays with that domain's module.

Rules it keeps:

* **Read-only.** It reads other modules only through the Query Port and never
  writes their data. Its own database holds progress snapshots, forecasts and
  insights.
* **Evidence and honesty.** Every insight names the stores and dates it used.
  Forecasts are ranges with a confidence, never a single date, and a
  correlation is always called a correlation.
* **No advice on health or money.** It states a risk and leaves the decision to
  the module that owns it (a burnout risk goes to Dionysus as an event, which
  may *propose* a recharge break).
* **Opt-in for sensitive signals.** Health data is used only while
  ``oracle.use_health`` is on (default on, for questions you ask), spending
  patterns only when ``oracle.use_spending`` is on (default off). Bill due
  dates (not amounts) count as calendar facts and are used unless
  ``oracle.use_bill_dates`` is off.

Calibration: each pace forecast is recorded; when the goal reaches 100% the
actual date is recorded too, and the Oracle reports its own accuracy. A
forecast kind that keeps missing is shown as low confidence.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import logging
from datetime import date, datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo
from typing import Any, Optional

from modules.base import BaseModule
from modules.oracle.store import OracleStore

logger = logging.getLogger(__name__)

_DEFAULT_MIN_SAMPLE = 5
_BUSY_EVENTS = 4          # calendar events in a day that make it "busy"
_BUSY_REMINDERS = 5       # reminders in a day that make it "busy"
_HORIZON_DAYS = 14
_LOW_CONFIDENCE_ERROR = 7  # mean miss in days above which pace forecasts are flagged


def _ok(response: str, data: Optional[dict] = None, confidence: float = 0.9) -> dict:
    """Build a successful response.

    Args:
        response (str): Reply text.
        data (Optional[dict]): Structured data. Optional.
        confidence (float): Confidence of the answer. Defaults to ``0.9``.

    Returns:
        dict: Response dict with the reply text under ``response``.
    """
    return {"response": response, "data": data or {}, "confidence": confidence}


class OracleEngine(BaseModule):
    """Cross-domain foresight: collisions, pace forecasts, correlations, burnout risk and the weekly report.
    """
    SKILLS = "modules.oracle.skills"

    name = "oracle"
    QUERIES = {"schedule_risk": "query_schedule_risk"}
    _INTENTS = frozenset({
        "habit_mood_correlation", "burnout_risk", "collisions", "pace_forecast", "weekly_foresight", "calibration",
    })

    def __init__(self, store: Optional[OracleStore] = None, config: Optional[dict] = None,
                 clock=lambda: datetime.now(timezone.utc)) -> None:
        """Create the Oracle.

        Args:
            store (Optional[OracleStore]): Where snapshots, forecasts and insights are kept; in memory when omitted.
                Optional.
            config (Optional[dict]): The ``oracle`` settings (``use_health``, ``use_spending``, ``use_bill_dates``,
                ``min_sample``, ``weekly_weekday``, ``timezone``). Optional.
            clock: Function returning the current aware time. Defaults to UTC now.
        """
        self.store = store or OracleStore()
        self.config = dict(config or {})
        self._clock = clock
        try:
            self._tz: tzinfo = ZoneInfo(str(self.config["timezone"])) if self.config.get("timezone") else timezone.utc
        except Exception:
            self._tz = timezone.utc
        self._last_weekly: Optional[str] = None

    # ------------------------------------------------------------------ routing
    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name, with or without the ``oracle_`` prefix.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return self._canon(intent) in self._INTENTS

    @staticmethod
    def _canon(intent: str) -> str:
        """Strip the ``oracle_`` prefix.

        Args:
            intent (str): Intent name.

        Returns:
            str: The bare intent.
        """
        return intent[len("oracle_"):] if intent.startswith("oracle_") else intent

    def query_schedule_risk(self, params: dict) -> dict:
        """Crowded weeks and recorded finish ranges, or that there is too little history.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        crowded = self.collisions(int(params.get("days") or 14))
        open_ = self.store.forecasts(resolved=False)
        ranges = [{"subject": f.get("subject"), "low": f.get("low"), "high": f.get("high"), "due": f.get("due")} for f in open_ if f.get("low") and f.get("high")]
        checked = len(self.store.forecasts(resolved=True))
        if not crowded and not ranges:
            return answer(UNKNOWN, "Not enough history or dated work to judge", crowded_weeks=[], ranges=[], checked_forecasts=checked)
        return answer(crowded_weeks=crowded, ranges=ranges, checked_forecasts=checked)

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer an Oracle request.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        handler = {
            "habit_mood_correlation": self._habit_mood_correlation,
            "burnout_risk": self._burnout_risk,
            "collisions": self._collisions,
            "pace_forecast": self._pace_forecast,
            "weekly_foresight": self._weekly_foresight,
            "calibration": self._calibration,
        }.get(self._canon(intent))
        if handler is None:
            return _ok("That isn't something I forecast.", confidence=0.2)
        try:
            return handler(entities or {})
        except Exception:
            logger.exception("Oracle %s failed.", intent)
            return _ok("I couldn't put that together right now.", confidence=0.2)

    def get_context(self) -> dict:
        """Recent insights, for the prompt context.

        Returns:
            dict: ``recent_insights`` with up to three texts.
        """
        return {"recent_insights": [i["text"] for i in self.store.insights(3)]}

    # ------------------------------------------------------------------ helpers
    def _today(self) -> date:
        """Today's date where you are, matching habit and mood dates.

        Returns:
            date: Today's date where you are, matching habit and mood dates.
        """
        return self._clock().astimezone(self._tz).date()

    def _flag(self, key: str, default: bool) -> bool:
        """Read an on/off setting.

        Args:
            key (str): Setting name.
            default (bool): Value when it isn't set.

        Returns:
            bool: The setting.
        """
        v = self.config.get(key)
        return default if v is None else bool(v)

    def _min_sample(self, entities: dict) -> int:
        """Smallest number of high- and low-mood days needed to compare a habit.

        Args:
            entities (dict): May hold ``min_sample``.

        Returns:
            int: At least 2.
        """
        raw = entities.get("min_sample") or self.config.get("min_sample")
        try:
            return max(2, int(raw))
        except (TypeError, ValueError):
            return _DEFAULT_MIN_SAMPLE

    # ------------------------------------------------------------------ habit vs mood
    def _habit_mood_correlation(self, entities: dict) -> dict:
        """How often each habit was kept on high-mood versus low-mood days (Artemis habits, Apollo mood).

        Say, for example: "which habits help my mood".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from core.correlations import habit_rate_by_mood
        if not self._flag("use_health", True):
            return _ok("Using your health logs is switched off (oracle.use_health), so I can't compare habits "
                       "with mood.", data={"status": "health_off"}, confidence=0.8)
        hist = self.queries.ask("artemis", "habit_history", {}, default=None)
        if hist is None:
            return _ok("I can't see your habits right now, so I can't compare them with mood.",
                       data={"status": "no_artemis"}, confidence=0.8)
        if not hist:
            return _ok("You don't have any habits tracked yet.", data={"status": "no_habits"}, confidence=0.9)
        if not any(v.get("dates") for v in hist.values()):
            return _ok("Not enough data yet — habit completion dates only started being recorded recently. Keep "
                       "completing habits and logging mood, and I'll be able to compare them after a few weeks.",
                       data={"status": "no_history"}, confidence=0.9)
        raw_mood = self.queries.ask("apollo", "mood_days", {"rows": 120}, default=None)
        if raw_mood is None:
            return _ok("I couldn't read your mood log right now.", data={"status": "no_apollo"}, confidence=0.3)
        mood_days = {date.fromisoformat(k): float(v) for k, v in raw_mood.items()}
        n_min = self._min_sample(entities)
        today = self._today()
        lines = ["Habits vs mood, from your own logs (high-mood day = mood scored at or above +0.5, "
                 "low = at or below -0.5):"]
        reported = best_hi = best_lo = 0
        rows = []
        for name, info in sorted(hist.items()):
            if not info.get("dates"):
                continue
            since = date.fromisoformat(info["since"]) if info.get("since") else None
            res = habit_rate_by_mood({date.fromisoformat(d) for d in info["dates"]}, since, mood_days, today)
            best_hi, best_lo = max(best_hi, res["n_high"]), max(best_lo, res["n_low"])
            if res["n_high"] < n_min or res["n_low"] < n_min:
                continue
            reported += 1
            hi, lo = res["rate_high"] * 100, res["rate_low"] * 100
            rows.append({"habit": name, "rate_high": res["rate_high"], "rate_low": res["rate_low"],
                         "n_high": res["n_high"], "n_low": res["n_low"]})
            if abs(hi - lo) < 25:
                lines.append(f"- {name}: no clear difference ({hi:.0f}% on high-mood days, n={res['n_high']}; "
                             f"{lo:.0f}% on low-mood days, n={res['n_low']}).")
            else:
                lines.append(f"- {name}: kept on {hi:.0f}% of high-mood days (n={res['n_high']}) vs "
                             f"{lo:.0f}% of low-mood days (n={res['n_low']}).")
        if not reported:
            return _ok(f"Not enough data yet. I need at least {n_min} high-mood and {n_min} low-mood days since a "
                       f"habit's history began; the best case so far is {best_hi} and {best_lo}.",
                       data={"status": "insufficient"}, confidence=0.9)
        lines.append("It's a pattern in your data, not a cause — low mood can make habits harder, and the reverse.")
        evidence = {"stores": ["artemis.habit_history", "apollo.mood_days"], "through": today.isoformat()}
        lines.append("(From Artemis's habit history and Apollo's mood log, up to " + today.isoformat() + ".)")
        return _ok("\n".join(lines), data={"status": "ok", "habits": reported, "rows": rows, "evidence": evidence})

    # ------------------------------------------------------------------ burnout risk
    def burnout_risk(self) -> dict[str, Any]:
        """Combine Apollo's health signals with habit drops and (opt-in) spending into one risk level.

        Returns:
            dict[str, Any]: ``level`` (None, ``low``, ``watch`` or ``elevated``), ``signals``, ``sources`` and
                ``evidence``.
        """
        today = self._today()
        signals: list[dict] = []
        sources: list[str] = []
        evidence: list[str] = []
        if self._flag("use_health", True):
            health = self.queries.ask("apollo", "health_signals", {}, default=None) or {}
            for s in health.get("signals") or []:
                signals.append(s)
            sources += list(health.get("sources") or [])
            if health:
                evidence.append("apollo.health_signals")
        hist = self.queries.ask("artemis", "habit_history", {}, default=None) or {}
        drops, eligible = [], 0
        for name, info in hist.items():
            if not (info.get("dates") and info.get("since")):
                continue
            if (today - date.fromisoformat(info["since"])).days < 14:
                continue
            eligible += 1
            days = {date.fromisoformat(d) for d in info["dates"]}
            last7 = sum(1 for i in range(7) if today - timedelta(days=i) in days)
            prev7 = sum(1 for i in range(7, 14) if today - timedelta(days=i) in days)
            if prev7 >= 3 and last7 <= prev7 / 2:
                drops.append(name)
        if eligible:
            sources.append("habits")
            evidence.append("artemis.habit_history")
            if drops:
                signals.append({"source": "habits", "weight": 1.0,
                                "text": "habit completions dropped by half or more versus the week before ("
                                        + ", ".join(sorted(drops)[:3]) + ")"})
        if self._flag("use_spending", False):
            spike = self.queries.ask("pluto", "spend_spike", {}, default=None)
            if spike:
                sources.append("spending")
                evidence.append("pluto.spend_spike")
                if spike.get("spike"):
                    signals.append({"source": "spending", "weight": 0.5,
                                    "text": f"spending this week is {spike['ratio']:.1f}x your recent weekly average "
                                            "(a weak signal — spending rises for plenty of ordinary reasons)"})
        total = sum(float(s.get("weight") or 0) for s in signals)
        if len(set(sources)) < 2:
            level = None
        elif total >= 2.5:
            level = "elevated"
        elif total >= 1.0:
            level = "watch"
        else:
            level = "low"
        return {"level": level, "signals": signals, "sources": sorted(set(sources)), "score": total,
                "evidence": {"stores": evidence, "through": today.isoformat()}}

    def _burnout_risk(self, entities: dict) -> dict:
        """Answer "am I heading for burnout?" across health, habits and (opt-in) spending.

        Say, for example: "am I heading for burnout across everything".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        res = self.burnout_risk()
        if res["level"] is None:
            text = ("I can't say much yet — I need signals from at least two areas (sleep, mood, habits"
                    + (", spending" if self._flag("use_spending", False) else "") + ") in the past two weeks.")
        else:
            head = {"low": "Nothing stands out across " + ", ".join(res["sources"]) + ".",
                    "watch": "A couple of signals are worth a look:",
                    "elevated": "Several signals are pointing the same way:"}[res["level"]]
            text = "\n".join([head] + [f"- {s['text']}" for s in res["signals"]]
                             + ["These are patterns in what you've logged, not a diagnosis, and they can have "
                                "ordinary explanations.",
                                "(Based on " + ", ".join(res["evidence"]["stores"]) + ".)"])
        if res["level"] in ("watch", "elevated"):
            self.events.publish("risk_raised", {"kind": "burnout", "level": res["level"],
                                                "text": res["signals"][0]["text"] if res["signals"] else ""})
        return _ok(text, data=res, confidence=0.85)

    # ------------------------------------------------------------------ collisions
    def collisions(self, horizon: int = _HORIZON_DAYS) -> list[dict]:
        """Find weeks where deadlines, bills and busy days from different modules land together.

        Args:
            horizon (int): Days ahead to look. Defaults to ``_HORIZON_DAYS``.

        Returns:
            list[dict]: One dict per crowded week: ``week`` (Monday's ISO date), ``items`` (each with ``domain``,
                ``day`` and ``text``) and ``domains``.
        """
        today = self._today()
        end = today + timedelta(days=horizon)
        items: list[dict] = []
        for g in self.queries.ask("artemis", "active_goals", {}, default=[]) or []:
            if g.get("due_date"):
                try:
                    d = date.fromisoformat(str(g["due_date"])[:10])
                except ValueError:
                    continue
                if today <= d <= end:
                    items.append({"domain": "goals", "day": d, "text": f"'{g['name']}' is due",
                                  "deadline": True})
        if self._flag("use_bill_dates", True):
            for b in self.queries.ask("pluto", "bills_due", {"days": horizon}, default=[]) or []:
                try:
                    d = date.fromisoformat(b["due"])
                except (KeyError, ValueError):
                    continue
                items.append({"domain": "bills", "day": d, "text": f"the {b.get('name', 'bill')} bill is due",
                              "deadline": True})
        load = self.queries.ask("chronos", "day_load", {"days": horizon}, default={}) or {}
        for iso, n in load.items():
            if n >= _BUSY_REMINDERS:
                items.append({"domain": "reminders", "day": date.fromisoformat(iso), "text": f"{n} reminders",
                              "deadline": False})
        per_day: dict[date, int] = {}
        for ev in self.queries.ask("hermes", "upcoming_events", {"days": horizon}, default=[]) or []:
            start = str(ev.get("start") or "")[:10]
            try:
                d = date.fromisoformat(start)
            except ValueError:
                continue
            per_day[d] = per_day.get(d, 0) + 1
        for d, n in per_day.items():
            if n >= _BUSY_EVENTS:
                items.append({"domain": "calendar", "day": d, "text": f"{n} calendar events", "deadline": False})
        weeks: dict[date, list[dict]] = {}
        for it in items:
            monday = it["day"] - timedelta(days=it["day"].weekday())
            weeks.setdefault(monday, []).append(it)
        out = []
        for monday, its in sorted(weeks.items()):
            domains = sorted({i["domain"] for i in its})
            if len(domains) >= 2 and any(i["deadline"] for i in its):
                out.append({"week": monday.isoformat(), "domains": domains,
                            "items": [{**i, "day": i["day"].isoformat()} for i in sorted(its, key=lambda x: x["day"])]})
        return out

    def _collisions(self, entities: dict) -> dict:
        """Answer "what's going to pile up?".

        Say, for example: "what is going to pile up in the next two weeks".

        Args:
            entities (dict): May hold ``days`` (how far ahead).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        horizon = max(7, min(42, int(entities.get("days") or _HORIZON_DAYS)))
        found = self.collisions(horizon)
        if not found:
            return _ok(f"Nothing from different areas piles up in the next {horizon} days.",
                       data={"collisions": []})
        lines = [f"Weeks where things from different areas land together (next {horizon} days):"]
        for c in found:
            lines.append(f"- Week of {c['week']}: " + "; ".join(f"{i['day']}: {i['text']}" for i in c["items"]))
        lines.append("Worth moving something now rather than in that week.")
        return _ok("\n".join(lines), data={"collisions": found})

    # ------------------------------------------------------------------ pace forecasts
    def pace_forecasts(self) -> list[dict]:
        """Forecast when each active goal will be finished at its current pace.

        Progress is snapshotted daily; the pace comes from the snapshots (or from
        the goal's start date when there is only one). Each forecast is a range
        and is recorded for calibration. A goal at 100% resolves its forecasts.

        Returns:
            list[dict]: Per goal: ``goal``, ``progress``, ``due``, ``predicted``, ``low``, ``high``, ``late_days``
                and ``confidence`` (``low``, ``medium`` or ``high``).
        """
        today = self._today()
        out = []
        mean_error = self._pace_mean_error()
        for g in self.queries.ask("artemis", "active_goals", {"include_completed": True}, default=[]) or []:
            name, progress = g.get("name"), float(g.get("progress") or 0.0)
            if not name:
                continue
            if progress >= 1.0:
                try:
                    actual = datetime.fromisoformat(str(g.get("completed_at")).replace("Z", "+00:00"))
                except ValueError:
                    continue
                if actual.tzinfo is not None:
                    self.store.resolve("pace", name, actual.astimezone(self._tz).date().isoformat())
                continue
            self.store.snapshot(name, today.isoformat(), progress)
            snaps = self.store.snapshots(name)
            start_day, start_p = None, 0.0
            if len(snaps) >= 2 and (today - date.fromisoformat(snaps[0][0])).days >= 3:
                start_day, start_p = date.fromisoformat(snaps[0][0]), snaps[0][1]
            elif g.get("created_at"):
                try:
                    start_day = datetime.fromisoformat(str(g["created_at"]).replace("Z", "+00:00")).date()
                except ValueError:
                    start_day = None
            if start_day is None:
                continue
            elapsed = (today - start_day).days
            gained = progress - start_p
            if elapsed < 3 or gained <= 0:
                continue
            rate = gained / elapsed
            need = (1.0 - progress) / rate
            spread = max(3.0, need * 0.3)
            predicted = today + timedelta(days=round(need))
            low = today + timedelta(days=max(0, round(need - spread)))
            high = today + timedelta(days=round(need + spread))
            due = str(g.get("due_date") or "")[:10] or None
            late = (predicted - date.fromisoformat(due)).days if due else None
            conf = "high" if elapsed >= 21 else ("medium" if elapsed >= 7 else "low")
            if mean_error is not None and mean_error > _LOW_CONFIDENCE_ERROR:
                conf = "low"
            self.store.record_forecast("pace", name, today.isoformat(), predicted.isoformat(), low.isoformat(),
                                       high.isoformat(), due)
            out.append({"goal": name, "progress": progress, "due": due, "predicted": predicted.isoformat(),
                        "low": low.isoformat(), "high": high.isoformat(), "late_days": late, "confidence": conf})
        if out:
            self.events.publish("forecast_updated", {"kind": "pace", "count": len(out)})
        return out

    def _pace_forecast(self, entities: dict) -> dict:
        """Answer "will I finish on time?".

        Say, for example: "will I finish my thesis on time at this pace".

        Args:
            entities (dict): May hold ``goal`` to forecast one goal only.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        want = str(entities.get("goal") or entities.get("name") or "").strip().lower()
        rows = [r for r in self.pace_forecasts() if not want or want in r["goal"].lower()]
        if not rows:
            return _ok("I don't have enough progress history to forecast yet. Update a goal's progress over a few "
                       "days and ask again.", data={"forecasts": []}, confidence=0.6)
        lines = []
        for r in rows:
            line = (f"- {r['goal']}: at this pace, done around {r['predicted']} "
                    f"(likely between {r['low']} and {r['high']}; {r['confidence']} confidence)")
            if r["late_days"] is not None:
                line += (f", {r['late_days']} day(s) after the deadline" if r["late_days"] > 0
                         else ", before the deadline")
            lines.append(line + ".")
        lines.append("(From Artemis's goal progress; a forecast, not a promise.)")
        return _ok("\n".join(lines), data={"forecasts": rows})

    def _pace_mean_error(self) -> Optional[float]:
        """Mean absolute miss, in days, of resolved pace forecasts.

        Returns:
            Optional[float]: The mean, or None with no resolved forecasts.
        """
        done = self.store.forecasts("pace", resolved=True)
        if not done:
            return None
        return sum(abs(f["error_days"]) for f in done) / len(done)

    def _calibration(self, entities: dict) -> dict:
        """Report how accurate the Oracle's own forecasts have been.

        Say, for example: "how accurate have your forecasts been".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        done = self.store.forecasts("pace", resolved=True)
        if not done:
            return _ok("No forecast has come due yet, so I can't score myself yet.", data={"resolved": 0})
        within = sum(1 for f in done if f["low"] and f["high"] and f["low"] <= f["actual"] <= f["high"])
        mean = self._pace_mean_error()
        text = (f"Of {len(done)} finished goal forecasts, {within} landed inside my range; on average I was "
                f"{mean:.1f} day(s) off.")
        if mean > _LOW_CONFIDENCE_ERROR:
            text += " That's not good enough, so I mark my pace forecasts as low confidence for now."
        return _ok(text, data={"resolved": len(done), "within_range": within, "mean_error_days": mean})

    # ------------------------------------------------------------------ weekly foresight
    def weekly_foresight(self) -> list[dict]:
        """The top risks and opportunities for the next two weeks, each with evidence and a next step.

        Returns:
            list[dict]: Up to five items with ``kind``, ``text``, ``next_step`` and ``evidence``; each is also saved
                and announced as an ``insight.created`` event.
        """
        today = self._today()
        items: list[dict] = []
        for c in self.collisions():
            items.append({"kind": "collision", "rank": 3,
                          "text": f"The week of {c['week']} stacks up: " + "; ".join(i["text"] for i in c["items"]),
                          "next_step": "Move one of these earlier, or ask Chronos to block preparation time.",
                          "evidence": {"stores": [f"{d}" for d in c["domains"]], "through": today.isoformat()}})
        for r in self.pace_forecasts():
            if r["late_days"] and r["late_days"] > 0:
                items.append({"kind": "pace", "rank": 4 if r["confidence"] != "low" else 2,
                              "text": f"'{r['goal']}' is on course to finish about {r['late_days']} day(s) late "
                                      f"(around {r['predicted']}).",
                              "next_step": "Shrink the scope, move the deadline, or book more time for it.",
                              "evidence": {"stores": ["artemis.active_goals", "oracle.progress_snapshots"],
                                           "through": today.isoformat()}})
        risk = self.burnout_risk()
        if risk["level"] in ("watch", "elevated"):
            items.append({"kind": "burnout", "rank": 5 if risk["level"] == "elevated" else 3,
                          "text": "Strain signals: " + "; ".join(s["text"] for s in risk["signals"][:3]),
                          "next_step": "Consider a lighter week; Dionysus can suggest a recharge break.",
                          "evidence": risk["evidence"]})
            self.events.publish("risk_raised", {"kind": "burnout", "level": risk["level"],
                                                "text": items[-1]["text"]})
        items.sort(key=lambda i: -i["rank"])
        top = items[:5]
        for it in top:
            self.store.add_insight(it["kind"], it["text"], it["evidence"])
            self.events.publish("insight_created", {"kind": it["kind"], "text": it["text"],
                                                    "next_step": it["next_step"]})
        return top

    def _weekly_foresight(self, entities: dict) -> dict:
        """Answer "what should I watch out for in the next two weeks?".

        Say, for example: "what should I watch out for in the next two weeks".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        top = self.weekly_foresight()
        if not top:
            return _ok("Nothing in the next two weeks looks risky from what I can see.", data={"items": []})
        lines = ["Next two weeks, most important first:"]
        for i, it in enumerate(top, 1):
            lines.append(f"{i}. {it['text']} Next step: {it['next_step']}")
        return _ok("\n".join(lines), data={"items": top})

    # ------------------------------------------------------------------ scheduled work
    def run_background_jobs(self, now: Optional[float] = None) -> dict:
        """Snapshot goal progress daily and publish the weekly foresight once a week.

        Args:
            now (Optional[float]): Current time as a Unix timestamp. Optional.

        Returns:
            dict: What ran, such as ``{"pace": 2, "foresight": 3}``.
        """
        ran: dict = {}
        today = self._today()
        try:
            ran["pace"] = len(self.pace_forecasts())
        except Exception:
            logger.exception("Oracle pace snapshot failed.")
        week = f"{today.isocalendar()[0]}-W{today.isocalendar()[1]:02d}"
        if today.weekday() == int(self.config.get("weekly_weekday", 6)) and self._last_weekly != week:
            try:
                ran["foresight"] = len(self.weekly_foresight())
                self._last_weekly = week
            except Exception:
                logger.exception("Oracle weekly foresight failed.")
        return ran
