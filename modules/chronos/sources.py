"""
modules/chronos/sources.py

Read-only views of other modules' data that Chronos's agenda and week planner
use, built on the Query Port so Chronos never holds another module.

They are duck-typed to what ``modules/chronos/agenda.py`` expects: a calendar
source answers ``handle("list_events", {"days": n}, {})`` like Hermes, and a
goals source has a ``tracker`` whose ``get_goals()`` returns goal views like
Artemis's.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Optional


class CalendarSource:
    """Calendar events from Hermes's ``upcoming_events`` query."""

    def __init__(self, queries: Any) -> None:
        """Bind to a module's query port.

        Args:
            queries (Any): Chronos's ``queries`` port.
        """
        self._queries = queries

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Answer ``list_events`` the way Hermes would.

        Args:
            intent (str): Only ``list_events`` is supported.
            entities (dict): ``days``, how far ahead to look.
            context (dict): Unused.

        Returns:
            dict: ``{"data": {"events": [...]}}``, or ``{"data": {}}`` when no calendar is connected.
        """
        events = self._queries.ask("hermes", "upcoming_events", {"days": int(entities.get("days") or 1)},
                                   default=None)
        return {"data": {"events": events}} if isinstance(events, list) else {"data": {}}


class GoalView:
    """One goal from Artemis's ``active_goals`` query."""

    def __init__(self, d: dict) -> None:
        """Wrap a goal dict.

        Args:
            d (dict): ``name``, ``progress`` (0-1), ``due_date`` and ``priority``.
        """
        self.name = d.get("name") or ""
        self.progress = float(d.get("progress") or 0.0)
        self.due_date = d.get("due_date") or None
        self.priority = d.get("priority")
        self.status = "active"

    def days_until_due(self, day: date) -> Optional[int]:
        """Days from *day* to the due date.

        Args:
            day (date): The day to count from.

        Returns:
            Optional[int]: Negative when overdue, or None when the goal has no due date.
        """
        if not self.due_date:
            return None
        try:
            return (date.fromisoformat(str(self.due_date)[:10]) - day).days
        except ValueError:
            return None


class HabitView:
    """One habit from Artemis's ``habit_history`` query."""

    def __init__(self, d: dict) -> None:
        """Wrap a habit dict.

        Args:
            d (dict): ``streak`` and ``ends_if_skipped_today``.
        """
        self.streak = int(d.get("streak") or 0)
        self._ends = bool(d.get("ends_if_skipped_today"))

    def streak_ends_if_skipped_today(self, today: date, default_grace: int = 0) -> bool:
        """Whether skipping today breaks the streak (Artemis has already worked it out for today).

        Args:
            today (date): Unused.
            default_grace (int): Unused. Defaults to ``0``.

        Returns:
            bool: True if so.
        """
        return self._ends


class _GoalTracker:
    """``tracker``-shaped wrapper over the goals and habits queries."""

    def __init__(self, queries: Any) -> None:
        """Bind to a module's query port.

        Args:
            queries (Any): Chronos's ``queries`` port.
        """
        self._queries = queries

    def get_goals(self) -> dict:
        """Return active goals by name.

        Returns:
            dict: Goal name to :class:`GoalView`.
        """
        rows = self._queries.ask("artemis", "active_goals", {}, default=[]) or []
        return {g["name"]: GoalView(g) for g in rows if isinstance(g, dict) and g.get("name")}

    def get_habits(self) -> dict:
        """Return habits by name. The week planner asks for them to warn about a streak that ends today.

        Returns:
            dict: Habit name to :class:`HabitView`.
        """
        rows = self._queries.ask("artemis", "habit_history", {}, default=None)
        return {n: HabitView(h) for n, h in rows.items() if isinstance(h, dict)} if isinstance(rows, dict) else {}


class GoalsSource:
    """Goals from Artemis's ``active_goals`` query, shaped like the Artemis engine."""

    def __init__(self, queries: Any) -> None:
        """Bind to a module's query port.

        Args:
            queries (Any): Chronos's ``queries`` port.
        """
        self.tracker = _GoalTracker(queries)
