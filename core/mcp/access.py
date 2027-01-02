"""
core/mcp/access.py

Which of Hestia's abilities an app may use. Nothing of yours is open at the start; you open one module at a time.

    open     calculators and public facts (``core/aide.py``); every app may use them
    sealed   an app can calculate with what the module says, but gets only a yes/no or the size of a number (``script.py``)
    masked   an app reads what the module says, with tokens for names, contacts, places and numbers (``veil.py``)
    asks     changes something; each single one waits for your yes, which you give to Hestia and not to the app
    closed   everything else
"""
from __future__ import annotations

import re
import threading
import time
from typing import Optional

from core.aide import TOOLS

LEVELS = ("closed", "sealed", "masked")
#: Modules that are never opened: what protects you, your pictures, and Hestia's own settings.
NEVER = frozenset({"soteria", "iris", "core", "hestia", "hecate"})
#: Abilities that stay closed even in an open module, because they decide what may be done, or run what somebody wrote.
_NOT = re.compile(r"run_code|run_simulation|serial|screen_do|take_over|_rule|policy|safety|permission|approve|password|secret|vault|token|key|unlock|privacy|knowledge_map|search_all|forget|wipe|erase|factory|maker_(?:build|use)|repo(?:_|$)|code_review|mail_code|sbom|agent|team(?:_|$)|workflow|routine")
#: Besides core.aide.TOOLS: mathematics, reference and public facts about something that the app names itself. None of them looks at your things.
OPEN = frozenset("""
    hephaestus_eng_calc hephaestus_fluids_calc hephaestus_mfg_calc hephaestus_unit_convert hephaestus_material_info hephaestus_uncertainty hephaestus_optimize_design
    hephaestus_mesh_convergence hephaestus_control hephaestus_simulate hephaestus_vibration hephaestus_robot_arm hephaestus_drone hephaestus_reliability hephaestus_crystal
    hephaestus_orc hephaestus_sco2 hephaestus_combined_cycle hephaestus_root_locus ares_compare_criteria
    hephaestus_stack_overflow hephaestus_tech_news get_time get_date get_holiday chronos_convert_time chronos_date_math chronos_on_this_day chronos_space
    get_weather chronos_air_quality chronos_sun_times chronos_forecasts_agree chronos_earthquakes ares_decision_value ares_pairwise_ranking ares_update_belief ares_game_theory
    pluto_convert_currency pluto_bank_branch pluto_mandi_price athena_equation athena_venues athena_datasets metis_other_words orpheus_scan_meter orpheus_find_rhymes
    dionysus_book dionysus_anime dionysus_game_lookup dionysus_sport dionysus_trending dionysus_podcast dionysus_party_quantities dionysus_roll
    demeter_dough demeter_cooking_time demeter_rescue demeter_in_season charon_pin_code charon_live_flight""".split())
#: Those of the open ones that are worked out on this computer. Everything else may ask a service, so nothing private goes into it.
LOCAL = frozenset("""
    hephaestus_eng_calc hephaestus_fluids_calc hephaestus_mfg_calc hephaestus_unit_convert hephaestus_material_info hephaestus_uncertainty hephaestus_optimize_design hephaestus_mesh_convergence
    hephaestus_control hephaestus_simulate hephaestus_vibration hephaestus_robot_arm hephaestus_drone hephaestus_reliability hephaestus_math hephaestus_fatigue_life hephaestus_check_units
    hephaestus_fluid_state hephaestus_optimise hephaestus_sensitivity hephaestus_linkage hephaestus_cycle hephaestus_orc hephaestus_sco2 hephaestus_combined_cycle hephaestus_root_locus ares_compare_criteria hephaestus_moist_air hephaestus_heat_exchanger hephaestus_battery_pack
    hephaestus_sum hephaestus_gear_train hephaestus_circuit hephaestus_resistor get_time get_date chronos_convert_time chronos_date_math ares_decision_value ares_pairwise_ranking ares_update_belief ares_game_theory athena_equation orpheus_scan_meter orpheus_find_rhymes
    dionysus_party_quantities dionysus_roll demeter_dough demeter_cooking_time demeter_rescue demeter_in_season demeter_convert demeter_food_safety""".split())
#: Without a place they speak about your home, so they need one.
PLACED = frozenset({"get_weather", "chronos_air_quality", "chronos_sun_times", "chronos_forecasts_agree", "chronos_earthquakes", "pluto_mandi_price"})
#: Abilities that belong to another part than the module that carries them out: your calendar is read through the mail module.
_PART = {**dict.fromkeys(("list_events", "create_event", "update_last_event", "delete_events", "check_schedule_gaps", "find_meeting_slot", "book_meeting_slot", "hermes_meeting_load", "hermes_next_event", "hermes_am_i_free", "hermes_move_event", "hermes_cancel_event"), "chronos"),
         **dict.fromkeys(("todoist_list_tasks", "todoist_add_task", "todoist_complete_task", "todoist_prioritize"), "artemis")}
DAILY = 40                                                            # answers about sealed values, for each app and module
#: What people call a module.
WORDS: dict[str, str] = {"calendar": "chronos", "reminders": "chronos", "reminder": "chronos", "alarms": "chronos", "time": "chronos", "mail": "hermes", "email": "hermes", "emails": "hermes", "messages": "hermes", "money": "pluto", "finances": "pluto",
                         "expenses": "pluto", "spending": "pluto", "budget": "pluto", "health": "apollo", "sleep": "apollo", "fitness": "apollo", "tasks": "artemis", "to do list": "artemis", "to-do list": "artemis", "goals": "artemis",
                         "habits": "artemis", "notes": "mnemosyne", "memory": "mnemosyne", "papers": "athena", "documents": "athena", "files": "athena", "laptop": "tethys", "computer": "tethys", "home": "aeolus", "lights": "aeolus", "kitchen": "demeter",
                         "recipes": "demeter", "shopping list": "demeter", "trips": "charon", "travel": "charon", "entertainment": "dionysus", "music": "dionysus", "writing": "metis", "studio": "orpheus", "engineering": "hephaestus", "web": "prometheus",
                         "decisions": "ares", "forecasts": "oracle"}


def part(intent: str) -> str:
    """The part of Hestia whose setting counts for an ability.

    Args:
        intent (str): The ability.

    Returns:
        str: A module's name.
    """
    from modules.hecate.intent_registry import INTENT_MODULE_MAP
    return _PART.get(intent) or INTENT_MODULE_MAP.get(intent, "core")


class Access:
    """What you opened, and how much of it was used today."""

    def __init__(self, config: Optional[dict] = None) -> None:
        """Read the settings.

        Args:
            config (Optional[dict]): The ``mcp_server`` section: ``read`` (module to ``sealed`` or ``masked``) and ``change`` (modules). Optional.
        """
        c = config or {}
        self._read = {str(k).lower(): str(v).lower() for k, v in (c.get("read") or {}).items() if str(v).lower() in LEVELS}
        self._change = {str(m).lower() for m in c.get("change") or []}
        self._used: dict[tuple, int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _book() -> object:
        """Where your words about this are kept.

        Returns:
            object: The book.
        """
        from core.book import book
        return book("hestia")

    def level(self, module: str) -> str:
        """How far a module is open for reading.

        Args:
            module (str): The module.

        Returns:
            str: One of ``LEVELS``; "closed" also when that can't be read.
        """
        if module in NEVER:
            return "closed"
        try:
            said = self._book().one("mcp_access", module) or {}                                       # type: ignore[attr-defined]
        except Exception:
            return "closed"
        return str(said.get("level") or self._read.get(module, "closed"))

    def changes(self, module: str) -> bool:
        """Whether an app may ask for a change in a module.

        Args:
            module (str): The module.

        Returns:
            bool: True if so; you are still asked each time.
        """
        if module in NEVER:
            return False
        try:
            said = self._book().one("mcp_access", module) or {}                                       # type: ignore[attr-defined]
        except Exception:
            return False
        return bool(said["change"]) if said.get("change") is not None else module in self._change

    def set(self, module: str, *, level: Optional[str] = None, change: Optional[bool] = None) -> None:
        """Keep what you decided.

        Args:
            module (str): The module.
            level (Optional[str]): One of ``LEVELS``. Optional.
            change (Optional[bool]): Whether apps may ask for changes. Optional.

        Raises:
            ValueError: For a module that is never opened.
        """
        if module in NEVER:
            raise ValueError("That part stays closed for other apps, whatever anybody says. It protects you, or it holds my own settings")
        new = {k: v for k, v in (("level", level), ("change", change)) if v is not None}
        self._book().put("mcp_access", module, **new)                                                 # type: ignore[attr-defined]

    def right(self, intent: str) -> str:
        """What an app may do with an ability.

        Args:
            intent (str): The ability.

        Returns:
            str: ``open``, ``sealed``, ``masked``, ``asks`` or ``closed``.
        """
        from modules.hecate.intent_registry import risk_for
        if intent in TOOLS or intent in OPEN:
            return "open"
        module = part(intent)
        if module in NEVER or _NOT.search(intent):
            return "closed"
        if risk_for(intent) == "READ":
            return self.level(module)
        return "asks" if self.changes(module) else "closed"

    def charge(self, app: str, modules: frozenset) -> None:
        """Count one answer about sealed values.

        Args:
            app (str): The app.
            modules (frozenset): Whose values they are; a masked module costs nothing.

        Raises:
            PermissionError: When today's answers are used up.
        """
        day = time.strftime("%Y-%m-%d")
        with self._lock:
            todo = [(day, app, m) for m in modules if self.level(m) != "masked"]
            if any(self._used.get(k, 0) >= DAILY for k in todo):
                raise PermissionError(f"Today's {DAILY} answers about sealed values are used up. More of them would give the values away. The owner can open the module for reading instead")
            self._used = {k: n for k, n in self._used.items() if k[0] == day}
            for k in todo:
                self._used[k] = self._used.get(k, 0) + 1
