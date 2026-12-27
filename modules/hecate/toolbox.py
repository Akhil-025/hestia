"""
modules/hecate/toolbox.py

Which of Hestia's abilities could help with a goal. Hecate already knows which module answers a request; the toolbox
turns that round for the agent (``core/agent.py``): given a goal in your words, it ranks every ability.

The ranking is BM25 over each ability's name and its example phrases, plus a nudge from experience: an ability that
helped with similar goals before rises, and one that failed sinks (a Beta average, so a few tries never dominate).
"""
from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import yaml

from modules.hecate.intent_registry import ALL_INTENTS, module_for_intent, risk_for

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
_STOP = set("january february march april may june july august september october november december monday tuesday wednesday thursday friday saturday sunday today tomorrow a an the my me i is are do does did to for of in on at and or with it this that what how can could should would be "
            "you your please help want need have has will if so get make".split())
#: Abilities the agent must not call: itself, conversation, and Hestia's own switches.
_NEVER = {"chat", "clarify_intent", "conference", "undo_last", "report_mistake", "what_if", "answer_quiz", "save_name"}
_NEVER_PREFIX = ("agent_", "team_", "plan_", "plans_", "autonomy_", "attention_", "rule_", "shortcut_")
#: Abilities that only calculate or look things up, though the registry's cautious default files them as changes. The agent
#: may run these on its own. tests/test_agent.py runs Pluto's against a filled ledger and checks that nothing in it changes.
LOOKS = frozenset("""
apollo_burnout_check apollo_suggest_exercise attention_inbox daily_score data_inventory system_health hermes_meeting_load weather_plan weekly_focus
weekly_habit_review todoist_prioritize quiz_performance graph_connections orpheus_writing_progress prometheus_price_history
pluto_advance_tax pluto_altman_z pluto_analyze_asset pluto_balance_sheet pluto_behaviour_check pluto_beneish_m pluto_bond_calc pluto_bond_ladder
pluto_bucket_plan pluto_budget_rule pluto_cagr pluto_can_i_afford pluto_capital_gains_other pluto_capital_gains_tax pluto_comparable_valuation
pluto_concentration_check pluto_convert_currency pluto_correlation_check pluto_counterfactual pluto_credit_card_cost pluto_credit_loss pluto_ctc_to_inhand
pluto_dcf_valuation pluto_debt_payoff pluto_debt_sustainability pluto_deposit_insurance_check pluto_doubling_time pluto_dupont_analysis pluto_earnings_quality
pluto_emergency_fund pluto_emi_calculator pluto_epf_calc pluto_esop_tax pluto_fcf_analysis pluto_fd_calc pluto_fi_progress pluto_financial_health
pluto_financial_review pluto_fire_number pluto_forecast_spending pluto_gratuity pluto_hra_exemption pluto_human_capital pluto_inflation_drag
pluto_insurance_need pluto_job_loss_runway pluto_lifestyle_inflation pluto_liquidity_check pluto_loan_balance pluto_loan_prepayment pluto_loss_setoff
pluto_market_regime pluto_monte_carlo pluto_net_worth pluto_nps_calc pluto_opportunity_cost pluto_performance_attribution pluto_piotroski_f pluto_ppf_calc
pluto_prepay_or_invest pluto_price_forecast pluto_property_cost pluto_rate_shock pluto_real_return pluto_recovery_time pluto_recurring_expenses
pluto_reinvestment_relief pluto_rent_vs_buy pluto_retirement_plan pluto_reverse_dcf pluto_reverse_stress_test pluto_risk_contribution pluto_risk_dashboard
pluto_risk_limits_check pluto_roic_wacc pluto_safe_to_spend pluto_safe_withdrawal pluto_scenario_plan pluto_sensitivity_analysis pluto_sip_vs_lumpsum
pluto_step_up_sip pluto_stress_test pluto_suggest_budgets pluto_swp_plan pluto_tail_risk pluto_target_plan pluto_target_probability
pluto_tax_aware_sell pluto_tax_saving_headroom pluto_tbill_yield pluto_unusual_spending pluto_valuation_ratios pluto_value_at_risk pluto_volatility_forecast
pluto_wealth_simulation pluto_xirr pluto_yield_curve
""".split())
#: Web lookups, which the agent may use on its own only when ``agent.web`` is on: a search can carry your words out.
WEB = frozenset({"prometheus_search_web", "prometheus_ask_web", "prometheus_fact_check",
                 "prometheus_page_past", "prometheus_page_changes", "prometheus_site_built", "prometheus_terms", "prometheus_link_expand", "prometheus_shop_check", "prometheus_opinions", "prometheus_best_price", "prometheus_news_sources", "prometheus_deep_research"})
#: Words people use for a goal, with the words the abilities use.
_ALIKE = {"money": "spend budget bills afford savings", "afford": "spend cash flow savings budget", "fit": "readiness training workout health", "energy": "readiness sleep", "busy": "free calendar reminders", "time": "free calendar schedule", "finish": "goals pace project track", "trip": "travel itinerary flight", "holiday": "travel trip", "tired": "sleep readiness", "health": "sleep workout mood",
          "exam": "study quiz review", "job": "career decision", "laptop": "windows disk", "week": "calendar reminders tasks", "house": "home lights energy",
          "email": "inbox mail", "meeting": "calendar", "thesis": "goals pace writing", "design": "beam stress material cad"}


def _words(text: str) -> list[str]:
    """Words that carry meaning, cut to a rough stem.

    Args:
        text (str): Any text.

    Returns:
        list[str]: Words that carry meaning, cut to a rough stem.
    """
    out = []
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        if w not in _STOP:
            out.append(re.sub(r"(?:ing|ed|es|s)$", "", w) if len(w) > 4 else w)
    return out


class Toolbox:
    """Ranks abilities for a goal."""

    def __init__(self, examples: Optional[dict[str, list[str]]] = None, path: Optional[str] = None, web: bool = False) -> None:
        """Index the abilities.

        Args:
            examples (Optional[dict[str, list[str]]]): Intent -> example phrases; read from the NLU examples when omitted.
                Optional.
            path (Optional[str]): Where experience is kept; memory only when omitted. Optional.
            web (bool): Whether web searches count as looking. Defaults to ``False``.
        """
        self.details: dict[str, list[str]] = {}
        self.examples = examples if examples is not None else self._read_examples()
        self._path, self.web = Path(path) if path else None, bool(web)
        self._past: dict[str, list[float]] = {}
        if self._path and self._path.exists():
            try:
                self._past = {k: [float(v[0]), float(v[1])] for k, v in json.loads(self._path.read_text(encoding="utf-8")).items()}
            except (OSError, ValueError, TypeError, IndexError):
                logger.warning("The record of which abilities helped is unreadable; starting a new one.")
        self._docs = {i: Counter(_words(i.replace("_", " ")) * 2 + _words(" ".join(p[:6]))) for i, p in self.examples.items() if self.allowed(i)}
        self._df = Counter(w for d in self._docs.values() for w in d)
        self._mean = sum(sum(d.values()) for d in self._docs.values()) / max(1, len(self._docs))

    def _read_examples(self) -> dict[str, list[str]]:
        """Example phrases for every ability, and in ``details`` the names of the values each one takes.

        Returns:
            dict[str, list[str]]: Intent -> phrases.
        """
        out: dict[str, list[str]] = {i: [] for i in ALL_INTENTS}
        for f in ("nlu_examples.yaml", "nlu_examples_extra.yaml"):
            p = _ROOT / "config" / f
            if p.exists():
                for e in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("examples", []):
                    if e.get("intent") in out:
                        out[e["intent"]].append(str(e.get("utterance") or ""))
                        have = self.details.setdefault(e["intent"], [])
                        have += [k for k in (e.get("entities") or {}) if k not in have]
        return out

    @staticmethod
    def allowed(intent: str) -> bool:
        """Whether the agent may use an ability at all.

        Args:
            intent (str): The registry name.

        Returns:
            bool: False for conversation and for Hestia's own switches.
        """
        return intent not in _NEVER and not intent.startswith(_NEVER_PREFIX)

    def risk(self, intent: str) -> Optional[str]:
        """Whether an ability only looks or changes something, as far as the agent is concerned.

        Args:
            intent (str): The registry name.

        Returns:
            Optional[str]: ``READ``, another risk class, or None for an unknown name.
        """
        if intent not in ALL_INTENTS:
            return None
        return "READ" if intent in LOOKS or self.web and intent in WEB else risk_for(intent)

    def rank(self, goal: str, k: int = 20, modules: Optional[Iterable[str]] = None) -> list[dict]:
        """The abilities most likely to help.

        Args:
            goal (str): What you want.
            k (int): How many. Defaults to ``20``.
            modules (Optional[Iterable[str]]): Only these modules. Optional.

        Returns:
            list[dict]: ``intent``, ``module``, ``example``, ``details``, ``risk`` and ``score``, best first.
        """
        q = Counter(_words(goal))
        for w, more in _ALIKE.items():
            if re.search(rf"\b{w}", goal.lower()):
                for x in _words(more):
                    q[x] = max(q[x], 0.5)               # type: ignore[assignment]
        n, only, rows = len(self._docs), set(modules or ()), []
        for intent, doc in self._docs.items():
            if only and module_for_intent(intent) not in only:
                continue
            size, s = sum(doc.values()), 0.0
            for w, weight in q.items():
                f = doc.get(w, 0)
                if f:
                    s += weight * math.log(1 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5)) * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * size / self._mean))
            if s > 0:
                rows.append((s * (0.6 + 0.8 * self.trust(intent)), intent))
        rows.sort(key=lambda r: (-r[0], r[1]))
        if not only:                                       # a goal usually touches several modules, so none may fill the list
            seen, some, rest = Counter(), [], []
            for r in rows:
                m = module_for_intent(r[1])
                seen[m] += 1
                (some if seen[m] <= 5 else rest).append(r)
            rows = some + rest
        return [{"intent": i, "module": module_for_intent(i), "example": next(iter(self.examples.get(i) or []), i.replace("_", " ")), "details": self.details.get(i, [])[:6], "risk": self.risk(i), "score": round(s, 3)} for s, i in rows[:k]]

    def plain(self, text: str) -> tuple[str, str]:
        """The lookup that a short request names outright, for when no language model is there to read it.

        Args:
            text (str): Such as "check my reminders".

        Returns:
            tuple[str, str]: The ability and the wording it understands; both empty when it isn't clear.
        """
        verbs = {"check", "tell", "show", "read", "list", "look", "give", "see"}
        want = set(_words(text)) - verbs
        best: tuple[float, str, str] = (0.49, "", "")
        for t in self.rank(text, 6) if want and len(text.split()) < 8 else []:
            name = set(_words(re.sub(rf"^{t['module']}_", "", t["intent"]).replace("_", " "))) - verbs
            said = set(_words(t["example"])) - verbs
            if t["risk"] != "READ" or not want <= name | said or name != want and not said <= want:
                continue
            fit = len(want & name) / max(1, len(want | name)) + (0.5 if said <= want else 0)
            if fit > best[0]:
                best = (fit, t["intent"], t["example"] if said and said <= want else text)
        return best[1], best[2]

    def trust(self, intent: str) -> float:
        """How often an ability helped, from 0 to 1; 0.5 when never tried.

        Args:
            intent (str): The registry name.

        Returns:
            float: The average.
        """
        good, bad = self._past.get(intent, (0.0, 0.0))
        return (good + 2) / (good + bad + 4)

    def learn(self, intent: str, helped: bool) -> None:
        """Remember whether an ability gave something useful. Older experience fades.

        Args:
            intent (str): The registry name.
            helped (bool): Whether it did.
        """
        good, bad = self._past.get(intent, [0.0, 0.0])
        self._past[intent] = [good * 0.97 + (1 if helped else 0), bad * 0.97 + (0 if helped else 1)]
        if self._path:
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._path.write_text(json.dumps(self._past), encoding="utf-8")
            except OSError:
                logger.warning("Couldn't save which abilities helped.", exc_info=True)
