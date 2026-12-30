"""

modules/pluto/engine.py
PlutoEngine coordinator with dependency injection and health checks.

"""


from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from modules.base import BaseModule

from .config import PlutoConfig
from .db import DatabaseManager
from .personal_finance import PersonalFinanceManager, _err
from .market_intelligence import MarketIntelligenceManager
from .portfolio import PortfolioOptimizer
from .backtest import StrategyBacktester
from .forecasting import SpendForecaster
from .llm_client import LLMClient
from .health import HealthChecker
from .metrics import MetricsCollector, track_metrics
from .logging_config import get_logger, correlation_id_var
from .planning import PlanningManager
from .fpwm import FPWMManager
from .wealth import WealthManager
from .everyday import EverydayManager
from .risk import RiskManager
from .fixed_income import FixedIncomeManager
from .fundamentals import FundamentalsManager
from .quant import QuantManager
from .lifeplan import LifePlanManager
from .rebalance import RebalanceAdvisor
from .receipts import ReceiptIngestor
from .holding_explainer import HoldingExplainer, fetch_news
from .networth import NetWorth, base_code
from .brokers import BrokerSync
from .alerts import PriceAlerts
from .market_data import fetch_price_history
from .market_data import configure_retry, retry_settings
from .throttle import MONITOR

logger = get_logger(__name__)


# Institutional analytics intents, one set per manager (see PlutoEngine._ANALYTICS_OWNERS). Kept at module
# level, with names that cannot collide with the engine's own *_INTENTS sets, so tests can read them statically.
_FIXED_INCOME_ANALYTICS: frozenset[str] = frozenset({  # owned by self.fixed_income
    "bond_calc",
    "tbill_yield",
    "add_bond",
    "list_bonds",
    "remove_bond",
    "rate_shock",
    "bond_ladder",
    "credit_loss",
    "compare_post_tax_yield",
    "yield_curve",
    "deposit_insurance_check",
})
_FUNDAMENTALS_ANALYTICS: frozenset[str] = frozenset({  # owned by self.fundamentals
    "dcf_valuation",
    "reverse_dcf",
    "comparable_valuation",
    "dupont_analysis",
    "altman_z",
    "piotroski_f",
    "beneish_m",
    "roic_wacc",
    "fcf_analysis",
    "earnings_quality",
    "debt_sustainability",
})
_QUANT_ANALYTICS: frozenset[str] = frozenset({  # owned by self.quant
    "price_forecast",
    "volatility_forecast",
    "market_regime",
    "cointegration_check",
    "optimize_allocation",
    "efficient_frontier",
    "tail_risk",
})
_LIFEPLAN_ANALYTICS: frozenset[str] = frozenset({  # owned by self.lifeplan
    "wealth_simulation",
    "safe_withdrawal",
    "human_capital",
    "job_loss_runway",
    "prepay_or_invest",
    "opportunity_cost",
    "inflation_drag",
    "lifestyle_inflation",
    "counterfactual",
    "behaviour_check",
    "log_decision",
    "review_decisions",
    "tax_aware_sell",
    "reverse_stress_test",
    "recovery_time",
    "sensitivity_analysis",
})


class PlutoEngine(BaseModule):
    """
    Coordinator module routing to personal finance and market intelligence subsystems.
    """
    SKILLS = "modules.pluto.skills"

    name = "pluto"
    QUERIES = {"month_spending": "query_month_spending", "bills_due": "query_bills_due",
               "spend_spike": "query_spend_spike", "budget_left": "query_budget_left",
               "daily_spending": "query_daily_spending", "receipt_look": "query_receipt_look"}
    EVENT_SUBSCRIPTIONS = {"receipt.detected": "on_receipt_detected"}

    _PF_INTENTS: frozenset[str] = frozenset({
        # What autopilot would propose today (modules/pluto/autopilot.py); proposals never act alone.
        "autopilot_review",
        "log_expense",
        "get_budget_summary",
        "track_investment",
        "spending_report",
        "convert_currency",
        "company_lookup",
    })

    _PF_INTENT_ALIASES: dict[str, str] = {
        # Savings targets: Pluto's money targets (goals are Artemis's).
        "add_target": "add_goal",
        "remove_target": "remove_goal",
        "target_status": "goal_status",
        "target_contribute": "goal_contribute",
        "target_plan": "goal_plan",
        "target_probability": "goal_probability",
        "spend": "log_expense",
        "spent": "log_expense",
        "add_expense": "log_expense",
        "log_spend": "log_expense",
        "log_spending": "log_expense",
        "track_expense": "log_expense",
        "record_expense": "log_expense",
        "budget": "get_budget_summary",
        "get_budget": "get_budget_summary",
        "budget_check": "get_budget_summary",
        "check_budget": "get_budget_summary",
        "add_investment": "track_investment",
        "log_investment": "track_investment",
        "investment": "track_investment",
        "report": "spending_report",
        "get_report": "spending_report",
        "expense_report": "spending_report",
        "convert": "convert_currency",
        "currency_convert": "convert_currency",
        "fx": "convert_currency",
        "company_info": "company_lookup",
        "lookup_company": "company_lookup",
        "sec_lookup": "company_lookup",
    }

    _MI_INTENTS: frozenset[str] = frozenset({
        "analyze_asset"
    })

    # Quant/ML features (portfolio.py, backtest.py, forecasting.py,
    # advisor_agent.py) — separate from _PF_INTENTS/_MI_INTENTS because
    # they operate on different backing managers (self.portfolio_optimizer,
    # self.backtester, self.forecaster, self.advisor) rather than
    # pf_manager/mi_manager.
    _QUANT_INTENTS: frozenset[str] = frozenset({
        "optimize_portfolio",
        "backtest_strategy",
        "forecast_spending",
        "financial_advisor_chat",
    })

    # Planning features (modules/pluto/planning.py): budgets, subscriptions,
    # safe-to-spend, health score, scenarios, tax export. They read the same
    # local SQLite tables as pf_manager, through self.planner.
    _PLAN_INTENTS: frozenset[str] = frozenset({
        "set_budget",
        "budget_status",
        "recurring_expenses",
        "safe_to_spend",
        "set_income",
        "financial_health",
        "scenario_plan",
        "export_tax",
    })

    # Everyday tools (modules/pluto/everyday.py): bills, IOUs, splits, affordability, India calculators.
    _EVERYDAY_INTENTS: frozenset[str] = frozenset({
        "add_bill",
        "list_bills",
        "remove_bill",
        "bill_paid",
        "split_bill",
        "add_iou",
        "list_ious",
        "settle_iou",
        "balance_sheet",
        "fi_progress",
        "can_i_afford",
        "credit_card_cost",
        "fd_calc",
        "ctc_to_inhand",
        "gratuity",
        "epf_calc",
        "advance_tax",
        "suggest_budgets",
        "unusual_spending",
    })

    _EVERYDAY_INTENT_ALIASES: dict[str, str] = {
        "my_bills": "list_bills",
        "bills": "list_bills",
        "pay_bill": "bill_paid",
        "paid_bill": "bill_paid",
        "ious": "list_ious",
        "who_owes_me": "list_ious",
        "affordability": "can_i_afford",
        "fd": "fd_calc",
        "rd": "fd_calc",
        "take_home": "ctc_to_inhand",
        "fi_status": "fi_progress",
        "minimum_due": "credit_card_cost",
        "advance_tax_due": "advance_tax",
        "budget_suggestions": "suggest_budgets",
        "odd_spending": "unusual_spending",
    }

    # Wealth tools (modules/pluto/wealth.py): growth, drawdown, debt, tax, schemes,
    # property, risk profile, goals, valuation and the review scorecard.
    _WEALTH_INTENTS: frozenset[str] = frozenset({
        "cagr",
        "doubling_time",
        "step_up_sip",
        "sip_vs_lumpsum",
        "swp_plan",
        "loan_balance",
        "loan_prepayment",
        "add_loan",
        "list_loans",
        "remove_loan",
        "debt_payoff",
        "hra_exemption",
        "capital_gains_tax",
        "tax_saving_headroom",
        "ppf_calc",
        "nps_calc",
        "rent_vs_buy",
        "property_cost",
        "risk_profile",
        "budget_rule",
        "add_goal",
        "goal_status",
        "goal_contribute",
        "remove_goal",
        "valuation_ratios",
        "financial_review",
        "xirr",
        "esop_tax",
        "capital_gains_other",
        "reinvestment_relief",
        "loss_setoff",
    })

    _WEALTH_INTENT_ALIASES: dict[str, str] = {
        "sip_step_up": "step_up_sip",
        "swp": "swp_plan",
        "prepay_loan": "loan_prepayment",
        "loan_prepay": "loan_prepayment",
        "capital_gains": "capital_gains_tax",
        "ltcg": "capital_gains_tax",
        "section_80c": "tax_saving_headroom",
        "ppf": "ppf_calc",
        "nps": "nps_calc",
        "rent_or_buy": "rent_vs_buy",
        "my_loans": "list_loans",
        "my_goals": "goal_status",
        "financial_checkup": "financial_review",
        "money_review": "financial_review",
        "budget_50_30_20": "budget_rule",
        "pe_ratio": "valuation_ratios",
        "portfolio_return": "xirr",
        "esop": "esop_tax",
        "property_gains": "capital_gains_other",
        "gold_gains": "capital_gains_other",
        "debt_fund_tax": "capital_gains_other",
        "section_54": "reinvestment_relief",
        "section_54ec": "reinvestment_relief",
        "capital_gains_bonds": "reinvestment_relief",
        "set_off_losses": "loss_setoff",
        "carry_forward_loss": "loss_setoff",
    }

    # FPWM-course calculators (modules/pluto/fpwm.py): emergency fund, EMI, tax
    # regimes, goals, insurance cover, retirement/FIRE. Routed through self.fpwm.
    # Aladdin-style portfolio risk (modules/pluto/risk.py): VaR, stress tests, Monte Carlo, goal odds, correlation,
    # concentration, risk contribution, attribution, liquidity and risk limits. Routed through self.risk.
    _RISK_INTENTS: frozenset[str] = frozenset({
        "risk_dashboard",
        "value_at_risk",
        "stress_test",
        "monte_carlo",
        "goal_probability",
        "correlation_check",
        "concentration_check",
        "risk_contribution",
        "performance_attribution",
        "liquidity_check",
        "set_risk_limits",
        "risk_limits_check",
        "risk_report",
    })

    _RISK_INTENT_ALIASES: dict[str, str] = {
        "portfolio_risk": "risk_dashboard",
        "risk_summary": "risk_dashboard",
        "var": "value_at_risk",
        "expected_shortfall": "value_at_risk",
        "scenario_analysis": "stress_test",
        "crash_test": "stress_test",
        "simulate_portfolio": "monte_carlo",
        "goal_odds": "goal_probability",
        "diversification_check": "correlation_check",
        "liquidity_ladder": "liquidity_check",
        "risk_limits": "risk_limits_check",
        "risk_export": "risk_report",
    }

    # Institutional analytics, each owned by one manager (intent -> attribute on the engine):
    # fixed_income.py (bonds, G-Secs, T-bills, deposits), fundamentals.py (company analysis), quant.py (forecasting,
    # regimes, portfolio construction) and lifeplan.py (financial digital twin and decision tools).
    _ANALYTICS_INTENTS: set[str] = (
        _FIXED_INCOME_ANALYTICS | _FUNDAMENTALS_ANALYTICS | _QUANT_ANALYTICS | _LIFEPLAN_ANALYTICS
    )
    # intent -> name of the engine attribute (manager) that handles it
    _ANALYTICS_OWNERS: dict[str, str] = {
        **{i: "fixed_income" for i in _FIXED_INCOME_ANALYTICS},
        **{i: "fundamentals" for i in _FUNDAMENTALS_ANALYTICS},
        **{i: "quant" for i in _QUANT_ANALYTICS},
        **{i: "lifeplan" for i in _LIFEPLAN_ANALYTICS},
    }

    _ANALYTICS_INTENT_ALIASES: dict[str, str] = {
        "bond_yield": "bond_calc",
        "ytm": "bond_calc",
        "bond_duration": "bond_calc",
        "my_bonds": "list_bonds",
        "interest_rate_shock": "rate_shock",
        "rbi_rate_change": "rate_shock",
        "expected_credit_loss": "credit_loss",
        "post_tax_yield": "compare_post_tax_yield",
        "dicgc_check": "deposit_insurance_check",
        "dcf": "dcf_valuation",
        "intrinsic_value": "dcf_valuation",
        "peer_valuation": "comparable_valuation",
        "z_score": "altman_z",
        "f_score": "piotroski_f",
        "m_score": "beneish_m",
        "wacc": "roic_wacc",
        "forecast_price": "price_forecast",
        "garch": "volatility_forecast",
        "regime_detection": "market_regime",
        "pairs_check": "cointegration_check",
        "hrp": "optimize_allocation",
        "risk_parity": "optimize_allocation",
        "black_litterman": "optimize_allocation",
        "digital_twin": "wealth_simulation",
        "life_simulation": "wealth_simulation",
        "swr": "safe_withdrawal",
        "unemployment_runway": "job_loss_runway",
        "loan_vs_invest": "prepay_or_invest",
        "decision_journal": "review_decisions",
        "bias_check": "behaviour_check",
        "what_if_i_had": "counterfactual",
        "tax_loss_harvest_sell": "tax_aware_sell",
    }

    _FPWM_INTENTS: frozenset[str] = frozenset({
        "set_profile",
        "emergency_fund",
        "real_return",
        "emi_calculator",
        "compare_tax_regimes",
        "goal_plan",
        "insurance_need",
        "retirement_plan",
        "fire_number",
        "bucket_plan",
    })

    # intent -> FPWMManager method, where the names differ.
    _FPWM_METHODS: dict[str, str] = {"emi_calculator": "emi", "compare_tax_regimes": "tax_regime"}

    _FPWM_INTENT_ALIASES: dict[str, str] = {
        "emi": "emi_calculator",
        "loan_emi": "emi_calculator",
        "tax_regime": "compare_tax_regimes",
        "old_vs_new_regime": "compare_tax_regimes",
        "emergency_corpus": "emergency_fund",
        "life_cover": "insurance_need",
        "retirement_corpus": "retirement_plan",
        "retirement_planning": "retirement_plan",
        "fire": "fire_number",
        "financial_independence": "fire_number",
        "inflation_adjusted_return": "real_return",
        "save_profile": "set_profile",
    }

    # Additions. Same split as above: they need their own
    # helpers (self.rebalancer, self.receipts, self.explainer) or the monitor.
    _EXTRA_INTENTS: frozenset[str] = frozenset({
        "backtest_sweep",
        "explain_holding",
        "explain_quant_score",
        "set_target_allocation",
        "rebalance_portfolio",
        "log_receipt",
        "data_source_status",
        "sync_broker",
        "set_price_alert",
        "set_holding_currency",
        "net_worth",
    })

    _EXTRA_INTENT_ALIASES: dict[str, str] = {
        "sweep_backtest": "backtest_sweep",
        "parameter_sweep": "backtest_sweep",
        "backtest_sweeps": "backtest_sweep",
        "explain_asset": "explain_holding",
        "explain_position": "explain_holding",
        "explain_stock": "explain_holding",
        "quant_score_breakdown": "explain_quant_score",
        "explain_score": "explain_quant_score",
        "set_targets": "set_target_allocation",
        "target_allocation": "set_target_allocation",
        "rebalance": "rebalance_portfolio",
        "rebalancing": "rebalance_portfolio",
        "receipt": "log_receipt",
        "scan_receipt": "log_receipt",
        "add_receipt": "log_receipt",
        "api_status": "data_source_status",
        "throttle_status": "data_source_status",
        "market_data_status": "data_source_status",
        "broker_sync": "sync_broker",
        "sync_zerodha": "sync_broker",
        "sync_holdings": "sync_broker",
        "price_alert": "set_price_alert",
        "price_alerts": "set_price_alert",
        "networth": "net_worth",
        "total_net_worth": "net_worth",
        "set_currency": "set_holding_currency",
    }

    _QUANT_INTENT_ALIASES: dict[str, str] = {
        "optimise_portfolio": "optimize_portfolio",
        "portfolio_optimization": "optimize_portfolio",
        "backtest": "backtest_strategy",
        "run_backtest": "backtest_strategy",
        "forecast_expenses": "forecast_spending",
        "predict_spending": "forecast_spending",
        "spending_forecast": "forecast_spending",
        "ask_pluto": "financial_advisor_chat",
        "finance_advisor": "financial_advisor_chat",
        "ask_financial_advisor": "financial_advisor_chat",
    }

    def __init__(
        self,
        config: Optional[PlutoConfig] = None,
        ollama_cfg: Optional[dict] = None,
        pf_manager: Optional[PersonalFinanceManager] = None,
        mi_manager: Optional[MarketIntelligenceManager] = None,
        llm_client: Optional[LLMClient] = None,
        kimi_client: Optional[Any] = None,
        db_manager: Optional[DatabaseManager] = None,
        metrics: Optional[MetricsCollector] = None,
        portfolio_optimizer: Optional[Any] = None,
        backtester: Optional[Any] = None,
        forecaster: Optional[Any] = None,
        advisor: Optional[Any] = None,
        planner: Optional[Any] = None,
        fpwm: Optional[Any] = None,
        wealth: Optional[Any] = None,
        everyday: Optional[Any] = None,
        rebalancer: Optional[Any] = None,
        receipts: Optional[Any] = None,
        explainer: Optional[Any] = None,
        networth: Optional[Any] = None,
        broker_sync: Optional[Any] = None,
        price_alerts: Optional[Any] = None,
        risk: Optional[Any] = None,
        fixed_income: Optional[Any] = None,
        fundamentals: Optional[Any] = None,
        quant: Optional[Any] = None,
        lifeplan: Optional[Any] = None,
    ) -> None:
        """`ollama_cfg` mirrors the `{host, port, model}` dict every other
        Hestia engine (Apollo, Ares, Orpheus, Dionysus, ...) accepts from
        main.py's shared `laptop_config.yaml` -> `ollama:` section. It's
        merged into `PlutoConfig` here so Pluto stays wired to the same
        Ollama instance as the rest of the app instead of silently falling
        back to its own hardcoded defaults.

        Args:
            config (Optional[PlutoConfig]): Configuration mapping. Optional.
            ollama_cfg (Optional[dict]): Ollama settings (``model``, ``host``, ``port``). Optional.
            pf_manager (Optional[PersonalFinanceManager]): The part of Pluto that does this work;
                made on its own when left out.
            mi_manager (Optional[MarketIntelligenceManager]): The part of Pluto that does this work;
                made on its own when left out.
            llm_client (Optional[LLMClient]): The language model. Optional.
            kimi_client (Optional[Any]): The language model in the cloud, if you have one. Optional.
            db_manager (Optional[DatabaseManager]): The money database. Optional.
            metrics (Optional[MetricsCollector]): Counts and times the calls. Optional.
            portfolio_optimizer (Optional[Any]): The part of Pluto that does this work; made on its
                own when left out.
            backtester (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            forecaster (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            advisor (Optional[Any]): The money advisor, if there is one. Optional.
            planner (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            fpwm (Optional[Any]): The part of Pluto that does this work; made on its own when left
                out.
            wealth (Optional[Any]): The part of Pluto that does this work; made on its own when left
                out.
            everyday (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            rebalancer (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            receipts (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            explainer (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            networth (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            broker_sync (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
            price_alerts (Optional[Any]): The part of Pluto that does this work; made on its own
                when left out.
            risk (Optional[Any]): The part of Pluto that does this work; made on its own when left
                out.
            fixed_income (Optional[Any]): The part of Pluto that does this work; made on its own
                when left out.
            fundamentals (Optional[Any]): The part of Pluto that does this work; made on its own
                when left out.
            quant (Optional[Any]): The part of Pluto that does this work; made on its own when left
                out.
            lifeplan (Optional[Any]): The part of Pluto that does this work; made on its own when
                left out.
        """
        self.config = config or self._build_config(ollama_cfg)
        self.db_manager = db_manager or DatabaseManager(self.config)
        self.metrics = metrics or MetricsCollector()
        self.llm_client = llm_client or LLMClient(self.config, fallback_llm=kimi_client)

        self.pf_manager = pf_manager or PersonalFinanceManager(
            config=self.config,
            db_manager=self.db_manager,
            llm_client=self.llm_client,
            metrics=self.metrics,
        )
        self.mi_manager = mi_manager or MarketIntelligenceManager(
            config=self.config,
            db_manager=self.db_manager,
            kimi_client=kimi_client,
            llm_client=self.llm_client,
            metrics=self.metrics,
        )

        self.health_checker = HealthChecker(self.config, self.db_manager)

        # Quant/ML features. These read from pf_manager.db (the local
        # SQLite investments/expenses tables) rather than db_manager's
        # Postgres/Redis/Qdrant stack, matching the local-first scope
        # described in each module's docstring.
        self.portfolio_optimizer = portfolio_optimizer or PortfolioOptimizer(
            db=self.pf_manager.db, currency=self.config.currency
        )
        self.backtester = backtester or StrategyBacktester()
        self.forecaster = forecaster or SpendForecaster(
            db=self.pf_manager.db, currency=self.config.currency
        )
        # The advisor pulls in langchain_core, so it is built on first use
        # (see the ``advisor`` property) unless one was injected.
        self._advisor: Optional[Any] = advisor

        # getattr: an injected pf_manager stand-in need not have a database.
        db = getattr(self.pf_manager, "db", None)
        self.planner = planner or PlanningManager(
            db=db,
            currency=self.config.currency,
            export_dir=self._export_dir(db),
        )

        self.fpwm = fpwm or FPWMManager(db=db, currency=self.config.currency)
        self.wealth = wealth or WealthManager(db=db, currency=self.config.currency)
        self.everyday = everyday or EverydayManager(db=db, currency=self.config.currency)

        self.rebalancer = rebalancer or RebalanceAdvisor(
            db=db, currency=self.config.currency, price_fn=self._live_price)
        self.receipts = receipts or ReceiptIngestor(
            db=db, currency=self.config.currency, ocr_fn=self._receipt_text,
            category_fn=self._receipt_category, sanitize_fn=self._receipt_sanitize)
        self.explainer = explainer or HoldingExplainer(
            db=db, currency=self.config.currency, price_fn=self._live_price,
            score_fn=self._indicator_score if self._market_db_connected() else None,
            llm=self.llm_client)

        self.networth = networth or NetWorth(
            db=db, base_currency=base_code(self.config.currency), symbol=self.config.currency,
            price_fn=self._live_price, fx_fn=self._fx_rate)
        self.broker_sync = broker_sync or BrokerSync(db=db, symbol=self.config.currency)
        self.price_alerts = price_alerts or PriceAlerts(
            db=db, history_fn=fetch_price_history, news_fn=lambda sym: fetch_news(sym, 5))

        # Aladdin-style risk layer: positions from the investments table, live prices where available, daily
        # history from the same fetcher price alerts use.
        self.risk = risk or RiskManager(
            db=db, currency=self.config.currency, history_fn=fetch_price_history,
            price_fn=self._live_price, export_dir=self._export_dir(db))
        self.fixed_income = fixed_income or FixedIncomeManager(db=db, currency=self.config.currency)
        self.fundamentals = fundamentals or FundamentalsManager(currency=self.config.currency)
        self.quant = quant or QuantManager(self.risk)
        self.lifeplan = lifeplan or LifePlanManager(db=db, risk=self.risk, currency=self.config.currency)

        logger.info("PlutoEngine coordinator initialized.")

    # ---- small adapters over pf_manager / mi_manager (all failure-tolerant) ----

    def _live_price(self, name: str, asset_type: str) -> Optional[float]:
        """Live price via the personal-finance fetcher; None when unavailable.

        Args:
            name (str): Name to use.
            asset_type (str): The kind of investment: share, fund or cryptocurrency.

        Returns:
            Optional[float]: The number.
        """
        try:
            return self.pf_manager._fetch_live_price(name, asset_type).price
        except Exception as e:
            logger.info("live price unavailable for %r: %s", name, e)
            return None

    @staticmethod
    def _fx_rate(src: str, dst: str) -> float:
        """The rate between two currencies.

        Args:
            src (str): Source path or text.
            dst (str): The currency to change into.

        Returns:
            float: The rate between two currencies.
        """
        from core.free_apis import fx_rate
        return fx_rate(src, dst)

    def _receipt_category(self, description: str, amount: float) -> str:
        """Guess the category of a receipt.

        Args:
            description (str): What the money was spent on.
            amount (float): Amount of money.

        Returns:
            str: The category of a receipt.
        """
        return self.pf_manager._infer_category(description, amount)

    def _receipt_sanitize(self, text: str) -> str:
        """Make the text of a receipt safe to store.

        Args:
            text (str): The text to work on.

        Returns:
            str: The text of a receipt safe to store.
        """
        return self.pf_manager._sanitize_input(text)

    def _market_db_connected(self) -> bool:
        """Whether the database for market data is connected.

        Returns:
            bool: True if the database for market data is connected, otherwise False.
        """
        return bool(getattr(self.db_manager, "_pg_pool", None))

    def _indicator_score(self, name: str) -> Optional[dict]:
        """Rate a share by its indicators.

        Args:
            name (str): Name to use.

        Returns:
            Optional[dict]: The rating.
        """
        df = self.mi_manager.fetch_market_data(name.upper().strip())
        return self.mi_manager.generate_quant_score(df)

    def check_risk_alerts(self) -> Optional[str]:
        """Heartbeat hook: a sentence when a portfolio risk limit is breached (once a day, quiet hours respected), else None.

        Returns:
            Optional[str]: The text.
        """
        try:
            text = self.risk.check_alerts()
        except Exception:
            logger.exception("check_risk_alerts failed.")
            return None
        if text:
            self.events.publish("alert.raised", {"text": text, "urgency": "high", "kind": "portfolio_risk",
                                                 "why": "A portfolio risk limit was breached."})
        return text

    def check_price_alerts(self) -> Optional[str]:
        """Heartbeat hook: a sentence about big price moves or risky headlines, else None.

        Never raises; opt-in (silent until set_price_alert has been used).

        Returns:
            Optional[str]: The text.
        """
        try:
            text = self.price_alerts.check()
        except Exception:
            logger.exception("check_price_alerts failed.")
            return None
        if text:
            self.events.publish("alert.raised", {"text": text, "urgency": "high", "kind": "price",
                                                 "why": "A holding or watched ticker moved sharply."})
        return text

    @staticmethod
    def _export_dir(db: Any) -> Optional[Path]:
        """``<folder of pluto.db>/exports``, or None when the db has no real path.

        Args:
            db (Any): Database handle.

        Returns:
            Optional[Path]: The ``Path``.
        """
        raw = getattr(db, "_db_path", None)
        return Path(raw).parent / "exports" if isinstance(raw, (str, Path)) else None

    def check_bill_alerts(self) -> Optional[str]:
        """Heartbeat hook: a sentence about bills due within 3 days or overdue, else None.

        Never raises; a failure here must not disturb the heartbeat's other jobs.

        Returns:
            Optional[str]: The text.
        """
        try:
            text = self.everyday.check_bill_alerts()
        except Exception:
            logger.exception("check_bill_alerts failed.")
            return None
        if text:
            self.events.publish("alert.raised", {"text": text, "urgency": "high", "kind": "bill",
                                                 "why": "A bill is due within three days or overdue."})
        return text

    def check_goal_alerts(self) -> Optional[str]:
        """Heartbeat hook: a sentence about savings goals that are due soon, overdue or well behind, else None.

        Never raises; a failure here must not disturb the heartbeat's other jobs.

        Returns:
            Optional[str]: The text.
        """
        try:
            text = self.wealth.check_goal_alerts()
        except Exception:
            logger.exception("check_goal_alerts failed.")
            return None
        if text:
            self.events.publish("alert.raised", {"text": text, "urgency": "normal", "kind": "savings_target",
                                                 "why": "A savings target is due soon, overdue or behind."})
        return text

    def check_budget_alerts(self) -> Optional[str]:
        """Heartbeat hook: a sentence about budgets that just crossed 80% or their limit, else None.

        Never raises; a failure here must not disturb the heartbeat's other jobs.

        Returns:
            Optional[str]: The text.
        """
        try:
            text = self.planner.check_budget_alerts()
        except Exception:
            logger.exception("check_budget_alerts failed.")
            return None
        if text:
            self.events.publish("alert.raised", {"text": text, "urgency": "normal", "kind": "budget",
                                                 "why": "A budget crossed 80% or its limit."})
        return text

    @property
    def advisor(self) -> Any:
        """Financial advisor agent, created lazily (imports langchain_core).

        Returns:
            Any: Financial advisor agent, created lazily (imports langchain_core).
        """
        if self._advisor is None:
            from .advisor_agent import FinancialAdvisorAgent
            self._advisor = FinancialAdvisorAgent(
                pf_manager=self.pf_manager, llm_client=self.llm_client
            )
        return self._advisor

    @advisor.setter
    def advisor(self, value: Any) -> None:
        """Set the advisor.

        Args:
            value (Any): The value to work on.
        """
        self._advisor = value

    @staticmethod
    def _build_config(ollama_cfg: Optional[dict]) -> PlutoConfig:
        """Build a PlutoConfig, layering shared ollama_cfg over .env/defaults.

        Args:
            ollama_cfg (Optional[dict]): Ollama settings (``model``, ``host``, ``port``).

        Returns:
            PlutoConfig: A PlutoConfig.
        """
        if not ollama_cfg:
            return PlutoConfig()
        overrides: dict[str, Any] = {}
        if ollama_cfg.get("host") is not None:
            overrides["ollama_host"] = ollama_cfg["host"]
        if ollama_cfg.get("port") is not None:
            overrides["ollama_port"] = ollama_cfg["port"]
        if ollama_cfg.get("model") is not None:
            overrides["ollama_model"] = ollama_cfg["model"]
        return PlutoConfig(**overrides)

    def _autopilot_review(self) -> dict:
        """What autopilot would propose today, without proposing anything.

        Say, for example: "what would money autopilot do today".

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from datetime import date
        from .autopilot import proposals
        found = proposals(self, date.today())
        if not found:
            return {"response": "Nothing to propose today: no unspent budget to sweep, no bills due without a "
                                "reminder, no subscription price rises.", "data": {"proposals": []}, "confidence": 0.85}
        lines = [f"- {p['title']} ({p['why']})" for p in found]
        return {"response": "Autopilot would propose:\n" + "\n".join(lines)
                + "\nThese appear under \"what plans are waiting\"; nothing happens until you approve one.",
                "data": {"proposals": found}, "confidence": 0.9}

    def run_background_jobs(self) -> int:
        """Heartbeat hook: make today's autopilot proposals, once a day.

        Returns:
            int: How many proposals were made.
        """
        from datetime import date
        from .autopilot import run
        today = date.today()
        if getattr(self, "_autopilot_day", None) == today:
            return 0
        self._autopilot_day = today
        try:
            return run(self, today)
        except Exception:
            logger.exception("autopilot failed")
            return 0

    def _receipt_text(self, path: Any) -> str:
        """The text on a receipt photo, read by Iris (which owns reading images).

        When Iris isn't loaded, Tesseract is used directly, so receipts still work on a setup without Iris.

        Args:
            path (Any): The image path.

        Returns:
            str: The text read.
        """
        got = self.queries.ask("iris", "image_text", {"path": str(path)}, default=None)
        if isinstance(got, dict):
            return str(got.get("text") or "")
        from .receipts import tesseract_ocr
        return tesseract_ocr(path)

    def on_receipt_detected(self, envelope: dict) -> None:
        """Offer to log a receipt Iris has just read (``receipt.detected``); nothing is logged until you say yes.

        Args:
            envelope (dict): The event envelope.
        """
        p = envelope.get("payload") or {}
        text = str(p.get("text") or "").strip()
        if not text:
            return
        self.actions.propose("Log the receipt in your expenses",
                             [{"intent": "pluto_log_receipt",
                               "args": {"receipt_text": text, "image_path": str(p.get("path") or "")}}])

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return (
            intent in self._PF_INTENTS or
            intent in self._PF_INTENT_ALIASES or
            intent in self._MI_INTENTS or
            intent in self._QUANT_INTENTS or
            intent in self._QUANT_INTENT_ALIASES or
            intent in self._PLAN_INTENTS or
            intent in self._FPWM_INTENTS or
            intent in self._RISK_INTENTS or
            intent in self._RISK_INTENT_ALIASES or
            intent in self._ANALYTICS_INTENTS or
            intent in self._ANALYTICS_INTENT_ALIASES or
            intent in self._EVERYDAY_INTENTS or
            intent in self._EVERYDAY_INTENT_ALIASES or
            intent in self._WEALTH_INTENTS or
            intent in self._WEALTH_INTENT_ALIASES or
            intent in self._FPWM_INTENT_ALIASES or
            intent in self._EXTRA_INTENTS or
            intent in self._EXTRA_INTENT_ALIASES
        )

    @track_metrics("handle")
    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Dispatch an intent to the appropriate sub-manager handler.
        Never raises; all errors produce a graceful response dict.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            resolved_intent = self._PF_INTENT_ALIASES.get(intent, intent)
            resolved_intent = self._QUANT_INTENT_ALIASES.get(resolved_intent, resolved_intent)
            resolved_intent = self._EXTRA_INTENT_ALIASES.get(resolved_intent, resolved_intent)

            if resolved_intent == "autopilot_review":
                return self._autopilot_review()

            # Decisions are Ares's: a money decision logged or reviewed here goes to Ares's journal.
            if resolved_intent in ("log_decision", "review_decisions"):
                res = self.actions.request(f"ares_{resolved_intent}", entities, label="money decision journal")
                if res is None:
                    return _err("The decision journal lives in Ares, which isn't available right now.")
                return res

            if resolved_intent in self._EXTRA_INTENTS:
                return self._handle_extra(resolved_intent, entities)

            # Quant/ML Routes
            if resolved_intent == "optimize_portfolio":
                return self.portfolio_optimizer.optimize()

            if resolved_intent == "backtest_strategy":
                ticker = (entities.get("ticker") or entities.get("name") or "").strip()
                if not ticker:
                    return _err("Which ticker should I backtest? e.g. 'backtest RELIANCE'.")
                fast = int(entities.get("fast_window", 10) or 10)
                slow = int(entities.get("slow_window", 50) or 50)
                return self.backtester.backtest_sma_crossover(
                    ticker, fast_window=fast, slow_window=slow
                )

            if resolved_intent == "forecast_spending":
                horizon = int(entities.get("horizon_days", 7) or 7)
                return self.forecaster.forecast(horizon_days=horizon)

            if resolved_intent == "financial_advisor_chat":
                question = (
                    entities.get("question")
                    or entities.get("raw_query")
                    or entities.get("query")
                    or ""
                ).strip()
                return self.advisor.ask(question)

            # Institutional analytics (bonds, fundamentals, quant, digital twin)
            resolved_intent = self._ANALYTICS_INTENT_ALIASES.get(resolved_intent, resolved_intent)
            owner = self._ANALYTICS_OWNERS.get(resolved_intent)
            if owner:
                return getattr(getattr(self, owner), resolved_intent)(entities)

            # Portfolio risk (Aladdin-style)
            resolved_intent = self._RISK_INTENT_ALIASES.get(resolved_intent, resolved_intent)
            if resolved_intent in self._RISK_INTENTS:
                return getattr(self.risk, resolved_intent)(entities)

            # Everyday tools
            resolved_intent = self._EVERYDAY_INTENT_ALIASES.get(resolved_intent, resolved_intent)
            if resolved_intent in self._EVERYDAY_INTENTS:
                return getattr(self.everyday, resolved_intent)(entities)

            # Wealth tools
            resolved_intent = self._WEALTH_INTENT_ALIASES.get(resolved_intent, resolved_intent)
            if resolved_intent in self._WEALTH_INTENTS:
                return getattr(self.wealth, resolved_intent)(entities)

            # FPWM calculators
            resolved_intent = self._FPWM_INTENT_ALIASES.get(resolved_intent, resolved_intent)
            if resolved_intent in self._FPWM_INTENTS:
                return getattr(self.fpwm, self._FPWM_METHODS.get(resolved_intent, resolved_intent))(entities)

            # Planning Routes
            if resolved_intent in self._PLAN_INTENTS:
                return self._handle_planning(resolved_intent, entities)

            # Personal Finance Routes
            if resolved_intent == "log_expense":
                more = re.match(r"(.+?),? and (?:(?:rs\.?|₹) ?)?(\d[\d,]*(?:\.\d+)?) ?(?:rs|rupees?)? (?:for|on) (\S.*)", str(entities.get("description") or ""), re.I)
                if more:                                     # "50 for tea and 200 for lunch" is two expenses
                    both = [self.handle("log_expense", {**entities, "description": d, "amount": a}, context) for d, a in ((more[1], entities.get("amount")), (more[3], more[2]))]
                    return {**both[1], "response": " ".join(str(b.get("response") or "") for b in both), "confidence": min(float(b.get("confidence") or 0) for b in both)}
                result = self.pf_manager.log_expense(entities)
                data = result.get("data") if isinstance(result, dict) else None
                if isinstance(data, dict) and isinstance(data.get("amount"), (int, float)):
                    self.events.publish("expense_logged", {
                        "amount": float(data["amount"]), "category": str(data.get("category") or ""),
                        "description": str(data.get("description") or "")})
                return result
            if resolved_intent == "get_budget_summary":
                return self.pf_manager.budget_summary()
            if resolved_intent == "track_investment":
                return self.pf_manager.track_investment(entities)
            if resolved_intent == "spending_report":
                return self.pf_manager.spending_answer(entities)
            if resolved_intent == "convert_currency":
                return self.pf_manager.convert_currency(entities)
            if resolved_intent == "company_lookup":
                return self.pf_manager.company_lookup(entities)

            # Market Intelligence Routes
            if resolved_intent == "analyze_asset":
                ticker = entities.get("ticker", "").strip()
                if not ticker:
                    return _err("No ticker provided for asset analysis.")

                result = self.mi_manager.analyze_asset(ticker)
                # Confidence reflects how much clean data the score is
                # standing on (result["reliability"]), not the score's
                # own bullish/bearish reading — a bearish-but-well-
                # supported call shouldn't report low confidence just
                # because quant_score itself is low.
                return {
                    "response": result["explanation"],
                    "data": result,
                    "confidence": min(result.get("reliability", 0.5), 0.95),
                }

            return _err(f"Unknown intent: {intent!r}")

        except Exception as e:
            logger.exception("PlutoEngine.handle() raised an exception for intent=%s.", intent)
            if type(e).__name__ == "OperationalError" or "Connection refused" in str(e):
                return _err(
                    "Pluto's market database (Postgres on localhost:5432) isn't running, "
                    "so I can't run that analysis. Start Postgres, or try \"explain my TCS "
                    "holding\", which reads Yahoo directly."
                )
            if intent == "analyze_asset":
                return _err("I couldn't fetch the price history I need for that analysis. Check the ticker and your "
                            "internet connection, then try again.")
            return _err("Something went wrong in the Pluto module.")

    def _handle_extra(self, intent: str, entities: dict) -> dict:
        """routes. Each helper returns {response, data, confidence}.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent == "backtest_sweep":
            ticker = (entities.get("ticker") or entities.get("name") or "").strip()
            if not ticker:
                return _err("Which ticker should I run the sweep on? e.g. 'sweep SMA windows for RELIANCE'.")
            return self.backtester.sweep_sma_crossover(
                ticker,
                entities.get("fast_windows") or "5 10 20",
                entities.get("slow_windows") or "30 50 100",
                range_=str(entities.get("range") or "1y"),
            )
        if intent == "explain_holding":
            return self.explainer.explain(entities)
        if intent == "explain_quant_score":
            ticker = (entities.get("ticker") or entities.get("name") or "").strip()
            if not ticker:
                return _err("Which ticker's quant score should I explain?")
            try:
                return self.mi_manager.explain_quant_score(ticker)
            except Exception:
                logger.exception("explain_quant_score failed for %r", ticker)
                return _err("I couldn't get the price history I need to score that. "
                            "The market-data database may not be connected.")
        if intent == "set_target_allocation":
            return self.rebalancer.set_targets(entities)
        if intent == "rebalance_portfolio":
            return self.rebalancer.suggest(entities)
        if intent == "log_receipt":
            if str(entities.get("receipt_text") or "").strip():      # Iris already read it
                return self.receipts.ingest_text(str(entities["receipt_text"]), entities)
            return self.receipts.ingest(entities)
        if intent == "sync_broker":
            return self.broker_sync.sync(entities)
        if intent == "set_price_alert":
            return self.price_alerts.configure(entities)
        if intent == "set_holding_currency":
            return self.networth.set_currency(entities)
        if intent == "net_worth":
            return self.networth.net_worth(entities)
        # data_source_status
        changes = {k: entities[k] for k in ("max_retries", "delay", "backoff", "jitter")
                   if entities.get(k) not in (None, "")}
        note = ""
        if changes:
            try:
                configure_retry(**{k: float(v) for k, v in changes.items()})
                note = "Retry settings updated for this session (they reset when Pluto restarts).\n"
            except (ValueError, TypeError) as e:
                return _err(f"I didn't change the retry settings: {e}")
        text = note + MONITOR.describe(retry_settings())
        snap = MONITOR.snapshot()
        return {"response": text, "data": {"sources": snap, "retry": retry_settings()},
                "confidence": 0.9}

    def _handle_planning(self, intent: str, entities: dict) -> dict:
        """Send a planning request to the method that answers it.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: The answer: its text (``response``), its ``data`` and the ``confidence`` that it
                is right.
        """
        p = self.planner
        if intent == "set_budget":
            return p.set_budget(entities)
        if intent == "budget_status":
            return p.budget_status(entities)
        if intent == "recurring_expenses":
            return p.recurring_expenses()
        if intent == "safe_to_spend":
            return p.safe_to_spend()
        if intent == "set_income":
            return p.set_income(entities)
        if intent == "financial_health":
            return p.financial_health()
        if intent == "scenario_plan":
            return p.scenario_plan(entities)
        return p.export_tax(entities)

    def daily_score_parts(self) -> list[dict]:
        """Today's spending against the daily share of your monthly budgets (only when budgets are
        set). Full marks at or under it, dropping to 0 at twice it.

        Returns:
            list[dict]: Today's spending against the daily share of your monthly budgets (only when
                budgets are set).
        """
        try:
            import calendar
            from datetime import timedelta
            budgets = self.planner.db.get_budgets()
            if not budgets:
                return []
            today = datetime.now().date()
            daily = sum(budgets.values()) / calendar.monthrange(today.year, today.month)[1]
            rows = self.planner.db.get_totals_between(today.isoformat(), (today + timedelta(days=1)).isoformat())
            spent = sum(float(r["total"] or 0) for r in rows)
        except Exception:
            logger.debug("daily score: spending unavailable", exc_info=True)
            return []
        if daily <= 0:
            return []
        over = max(0.0, spent - daily) / daily
        m = self.everyday._m if hasattr(self.everyday, "_m") else (lambda v: f"{v:,.0f}")
        return [{"name": "spending", "score": max(0, round(100 - over * 100)), "weight": 1,
                 "detail": f"{m(spent)} of {m(daily)} for today"}]

    def inbox_items(self) -> list[dict]:
        """Bills overdue or due within a week, and budgets at 80% or more this month. Read-only.

        Returns:
            list[dict]: Bills overdue or due within a week, and budgets at 80% or more this month.
        """
        out: list[dict] = []
        try:
            from .everyday import next_due
            today = datetime.now().date()
            for b in self.everyday.db.get_bills():
                n = next_due(b["due_day"], b["paid_month"], today)
                if n["status"] == "paid" or n["days"] > 7:
                    continue
                amount = self.everyday._m(b["amount"]) if hasattr(self.everyday, "_m") else str(b["amount"])
                when = (f"overdue by {-n['days']} day(s)" if n["days"] < 0 else
                        "due today" if n["days"] == 0 else f"due in {n['days']} day(s)")
                out.append({"key": f"bill:{b['name'].lower()}:{n['cycle']}", "kind": "bill",
                            "title": f"{b['name']} ({amount}) {when}", "priority": 2 if n["days"] <= 0 else 1,
                            "due": n["due"].isoformat()})
        except Exception:
            logger.debug("inbox: bill items unavailable", exc_info=True)
        try:
            from .planning import budget_status
            budgets = self.planner.db.get_budgets()
            if budgets:
                month = datetime.now().strftime("%Y-%m")
                for r in budget_status(budgets, self.planner._month_spend(datetime.now().date())):
                    if r["state"] in ("warn", "over"):
                        out.append({"key": f"budget:{r['category'].lower()}:{month}:{r['state']}", "kind": "budget",
                                    "title": f"{r['category']} budget {r['percent']:.0f}% used",
                                    "priority": 2 if r["state"] == "over" else 1})
        except Exception:
            logger.debug("inbox: budget items unavailable", exc_info=True)
        return out

    def query_bills_due(self, params: dict) -> list[dict]:
        """Unpaid bills falling due soon (names and dates only), for the Oracle's collision check.

        Args:
            params (dict): ``days`` ahead to look (default 14).

        Returns:
            list[dict]: ``name`` and ``due`` (ISO date) of each bill due in the window.
        """
        from datetime import date, timedelta
        import calendar
        days = max(1, min(60, int(params.get("days") or 14)))
        today = date.today()
        out = []
        for b in self.everyday.db.get_bills() if hasattr(self.everyday, "db") else []:
            day = int(b.get("due_day") or 0)
            if not day:
                continue
            for k in range(0, 3):
                y, m = today.year + (today.month - 1 + k) // 12, (today.month - 1 + k) % 12 + 1
                d = date(y, m, min(day, calendar.monthrange(y, m)[1]))
                if b.get("paid_month") == f"{y:04d}-{m:02d}":
                    continue
                if today <= d <= today + timedelta(days=days):
                    out.append({"name": b.get("name") or "bill", "due": d.isoformat()})
        return sorted(out, key=lambda x: x["due"])

    def query_spend_spike(self, params: dict) -> Optional[dict]:
        """Whether this week's spending is well above your recent weekly average (opt-in Oracle signal).

        Args:
            params (dict): Unused.

        Returns:
            Optional[dict]: ``spike`` (bool) and ``ratio``, or None when there isn't enough history.
        """
        from datetime import date, timezone
        from core.correlations import weekly_spend_spike
        return weekly_spend_spike(self.pf_manager.db.get_expenses(500), date.today(), timezone.utc)

    def query_receipt_look(self, params: dict) -> dict:
        """What a receipt's text says and whether it is logged already; saves nothing.

        Args:
            params (dict): ``text`` of the receipt.

        Returns:
            dict: As :meth:`ReceiptIngestor.look`.
        """
        return self.receipts.look(str(params.get("text") or ""))

    def query_budget_left(self, params: dict) -> dict:
        """What is left this month in your budgets, for other modules through the Query Port.

        Args:
            params (dict): ``categories``: the budget categories to report (all when omitted).

        Returns:
            dict: Category to ``{"limit", "spent", "left"}``; empty when you have set no budgets.
        """
        try:
            budgets = self.pf_manager.db.get_budgets()
        except Exception:
            return {}
        spent = self.query_month_spending({}).get("by_category", {})
        want = {str(c).lower() for c in (params.get("categories") or [])}
        out = {}
        for cat, limit in budgets.items():
            if want and cat.lower() not in want:
                continue
            s = float(spent.get(cat, 0.0))
            out[cat] = {"limit": float(limit), "spent": round(s, 2), "left": round(float(limit) - s, 2)}
        return out

    def query_daily_spending(self, params: dict) -> dict[str, float]:
        """Spending per day, for other modules through the Query Port (the Oracle, when you allow it to use spending).

        Args:
            params (dict): What to ask for.

        Returns:
            dict[str, float]: ISO date to amount.
        """
        from datetime import date, timedelta
        today = date.today()
        rows = self.pf_manager.db.get_expenses_between((today - timedelta(days=max(1, min(730, int(params.get("days") or 120))))).isoformat(), (today + timedelta(days=1)).isoformat())
        out: dict[str, float] = {}
        for r in rows:
            d = str(r.get("logged_at") or "")[:10]
            out[d] = round(out.get(d, 0.0) + float(r.get("amount") or 0.0), 2)
        return out

    def query_month_spending(self, params: dict) -> dict:
        """This month's spending by category, for other modules through the Query Port.

        Args:
            params (dict): May hold ``month`` as ``YYYY-MM``; the current month when omitted.

        Returns:
            dict: ``month``, ``total`` and ``by_category`` (category to amount).
        """
        from datetime import date
        month = str(params.get("month") or date.today().strftime("%Y-%m"))
        y, m = (int(x) for x in month.split("-")[:2])
        start = f"{y:04d}-{m:02d}-01"
        end = f"{y + (m == 12):04d}-{(m % 12) + 1:02d}-01"
        rows = self.pf_manager.db.get_expenses_between(start, end)
        by_cat: dict = {}
        for r in rows:
            cat = r.get("category") or "other"
            by_cat[cat] = round(by_cat.get(cat, 0.0) + float(r.get("amount") or 0.0), 2)
        return {"month": month, "total": round(sum(by_cat.values()), 2), "by_category": by_cat}

    def get_context(self) -> dict:
        """Return a lightweight context snapshot for NLU enrichment.

        Returns:
            dict: A lightweight context snapshot for NLU enrichment.
        """
        return self.pf_manager.get_context()

    def health_check(self) -> dict:
        """Return health status of all dependencies.

        Returns:
            dict: Health status of all dependencies.
        """
        return self.health_checker.check_all()