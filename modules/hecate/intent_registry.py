# modules/hecate/intent_registry.py
"""
Single source of truth mapping every canonical, NLU-facing intent name to
the module that owns it.

Why this file exists
---------------------
Before this file existed, "which intents exist and which module handles
them" was encoded independently in at least three places:

  1. core/nlu.py             — _CANONICAL_VALID_INTENTS (fallback whitelist)
  2. config/nlu_prompt.txt   — the "Valid intents:" block fed to the LLM
  3. modules/hecate/engine.py — ~15 separate `if intent in {...}` /
                                 `.startswith("x_")` tiers, one per module
  4. modules/hestia/orchestrator.py — _MODULE_PREFIXES (yet another copy of
                                 the prefix list, used for stripping)

These four copies had already drifted from each other and from what the
modules themselves actually declare in their own `_INTENTS` sets:
  - modules/pluto/engine.py exposes working, tested intents
    ("optimize_portfolio", "backtest_strategy", "forecast_spending",
    "financial_advisor_chat") that were never added to the NLU whitelist —
    meaning a user could never actually reach them by voice or chat.
  - modules/iris/iris_engine.py exposes "iris_analyse" / "iris_query" the
    same way — real, working, but unreachable via classified intent.
  - modules/athena/engine.py exposes "athena_ingest" / "athena_status" the
    same way.

All four are now registered below (see INTENT_MODULE_MAP), closing that
gap. Going forward, adding a new intent to a module means adding ONE line
here — core/nlu.py's whitelist, Hecate's routing table, and the
orchestrator's prefix-stripping all read from this file instead of keeping
their own copy.

config/nlu_prompt.txt is a plain-text prompt fed to the LLM and can't
import Python, so it still needs its own "Valid intents:" listing — but it
should be kept in sync with ALL_INTENTS below by hand (or regenerated from
it) whenever this file changes. core/nlu.py's prompt-parsing is defensive:
if that block and this registry ever disagree, ALL_INTENTS here wins.
"""
from __future__ import annotations

from typing import Optional

# ---------------------------------------------------------------------------
# Module prefixes
# ---------------------------------------------------------------------------
# Used by HestiaOrchestrator to strip a module's prefix off an intent before
# calling that module's can_handle()/handle() (which operate on the
# stripped form, e.g. "search" not "athena_search"), and by Hecate as a
# best-effort fallback for intents that carry a real module's prefix but
# aren't (yet) registered in INTENT_MODULE_MAP below.
# Note: hermes_/chronos_/artemis_ intents are NOT actually prefixed in the
# canonical intent set (e.g. the real intent is "read_email", not
# "hermes_read_email") — these three are kept in the tuple purely so a
# hallucinated/prefixed variant (which LLMs do occasionally emit, e.g.
# "hermes_read_email") still strips down to something can_handle() may
# recognise, and so Hecate's prefix-fallback tier can still route it.
MODULE_PREFIXES: tuple[str, ...] = (
    "apollo_",
    "ares_",
    "orpheus_",
    "dionysus_",
    "pluto_",
    "hermes_",
    "chronos_",
    "athena_",
    "iris_",
    "artemis_",
    "hephaestus_",
    "mnemosyne_",
    "metis_",
)

# prefix -> module name, derived from MODULE_PREFIXES. Used by Hecate's
# generic prefix-fallback tier (one loop instead of one hand-written
# `if intent.startswith(...)` block per module).
PREFIX_TO_MODULE: dict[str, str] = {p: p.rstrip("_") for p in MODULE_PREFIXES}


# ---------------------------------------------------------------------------
# Canonical intent -> module map
# ---------------------------------------------------------------------------
# This is the routing table. Every entry here must correspond to a name the
# target module's own `_INTENTS` (or equivalent can_handle() set) actually
# accepts once HestiaOrchestrator strips the module's prefix off it — see
# each module's engine.py for the authoritative per-module set this was
# cross-checked against.
INTENT_MODULE_MAP: dict[str, str] = {
    # --- Core (unprefixed, general assistant capabilities) ---
    "chat": "core",
    "take_note": "mnemosyne",
    "get_notes": "mnemosyne",
    "delete_notes": "mnemosyne",
    "get_history": "core",
    "save_name": "mnemosyne",
    "get_user_info": "core",
    "set_preference": "mnemosyne",
    "get_system_info": "core",
    # Diagnostics. Owned by core because they
    # report on the *assistant itself*, not on any one module's domain —
    # and because CoreModule is the only module guaranteed to be
    # registered, so "are your modules up?" is answerable even when the
    # module being asked about failed to load.
    "modules_status": "core",
    "explain_routing": "core",
    "report_mistake": "core",
    # "What did you check before answering that?": the full
    # ordered list of what Hecate examined, from the decision's audit trail.
    "audit_routing": "core",
    # Cross-module reasoning. Owned by core because they
    # span modules; the orchestrator, which holds every module, does the
    # actual work (core/conference.py, core/whatif.py) and no module ever
    # calls another. If the orchestrator layer isn't attached, CoreModule
    # answers honestly that there was nothing to convene or project.
    "conference": "core",
    "what_if": "core",
    # Confidence-weighted fallback. Assigned by Hecate's
    # Tier 0.5, never emitted by the NLU itself, so it's registered here
    # (the enum in _build_schema needs it to exist) but deliberately has
    # no few-shot examples in config/nlu_prompt.txt.
    "clarify_intent": "core",
    "system_health": "core",
    "data_inventory": "core",
    "attention_inbox": "core",
    "attention_inbox_clear": "core",
    "undo_last": "core",
    "undo_list": "core",
    "daily_score": "core",
    "self_check": "core",
    "learning_report": "core",
    "forget_learned": "core",
    "shortcut_save": "core",
    "shortcut_list": "core",
    "shortcut_delete": "core",
    "plans_pending": "core",
    "plan_approve": "core",
    "plan_cancel": "core",
    "plan_undo": "core",
    "autonomy_status": "core",
    "autonomy_grant": "core",
    "autonomy_reset": "core",
    "rule_add": "core",
    "rule_list": "core",
    "rule_delete": "core",
    "attention_mute": "core",
    "attention_unmute": "core",
    "attention_top": "core",

    # --- Mnemosyne (long-term memory) ---
    # "recall"/"remember"/"get_facts" are internal intent names Hecate
    # assigns via its text-trigger tier (see _MNEMOSYNE_TRIGGERS in
    # engine.py) rather than names the NLU ever classifies directly, so
    # they're intentionally not listed here. learn_fact/forget_fact ARE
    # real NLU-classified intents.
    "learn_fact": "mnemosyne",
    "forget_fact": "mnemosyne",
    # Quizzes from ingested material + the weak-spot map.
    "start_quiz": "mnemosyne",
    "answer_quiz": "mnemosyne",
    "quiz_performance": "mnemosyne",
    # SM-2 spaced repetition for facts tagged as study material.
    "add_study_fact": "mnemosyne",
    "review_study": "mnemosyne",
    # "what connects to X" over the knowledge graph.
    "graph_connections": "mnemosyne",
    # Recall a past stretch of related conversation.
    "recall_episode": "mnemosyne",
    # Opt-in Obsidian sync (arXiv monitoring is Athena's).
    "obsidian_sync": "mnemosyne",
    "watch_papers": "athena",
    # Memory management.
    "review_stale_facts": "mnemosyne",
    "export_memory": "mnemosyne",
    "set_fact_importance": "mnemosyne",
    "recall_on_date": "mnemosyne",
    "get_memory_stats": "mnemosyne",
    "mnemosyne_memory_web": "mnemosyne",
    "mnemosyne_fact_provenance": "mnemosyne",
    "mnemosyne_contradictions": "mnemosyne",
    "mnemosyne_resolve_contradiction": "mnemosyne",
    "mnemosyne_person_note": "mnemosyne",
    "mnemosyne_person_info": "mnemosyne",
    "mnemosyne_people_list": "mnemosyne",
    "mnemosyne_lifelog": "mnemosyne",

    # --- Chronos (time / date / weather / reminders) ---
    "get_time": "chronos",
    "get_date": "chronos",
    "get_weather": "chronos",
    "set_reminder": "chronos",
    "get_holiday": "chronos",
    # Extended reminders, agenda and calendar interchange.
    "list_reminders": "chronos",
    "cancel_reminder": "chronos",
    "snooze_reminder": "chronos",
    "get_agenda": "chronos",
    "mark_holiday": "chronos",
    "unmark_holiday": "chronos",
    "save_place": "chronos",
    "export_calendar": "chronos",
    "import_calendar": "chronos",
    "weather_plan": "chronos",
    "weekly_focus": "chronos",
    "chronos_convert_time": "chronos",
    "chronos_meeting_planner": "chronos",
    "chronos_date_math": "chronos",
    "chronos_timer": "chronos",
    "chronos_stopwatch": "chronos",
    "chronos_countdown": "chronos",
    "chronos_find_free_time": "chronos",
    "chronos_air_quality": "chronos",
    "chronos_sun_times": "chronos",
    "chronos_block_time": "chronos",
    "chronos_plan_backward": "chronos",
    "chronos_block_done": "chronos",
    "chronos_extend_block": "chronos",
    "chronos_smart_snooze": "chronos",

    # --- Hermes (Gmail + Google Calendar) ---
    "read_email": "hermes",
    "send_email": "hermes",
    "list_events": "hermes",
    "update_last_event": "hermes",
    "create_event": "hermes",
    "delete_events": "hermes",
    # Triage digest, drafting, search, schedule gaps,
    # meeting slots, inbox-zero plan.
    "email_digest": "hermes",
    "draft_email": "hermes",
    "search_email": "hermes",
    "check_schedule_gaps": "hermes",
    "find_meeting_slot": "hermes",
    "inbox_zero": "hermes",
    # (book a proposed slot + invite) and Todoist tasks
    "book_meeting_slot": "hermes",
    "todoist_list_tasks": "hermes",
    "todoist_add_task": "hermes",
    "todoist_complete_task": "hermes",
    "todoist_prioritize": "hermes",
    "hermes_save_template": "hermes",
    "hermes_list_templates": "hermes",
    "hermes_follow_up": "hermes",
    "hermes_list_follow_ups": "hermes",
    "hermes_meeting_load": "hermes",
    "hermes_use_template": "hermes",

    # --- Athena (document / RAG search) ---
    "athena_search": "athena",
    # Previously unreachable via classified intent — see module docstring.
    "athena_ingest": "athena",
    "athena_status": "athena",
    # Dry preview of what a re-ingest would find.
    "athena_check_updates": "athena",
    # Mark a previously-returned source as (ir)relevant.
    "athena_mark_feedback": "athena",
    # Synthesis over already-ingested content;
    # Bibliography of a search/synthesis's sources.
    "athena_literature_review": "athena",
    "athena_research_gaps": "athena",
    "athena_compare_documents": "athena",
    "athena_get_citations": "athena",
    # Translate an already-ingested document.
    "athena_translate_document": "athena",
    # Report export (pdf/latex/pptx) and methodology.
    "athena_generate_report": "athena",
    "athena_methodology": "athena",
    "athena_citation_graph": "athena",
    "athena_library": "athena",
    "athena_summarize_document": "athena",
    "athena_ask_document": "athena",
    "athena_extract_values": "athena",
    "athena_remove_document": "athena",
    "athena_scan_laptop": "athena",
    "athena_scan_status": "athena",
    "athena_find_anywhere": "athena",
    "athena_add_found": "athena",
    "athena_reading_update": "athena",
    "athena_reading_list": "athena",
    "athena_find_disagreements": "athena",

    # --- Iris (media search & ingestion) ---
    "iris_search": "iris",
    "iris_ingest": "iris",
    "iris_status": "iris",
    # Previously unreachable via classified intent — see module docstring.
    "iris_analyse": "iris",
    "iris_query": "iris",
    # cleanup/organisation/comparison tools.
    "iris_find_duplicates": "iris",
    "iris_correct_caption": "iris",
    "iris_organize_albums": "iris",
    "iris_compare_photos": "iris",
    # re-index / find-similar, face grouping, object detection.
    "iris_reindex": "iris",
    "iris_find_similar": "iris",
    "iris_scan_faces": "iris",
    "iris_list_people": "iris",
    "iris_name_person": "iris",
    "iris_find_person": "iris",
    "iris_forget_faces": "iris",
    "iris_detect_objects": "iris",
    # Visual check of a breadboard photo.
    "iris_check_circuit": "iris",
    "iris_read_text": "iris",
    "iris_ask_photo": "iris",
    "iris_scan_text": "iris",
    "iris_resolve_places": "iris",
    "iris_identify": "iris",

    # --- Artemis (habits & goals) ---
    "add_goal": "artemis",
    "get_goals": "artemis",
    "update_goal": "artemis",
    "remove_goal": "artemis",
    "abandon_goal": "artemis",
    "add_habit": "artemis",
    "complete_habit": "artemis",
    "list_habits": "artemis",
    "remove_habit": "artemis",
    "productivity_summary": "artemis",
    "get_at_risk_goals": "artemis",
    "get_motivation": "artemis",
    "suggest_activity": "artemis",
    "set_habit_grace": "artemis",
    "pause_habit": "artemis",
    "resume_habit": "artemis",
    "weekly_habit_review": "artemis",
    "start_focus": "artemis",
    "stop_focus": "artemis",
    "focus_stats": "artemis",
    "decompose_goal": "artemis",
    "complete_milestone": "artemis",
    "list_goal_templates": "artemis",
    "add_goal_from_template": "artemis",
    "list_badges": "artemis",
    "artemis_streak_break_reflection": "artemis",
    "artemis_goal_drift": "artemis",
    "artemis_next_actions": "artemis",

    # --- Ares (strategic/analytical) ---
    "ares_analyse_risk": "ares",
    "ares_swot_analysis": "ares",
    "ares_strategic_plan": "ares",
    "ares_decision_support": "ares",
    "ares_premortem_analysis": "ares",
    "ares_competitive_analysis": "ares",
    "ares_contingency_plan": "ares",
    "ares_war_room_briefing": "ares",
    # Career ranking, review reminders, outcome tracking, Monte Carlo and
    # playbooks.
    "ares_career_ranking": "ares",
    "ares_schedule_review": "ares",
    "ares_record_outcome": "ares",
    "ares_outcome_stats": "ares",
    "ares_simulate_outcomes": "ares",
    "ares_save_playbook": "ares",
    "ares_list_playbooks": "ares",
    "ares_run_playbook": "ares",
    "ares_delete_playbook": "ares",
    "ares_decision_matrix": "ares",

    # --- Apollo (health tracking) ---
    "apollo_log_workout": "apollo",
    "apollo_track_sleep": "apollo",
    "apollo_log_mood": "apollo",
    "apollo_log_health": "apollo",
    "apollo_get_health_summary": "apollo",
    "apollo_log_weight": "apollo",
    "apollo_log_water": "apollo",
    "apollo_set_health_target": "apollo",
    "apollo_get_target_progress": "apollo",
    "apollo_lookup_food": "apollo",
    "apollo_suggest_exercise": "apollo",
    "apollo_set_units": "apollo",
    "apollo_get_sleep_quality": "apollo",
    "apollo_get_correlations": "apollo",
    "apollo_log_meal": "apollo",
    "apollo_get_meal_summary": "apollo",
    "apollo_hydration_status": "apollo",
    "apollo_get_workout_streaks": "apollo",
    "apollo_log_pain": "apollo",
    "apollo_get_pain_trend": "apollo",
    "apollo_get_weekly_summary": "apollo",
    "apollo_import_steps": "apollo",
    "apollo_get_target_pace": "apollo",
    "oracle_habit_mood_correlation": "oracle",
    "oracle_burnout_risk": "oracle",
    "oracle_collisions": "oracle",
    "oracle_pace_forecast": "oracle",
    "oracle_weekly_foresight": "oracle",
    "oracle_calibration": "oracle",
    "apollo_burnout_check": "apollo",
    "apollo_baselines": "apollo",
    "apollo_regimen_add": "apollo",
    "apollo_regimen_log": "apollo",
    "apollo_regimen_status": "apollo",

    # --- Orpheus (creative writing) ---
    "orpheus_write_poem": "orpheus",
    "orpheus_brainstorm": "orpheus",
    "orpheus_creative_prompt": "orpheus",
    "orpheus_generate_lyrics": "orpheus",
    "orpheus_write_story": "orpheus",
    "orpheus_continue_writing": "orpheus",
    "orpheus_critique_writing": "orpheus",
    "orpheus_rewrite_style": "orpheus",
    "orpheus_generate_names": "orpheus",
    "orpheus_get_creations": "orpheus",
    # Version history and export.
    "orpheus_revise_creation": "orpheus",
    "orpheus_get_versions": "orpheus",
    "orpheus_restore_version": "orpheus",
    "orpheus_export_creation": "orpheus",
    "orpheus_check_form": "orpheus",
    "orpheus_log_words": "orpheus",
    "orpheus_writing_progress": "orpheus",
    "orpheus_bible_add": "orpheus",
    "orpheus_bible_show": "orpheus",
    "orpheus_continuity_check": "orpheus",

    # --- Metis (writing assistance & editing) ---
    "metis_correct_text": "metis",
    "metis_improve_clarity": "metis",
    "metis_suggest_style": "metis",
    "metis_detect_tone": "metis",
    "metis_rewrite_text": "metis",
    "metis_draft_content": "metis",
    "metis_summarize_text": "metis",
    "metis_expand_text": "metis",
    "metis_shorten_text": "metis",
    "metis_generate_outline": "metis",
    "metis_check_plagiarism": "metis",
    "metis_generate_citation": "metis",
    "metis_check_consistency": "metis",
    "metis_readability_report": "metis",
    "metis_writing_stats": "metis",
    # Writing workflow.
    "metis_polish_text": "metis",
    "metis_writing_session": "metis",
    "metis_learn_style": "metis",
    "metis_show_style_profile": "metis",
    "metis_clear_style_profile": "metis",
    "metis_export_session": "metis",
    "metis_technical_check": "metis",
    "metis_convert_spelling": "metis",
    "metis_proofread_file": "metis",
    "metis_translate_text": "metis",
    "metis_compose_email": "metis",
    "metis_project_start": "metis",
    "metis_project_log": "metis",
    "metis_project_status": "metis",

    # --- Dionysus (entertainment/leisure) ---
    "dionysus_recommend_movie": "dionysus",
    "dionysus_find_restaurant": "dionysus",
    "dionysus_recommend_music": "dionysus",
    "dionysus_plan_outing": "dionysus",
    "dionysus_dismiss_recommendation": "dionysus",
    "dionysus_mark_seen": "dionysus",
    "dionysus_recommend_recipe": "dionysus",
    "dionysus_find_events": "dionysus",
    "dionysus_surprise_me": "dionysus",
    "dionysus_schedule_recharge": "dionysus",
    "dionysus_more_like_this": "dionysus",
    "dionysus_less_like_this": "dionysus",
    "dionysus_set_outing_preferences": "dionysus",
    "dionysus_plan_group_outing": "dionysus",
    "dionysus_clear_group_outing": "dionysus",
    "dionysus_list_add": "dionysus",
    "dionysus_show_list": "dionysus",
    "dionysus_finish_item": "dionysus",
    "dionysus_what_fits": "dionysus",

    # --- Pluto (personal finance) ---
    "pluto_log_expense": "pluto",
    "pluto_get_budget_summary": "pluto",
    "pluto_track_investment": "pluto",
    "pluto_spending_report": "pluto",
    "pluto_convert_currency": "pluto",
    "pluto_company_lookup": "pluto",
    "pluto_analyze_asset": "pluto",
    # Previously unreachable via classified intent (real, tested features —
    # see modules/pluto/engine.py's _QUANT_INTENTS and tests/test_pluto.py —
    # but absent from the old NLU whitelist).
    "pluto_optimize_portfolio": "pluto",
    "pluto_backtest_strategy": "pluto",
    "pluto_forecast_spending": "pluto",
    "pluto_financial_advisor_chat": "pluto",
    # Planning features (modules/pluto/planning.py).
    "pluto_set_budget": "pluto",
    "pluto_budget_status": "pluto",
    "pluto_recurring_expenses": "pluto",
    "pluto_safe_to_spend": "pluto",
    "pluto_set_income": "pluto",
    "pluto_financial_health": "pluto",
    "pluto_scenario_plan": "pluto",
    "pluto_export_tax": "pluto",
    # modules/pluto/engine.py's _EXTRA_INTENTS.
    "pluto_backtest_sweep": "pluto",
    "pluto_explain_holding": "pluto",
    "pluto_explain_quant_score": "pluto",
    "pluto_set_target_allocation": "pluto",
    "pluto_rebalance_portfolio": "pluto",
    "pluto_log_receipt": "pluto",
    "pluto_data_source_status": "pluto",
    "pluto_sync_broker": "pluto",
    "pluto_set_price_alert": "pluto",
    "pluto_set_holding_currency": "pluto",
    "pluto_net_worth": "pluto",
    # FPWM-course calculators (modules/pluto/fpwm.py).
    "pluto_set_profile": "pluto",
    "pluto_emergency_fund": "pluto",
    "pluto_real_return": "pluto",
    "pluto_emi_calculator": "pluto",
    "pluto_compare_tax_regimes": "pluto",
    "pluto_target_plan": "pluto",
    "pluto_insurance_need": "pluto",
    "pluto_retirement_plan": "pluto",
    "pluto_fire_number": "pluto",
    "pluto_bucket_plan": "pluto",
    # Wealth tools (modules/pluto/wealth.py).
    "pluto_cagr": "pluto",
    "pluto_doubling_time": "pluto",
    "pluto_step_up_sip": "pluto",
    "pluto_sip_vs_lumpsum": "pluto",
    "pluto_swp_plan": "pluto",
    "pluto_loan_balance": "pluto",
    "pluto_loan_prepayment": "pluto",
    "pluto_add_loan": "pluto",
    "pluto_list_loans": "pluto",
    "pluto_remove_loan": "pluto",
    "pluto_debt_payoff": "pluto",
    "pluto_hra_exemption": "pluto",
    "pluto_capital_gains_tax": "pluto",
    "pluto_tax_saving_headroom": "pluto",
    "pluto_ppf_calc": "pluto",
    "pluto_nps_calc": "pluto",
    "pluto_rent_vs_buy": "pluto",
    "pluto_property_cost": "pluto",
    "pluto_risk_profile": "pluto",
    "pluto_budget_rule": "pluto",
    "pluto_add_target": "pluto",
    "pluto_target_status": "pluto",
    "pluto_target_contribute": "pluto",
    "pluto_remove_target": "pluto",
    "pluto_valuation_ratios": "pluto",
    "pluto_financial_review": "pluto",
    "pluto_xirr": "pluto",
    "pluto_esop_tax": "pluto",
    "pluto_capital_gains_other": "pluto",
    # Everyday tools (modules/pluto/everyday.py).
    "pluto_add_bill": "pluto",
    "pluto_list_bills": "pluto",
    "pluto_remove_bill": "pluto",
    "pluto_bill_paid": "pluto",
    "pluto_split_bill": "pluto",
    "pluto_add_iou": "pluto",
    "pluto_list_ious": "pluto",
    "pluto_settle_iou": "pluto",
    "pluto_balance_sheet": "pluto",
    "pluto_fi_progress": "pluto",
    "pluto_can_i_afford": "pluto",
    "pluto_credit_card_cost": "pluto",
    "pluto_fd_calc": "pluto",
    "pluto_ctc_to_inhand": "pluto",
    "pluto_gratuity": "pluto",
    "pluto_epf_calc": "pluto",
    "pluto_advance_tax": "pluto",
    "pluto_suggest_budgets": "pluto",
    "pluto_unusual_spending": "pluto",
    "pluto_reinvestment_relief": "pluto",
    "pluto_loss_setoff": "pluto",
    "pluto_risk_dashboard": "pluto",
    "pluto_value_at_risk": "pluto",
    "pluto_stress_test": "pluto",
    "pluto_target_probability": "pluto",
    "pluto_correlation_check": "pluto",
    "pluto_concentration_check": "pluto",
    "pluto_risk_contribution": "pluto",
    "pluto_performance_attribution": "pluto",
    "pluto_liquidity_check": "pluto",
    "pluto_set_risk_limits": "pluto",
    "pluto_risk_limits_check": "pluto",
    "pluto_risk_report": "pluto",
    "pluto_monte_carlo": "pluto",
    "pluto_bond_calc": "pluto",
    "pluto_tbill_yield": "pluto",
    "pluto_add_bond": "pluto",
    "pluto_list_bonds": "pluto",
    "pluto_remove_bond": "pluto",
    "pluto_rate_shock": "pluto",
    "pluto_bond_ladder": "pluto",
    "pluto_credit_loss": "pluto",
    "pluto_compare_post_tax_yield": "pluto",
    "pluto_yield_curve": "pluto",
    "pluto_deposit_insurance_check": "pluto",
    "pluto_dcf_valuation": "pluto",
    "pluto_reverse_dcf": "pluto",
    "pluto_comparable_valuation": "pluto",
    "pluto_dupont_analysis": "pluto",
    "pluto_altman_z": "pluto",
    "pluto_piotroski_f": "pluto",
    "pluto_beneish_m": "pluto",
    "pluto_roic_wacc": "pluto",
    "pluto_fcf_analysis": "pluto",
    "pluto_earnings_quality": "pluto",
    "pluto_debt_sustainability": "pluto",
    "pluto_price_forecast": "pluto",
    "pluto_volatility_forecast": "pluto",
    "pluto_market_regime": "pluto",
    "pluto_cointegration_check": "pluto",
    "pluto_optimize_allocation": "pluto",
    "pluto_efficient_frontier": "pluto",
    "pluto_tail_risk": "pluto",
    "pluto_wealth_simulation": "pluto",
    "pluto_safe_withdrawal": "pluto",
    "pluto_human_capital": "pluto",
    "pluto_job_loss_runway": "pluto",
    "pluto_prepay_or_invest": "pluto",
    "pluto_opportunity_cost": "pluto",
    "pluto_inflation_drag": "pluto",
    "pluto_lifestyle_inflation": "pluto",
    "pluto_counterfactual": "pluto",
    "pluto_behaviour_check": "pluto",
    "ares_log_decision": "ares",
    "ares_review_decisions": "ares",
    "ares_red_team": "ares",
    "pluto_tax_aware_sell": "pluto",
    "pluto_reverse_stress_test": "pluto",
    "pluto_recovery_time": "pluto",
    "pluto_sensitivity_analysis": "pluto",
    "pluto_autopilot_review": "pluto",

    # --- Hephaestus (browser automation) ---
    "hephaestus_browser_action": "hephaestus",
    "hephaestus_search_web": "hephaestus",
    "hephaestus_check_flight": "hephaestus",
    "hephaestus_scrape_page": "hephaestus",
    "hephaestus_open_app": "hephaestus",
    # Page monitoring, form filling, repo summary
    "hephaestus_watch_page": "hephaestus",
    "hephaestus_list_watches": "hephaestus",
    "hephaestus_stop_watching": "hephaestus",
    "hephaestus_check_watches": "hephaestus",
    "hephaestus_fill_form": "hephaestus",
    "hephaestus_summarize_repo": "hephaestus",
    "hephaestus_price_history": "hephaestus",
    "hephaestus_site_check": "hephaestus",
    "hephaestus_port_check": "hephaestus",
    "hephaestus_repo_health": "hephaestus",
    "hephaestus_large_files": "hephaestus",
    "hephaestus_dev_tool": "hephaestus",
    "hephaestus_explain_error": "hephaestus",
    "hephaestus_machine_status": "hephaestus",
    "hephaestus_eng_calc": "hephaestus",
    "hephaestus_fluids_calc": "hephaestus",
    "hephaestus_mfg_calc": "hephaestus",
    "hephaestus_unit_convert": "hephaestus",
    "hephaestus_material_info": "hephaestus",
    "hephaestus_fem_solve": "hephaestus",
    "hephaestus_cad_inspect": "hephaestus",
    "hephaestus_cad_generate": "hephaestus",
    "hephaestus_mesh_part": "hephaestus",
    "hephaestus_cfd_check": "hephaestus",
    "hephaestus_print_part": "hephaestus",
    "hephaestus_gcode_check": "hephaestus",
    "hephaestus_eng_tools": "hephaestus",
    "hephaestus_ask_web": "hephaestus",
    "hephaestus_deep_research": "hephaestus",
    "hephaestus_fact_check": "hephaestus",
    "hephaestus_page_ask": "hephaestus",
    "hephaestus_browser_tabs": "hephaestus",
    "hephaestus_history_search": "hephaestus",
    "hephaestus_compare_pages": "hephaestus",
    "hephaestus_video_summary": "hephaestus",
    "hephaestus_text_tool": "hephaestus",
    "hephaestus_web_agent": "hephaestus",
    "hephaestus_agent_continue": "hephaestus",
    "hephaestus_web_tasks": "hephaestus",
    "hephaestus_task_cancel": "hephaestus",
    "hephaestus_connect_browser": "hephaestus",
    "hephaestus_analyse_object": "hephaestus",
    "hephaestus_design_history": "hephaestus",
    "hephaestus_design_compare": "hephaestus",
    "hephaestus_design_revert": "hephaestus",
}

# Every canonical intent name. This is what core/nlu.py uses both as the
# JSON-schema enum constraint sent to Ollama (see HestiaNLU._build_schema())
# and as the fallback whitelist if config/nlu_prompt.txt can't be parsed.
ALL_INTENTS: frozenset[str] = frozenset(INTENT_MODULE_MAP)


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------
# Clients that integrate against the intent set — the Telegram bot, the web
# UI's command palette, any future mobile/PWA client, the sync API — cached
# their own copy of "what intents exist" with no way to tell that the
# server's copy had changed underneath them. The symptom is a client
# offering a button for an intent the server no longer routes, or missing
# one it now does, with no error anywhere.
# Two values, deliberately separate:
#   REGISTRY_VERSION   Hand-bumped, semantic. MAJOR when an intent is
#                      REMOVED or REASSIGNED to a different module (a
#                      breaking change for any client that hardcoded it);
#                      MINOR when intents are added (backwards compatible).
#                      Clients compare major versions to decide whether to
#                      refuse to start or merely refresh.
#   registry_fingerprint()  Derived, exact. Changes on ANY edit to the map,
#                      including ones a human forgot to bump the version
#                      for. Clients cache it and re-fetch the intent list
#                      when it differs — no judgement call required.
# Bump REGISTRY_VERSION in the same commit that edits INTENT_MODULE_MAP.
# tests/test_registry_contract.py asserts the version is well-formed and
# that the fingerprint is stable across imports.
REGISTRY_VERSION: str = "3.48.0"


def registry_fingerprint() -> str:
    """Short, stable hash of the full intent->module mapping.

    Order-independent (the map is sorted before hashing) so reordering
    entries for readability doesn't look like a breaking change, while any
    real addition, removal or reassignment does.

    Returns:
        str: The registry fingerprint.
    """
    import hashlib

    payload = ";".join(f"{k}={v}" for k, v in sorted(INTENT_MODULE_MAP.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def registry_info() -> dict:
    """Version metadata for clients and the /health endpoints.

    Kept as a plain dict (no dataclass) so it can be returned straight
    from FastAPI and the sync API without a serialiser.

    Returns:
        dict: The registry info.
    """
    return {
        "version": REGISTRY_VERSION,
        "fingerprint": registry_fingerprint(),
        "intent_count": len(INTENT_MODULE_MAP),
        "module_count": len(set(INTENT_MODULE_MAP.values())),
    }


def module_for_intent(intent: str) -> str | None:
    """Return the module name that owns *intent*, or None if unregistered.

    Args:
        intent (str): Return the module name that owns *intent*, or None if unregistered.

    Returns:
        str | None: The module for intent.
    """
    return INTENT_MODULE_MAP.get(intent)


def strip_module_prefix(intent: str) -> str:
    """Remove a known module prefix from *intent*, if present.

    Args:
        intent (str): Remove a known module prefix from *intent*, if present.

    Returns:
        str: The cleaned module prefix.
    """
    for prefix in MODULE_PREFIXES:
        if intent.startswith(prefix):
            return intent[len(prefix):]
    return intent


# ---------------------------------------------------------------------------
# Risk classes
# ---------------------------------------------------------------------------
# READ        no side effects
# WRITE       creates/changes the user's own data (reversible-ish)
# DESTRUCTIVE deletes/forgets/cancels data; needs confirmation
# EXTERNAL    acts on the outside world (sends mail, books, syncs brokers)
import re as _re

READ, WRITE, DESTRUCTIVE, EXTERNAL = "READ", "WRITE", "DESTRUCTIVE", "EXTERNAL"

_RISK_OVERRIDES: dict[str, str] = {
    "abandon_goal": DESTRUCTIVE, "ares_delete_playbook": DESTRUCTIVE,
    "cancel_reminder": DESTRUCTIVE, "delete_events": DESTRUCTIVE,
    "delete_notes": DESTRUCTIVE, "dionysus_clear_group_outing": DESTRUCTIVE,
    "forget_fact": DESTRUCTIVE, "hephaestus_stop_watching": DESTRUCTIVE,
    "iris_forget_faces": DESTRUCTIVE, "metis_clear_style_profile": DESTRUCTIVE,
    "remove_goal": DESTRUCTIVE, "remove_habit": DESTRUCTIVE,
    "unmark_holiday": DESTRUCTIVE,
    # Removing a saved bill, loan, goal or bond deletes data you typed in: destructive, so it can be undone.
    "pluto_remove_bill": DESTRUCTIVE, "pluto_remove_loan": DESTRUCTIVE, "pluto_remove_target": DESTRUCTIVE,
    "pluto_remove_bond": DESTRUCTIVE,
    "send_email": EXTERNAL, "create_event": EXTERNAL, "book_meeting_slot": EXTERNAL,
    "todoist_add_task": EXTERNAL, "todoist_complete_task": EXTERNAL,
    "pluto_sync_broker": EXTERNAL, "obsidian_sync": EXTERNAL,
    "hephaestus_search_web": EXTERNAL,
    # The workshop: site_check reaches the internet (never guessed); the rest only read and measure.
    "hephaestus_site_check": EXTERNAL,
    "hephaestus_machine_status": READ, "hephaestus_port_check": READ, "hephaestus_repo_health": READ,
    "hephaestus_large_files": READ, "hephaestus_dev_tool": READ, "hephaestus_explain_error": READ,
    "self_check": WRITE, "learning_report": READ, "forget_learned": WRITE,
    # The Oracle only reads other modules (its own snapshots and forecasts are bookkeeping).
    "oracle_habit_mood_correlation": READ, "oracle_burnout_risk": READ, "oracle_collisions": READ,
    "oracle_pace_forecast": READ, "oracle_weekly_foresight": READ, "oracle_calibration": READ,
    "metis_translate_text": READ, "metis_compose_email": READ,
    # Hestia's own platform: reading plans, trust and alerts changes nothing.
    "plans_pending": READ, "autonomy_status": READ, "rule_list": READ, "attention_top": READ,
    "artemis_goal_drift": READ, "artemis_next_actions": READ,
    "mnemosyne_fact_provenance": READ, "mnemosyne_contradictions": READ, "mnemosyne_person_info": READ,
    "mnemosyne_people_list": READ, "mnemosyne_lifelog": READ,
    "athena_reading_list": READ, "athena_find_disagreements": READ,
    "hephaestus_design_history": READ, "hephaestus_design_compare": READ,
    "apollo_baselines": READ, "apollo_regimen_status": READ,
    "ares_red_team": READ,
    "dionysus_what_fits": READ,
    "pluto_autopilot_review": READ,
    "metis_project_status": READ,
    "orpheus_bible_show": READ, "orpheus_continuity_check": READ,
    # The engineering workshop: calculations and analyses only read; generating, repairing, meshing and slicing write
    # new files next to yours (never overwriting).
    "hephaestus_eng_calc": READ, "hephaestus_fluids_calc": READ, "hephaestus_mfg_calc": READ,
    "hephaestus_unit_convert": READ, "hephaestus_material_info": READ, "hephaestus_fem_solve": READ,
    "hephaestus_cfd_check": READ, "hephaestus_gcode_check": READ, "hephaestus_eng_tools": READ,
    "hephaestus_cad_inspect": WRITE, "hephaestus_cad_generate": WRITE, "hephaestus_mesh_part": WRITE,
    "hephaestus_print_part": WRITE,
    # Navigator: anything that reaches out to the web is EXTERNAL (never guessed by the offline classifier); reading
    # your own tabs/history/clipboard is READ; closing tabs, agent permissions and shortcuts are WRITE.
    "hephaestus_ask_web": EXTERNAL, "hephaestus_deep_research": EXTERNAL, "hephaestus_fact_check": EXTERNAL,
    "hephaestus_page_ask": EXTERNAL, "hephaestus_compare_pages": EXTERNAL, "hephaestus_video_summary": EXTERNAL,
    "hephaestus_web_agent": EXTERNAL, "hephaestus_agent_continue": EXTERNAL,
    "hephaestus_history_search": READ, "hephaestus_text_tool": READ, "hephaestus_web_tasks": READ,
    "hephaestus_browser_tabs": WRITE, "hephaestus_task_cancel": WRITE, "hephaestus_connect_browser": WRITE,
    "shortcut_save": WRITE, "shortcut_list": READ, "shortcut_delete": WRITE,
    # Knowledge modules: removing a document asks first (in Athena); reading text and naming places write to Iris.
    "athena_library": READ, "athena_summarize_document": READ, "athena_ask_document": READ,
    "athena_extract_values": READ, "athena_remove_document": DESTRUCTIVE,
    "iris_read_text": WRITE, "iris_ask_photo": READ, "iris_scan_text": WRITE, "iris_resolve_places": WRITE,
    # The laptop index (scanning reads your files and writes the local index; nothing leaves the machine),
    # the memory web view, photo identification and the engineering analysis (writes CAD files).
    "athena_scan_laptop": WRITE, "athena_scan_status": READ, "athena_find_anywhere": READ, "athena_add_found": WRITE,
    "mnemosyne_memory_web": WRITE, "iris_identify": WRITE, "hephaestus_analyse_object": WRITE,
    # Chronos clock maths are lookups; timers, stopwatch and countdowns keep state. Metis' check only reads;
    # converting or proofreading a file writes a new copy next to it (never over the original).
    "chronos_convert_time": READ, "chronos_meeting_planner": READ, "chronos_date_math": READ,
    "chronos_find_free_time": READ, "chronos_air_quality": READ, "chronos_sun_times": READ,
    "chronos_timer": WRITE, "chronos_stopwatch": WRITE, "chronos_countdown": WRITE,
    "metis_technical_check": READ, "metis_convert_spelling": WRITE, "metis_proofread_file": WRITE,
    "take_note": WRITE, "learn_fact": WRITE, "save_name": WRITE,
    "set_reminder": WRITE, "add_habit": WRITE, "add_goal": WRITE,
    "pluto_log_expense": WRITE,
}
_READ_RE = _re.compile(
    r"^(?:get|list|show|search|find|check|what|query|lookup|recall|explain|"
    r"audit|review|summar|compare|status|read|view)|_(?:get|list|search|status|"
    r"summary|report|stats|lookup|query)(?:_|$)|^chat$")


_RENAMES: Optional[dict[str, str]] = None


def canonical_intent(intent: str) -> str:
    """Return the current name of *intent*, following ``config/intent_renames.yaml``.

    An intent that moved to another module (``apollo_habit_mood_correlation``
    became ``oracle_habit_mood_correlation``) keeps working under its old name.

    Args:
        intent (str): Intent name, old or new.

    Returns:
        str: The registered name.
    """
    global _RENAMES
    if _RENAMES is None:
        import yaml
        from pathlib import Path
        p = Path(__file__).resolve().parents[2] / "config" / "intent_renames.yaml"
        try:
            _RENAMES = {str(k): str(v) for k, v in (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).items()}
        except (OSError, ValueError):
            _RENAMES = {}
    return _RENAMES.get(intent, intent)


def risk_for(intent: str) -> str:
    """Risk class for an intent (override table first, then name heuristics).

    Args:
        intent (str): Intent name.

    Returns:
        str: The risk for.
    """
    if intent in _RISK_OVERRIDES:
        return _RISK_OVERRIDES[intent]
    bare = strip_module_prefix(intent) if intent else ""
    if intent in _RISK_OVERRIDES or bare in _RISK_OVERRIDES:
        return _RISK_OVERRIDES[bare]
    if _READ_RE.search(intent or "") or _READ_RE.search(bare):
        return READ
    return WRITE


# Destructive intents whose module has NO confirmation flow of its own; the
# orchestrator asks "say yes" before dispatching them. (forget_fact,
# delete_notes and Hermes' deletions already confirm inside their module.)
ORCHESTRATOR_CONFIRMED: frozenset[str] = frozenset({
    "remove_habit", "remove_goal", "abandon_goal", "ares_delete_playbook",
    "iris_forget_faces", "metis_clear_style_profile", "hephaestus_stop_watching",
    "dionysus_clear_group_outing",
})
