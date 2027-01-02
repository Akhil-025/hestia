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
    "prometheus_",
    "mnemosyne_",
    "metis_",
    "tethys_",
    "charon_",
    "aeolus_",
    "soteria_",
    "demeter_",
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
    "plan_settle": "core",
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
    "agent_run": "core",
    "agent_report": "core",
    "agent_abilities": "core",
    "device_list": "core",
    "device_status": "core",
    "device_where": "core",
    "device_find_file": "core",
    "device_get_file": "core",
    "device_send": "core",
    "device_show": "core",
    "device_ring": "core",
    "device_open": "core",
    "device_control": "core",
    "device_wake": "core",
    "device_clipboard": "core",
    "device_add": "core",
    "device_remove": "core",
    "phone_do": "core",
    "phone_number": "core",
    "job_start": "core",
    "job_list": "core",
    "job_cancel": "core",
    "job_retry": "core",
    "job_estimate": "core",
    "answer_check": "core",
    "objective_add": "core",
    "opportunity_watch": "core",
    "watching_list": "core",
    "watching_stop": "core",
    "briefing": "core",
    "safety_stop": "core",
    "safety_resume": "core",
    "safety_log": "core",
    "safety_rules": "core",
    "workflow_list": "core",
    "workflow_run": "core",
    "workflow_approve": "core",
    "workflow_switch": "core",
    "workflow_delete": "core",
    "workflow_record": "core",
    "workflow_save": "core",
    "workflow_suggest": "core",
    "model_choice": "core",
    "tool_list": "core",
    "tool_use": "core",
    "vault_list": "core",
    "backup_encrypted": "core",
    "resource_status": "core",
    "prompt_versions": "core",
    "prompt_back": "core",
    "repair_propose": "core",
    "repair_apply": "core",
    "device_screen": "core",
    "device_abilities": "core",
    "model_ask": "core",
    "device_usage": "core",
    "device_day": "core",
    "device_sync": "core",
    "device_dashboard": "core",
    "api_status": "core",
    "api_key_help": "core",
    "api_test": "core",
    "ask_free_model": "core",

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
    "mnemosyne_exam_plan": "mnemosyne",
    "mnemosyne_knowledge_map": "mnemosyne",
    "mnemosyne_fact_then": "mnemosyne",
    "mnemosyne_tidy": "mnemosyne",
    "mnemosyne_privacy": "mnemosyne",
    "mnemosyne_search_all": "mnemosyne",
    "mnemosyne_wishes": "mnemosyne",
    "mnemosyne_syllabus": "mnemosyne",
    "mnemosyne_topic_result": "mnemosyne",
    "mnemosyne_study_next": "mnemosyne",
    "mnemosyne_exam_questions": "mnemosyne",
    "mnemosyne_exam_answers": "mnemosyne",
    "mnemosyne_course_start": "mnemosyne",
    "mnemosyne_course_today": "mnemosyne",
    "mnemosyne_course_answer": "mnemosyne",
    "mnemosyne_course_review": "mnemosyne",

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
    "chronos_plan_week": "chronos",
    "chronos_time_audit": "chronos",
    "chronos_replan_missed": "chronos",
    "chronos_earthquakes": "chronos",
    "chronos_disaster_alerts": "chronos",
    "chronos_on_this_day": "chronos",
    "chronos_space": "chronos",
    "chronos_forecasts_agree": "chronos",
    "chronos_air_station": "chronos",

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
    "hermes_commitments": "hermes",
    "hermes_meeting_brief": "hermes",
    "hermes_triage": "hermes",
    "hermes_keep_touch": "hermes",
    "hermes_meetings_brief": "hermes",
    "hermes_promise_log": "hermes",
    "hermes_promise_set": "hermes",
    "hermes_cancel_event": "hermes",
    "hermes_next_event": "hermes",
    "hermes_am_i_free": "hermes",
    "hermes_move_event": "hermes",
    "hermes_mail_to_event": "hermes",
    "hermes_open_mail": "hermes",
    "hermes_mail_summary": "hermes",
    "hermes_reply": "hermes",
    "hermes_forward": "hermes",
    "hermes_file_mail": "hermes",
    "hermes_attachments": "hermes",
    "hermes_mail_code": "hermes",
    "hermes_newsletters": "hermes",
    "hermes_unsubscribe": "hermes",
    "hermes_contact": "hermes",
    "hermes_watch_mail": "hermes",
    "hermes_connection": "hermes",
    "hermes_write_mail": "hermes",
    "hermes_find_mail": "hermes",
    "hermes_remind_before": "hermes",
    "hermes_send_later": "hermes",
    "hermes_outbox": "hermes",
    "hermes_snooze": "hermes",
    "hermes_mail_rule": "hermes",
    "hermes_mail_dues": "hermes",
    "hermes_parcels": "hermes",
    "hermes_mail_tickets": "hermes",
    "hermes_mail_files": "hermes",
    "hermes_conversation": "hermes",
    "hermes_mail_task": "hermes",
    "hermes_mail_group": "hermes",
    "hermes_send_file": "hermes",
    "hermes_mail_brief": "hermes",
    "push_phone": "core",
    "post_channel": "core",
    "notion_pages": "core",
    "team_run": "core",
    "team_report": "core",
    "team_stop": "core",
    "team_rate": "core",
    "team_wish": "core",
    "team_who": "core",
    "team_teach": "core",
    "team_lesson": "core",
    "team_lessons": "core",
    "alexa_status": "core",
    "pv_project_run": "core",
    "pv_project_correct": "core",
    "pv_project_show": "core",
    "joint_study": "core",
    "joint_deadlines": "core",
    "joint_receipt": "core",
    "joint_travel_check": "core",
    "joint_meals": "core",
    "hardware_checks": "core",
    "hardware_check_set": "core",
    "day_desk": "core",
    "work_check": "core",
    "coach_review": "core",
    "coach_rules": "core",
    "routine_list": "core",
    "routine_set": "core",
    "cloud_switch": "core",
    "cloud_sent": "core",
    "hear_teach": "core",
    "hear_taught": "core",
    "mcp_access": "core",
    "mcp_apps": "core",
    "mcp_waiting": "core",
    "mcp_decide": "core",
    "mcp_answer": "core",
    "mcp_given": "core",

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
    "athena_verify_claim": "athena",
    "athena_topic_map": "athena",
    "athena_find_papers": "athena",
    "athena_check_references": "athena",
    "athena_literature_matrix": "athena",
    "athena_equation": "athena",
    "athena_log_experiment": "athena",
    "athena_experiment_result": "athena",
    "athena_experiments": "athena",
    "athena_venues": "athena",
    "athena_finding_add": "athena",
    "athena_findings": "athena",
    "athena_free_copy": "athena",
    "athena_datasets": "athena",
    "athena_wikipedia": "athena",
    "athena_teaching_plan": "athena",
    "athena_contract_review": "athena",
    "athena_zotero": "athena",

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
    "iris_photo_events": "iris",
    "iris_best_shots": "iris",
    "iris_transcribe": "iris",
    "iris_watch_video": "iris",
    "iris_screen": "iris",
    "iris_read_table": "iris",
    "iris_read_drawing": "iris",
    "iris_read_handwriting": "iris",
    "iris_media_search": "iris",
    "iris_explain_picture": "iris",
    "iris_look": "iris",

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
    "artemis_project_plan": "artemis",
    "artemis_habit_forecast": "artemis",
    "artemis_okr_set": "artemis",
    "artemis_okr_update": "artemis",
    "artemis_okr_show": "artemis",
    "artemis_career_gap": "artemis",
    "artemis_resume_set": "artemis",
    "artemis_todo_add": "artemis",
    "artemis_todo_show": "artemis",
    "artemis_todo_done": "artemis",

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
    "oracle_drivers": "oracle",
    "oracle_changes": "oracle",
    "oracle_experiment": "oracle",
    "oracle_experiment_result": "oracle",
    "apollo_burnout_check": "apollo",
    "apollo_baselines": "apollo",
    "apollo_regimen_add": "apollo",
    "apollo_regimen_log": "apollo",
    "apollo_regimen_status": "apollo",
    "apollo_training_load": "apollo",
    "apollo_readiness": "apollo",
    "apollo_training_plan": "apollo",
    "apollo_nutrition": "apollo",
    "apollo_sleep_rhythm": "apollo",
    "apollo_workout_now": "apollo",
    "apollo_movement": "apollo",
    "apollo_record_add": "apollo",
    "apollo_records": "apollo",
    "apollo_lab_add": "apollo",
    "apollo_lab_trend": "apollo",
    "apollo_medicine_add": "apollo",
    "apollo_medicine_taken": "apollo",
    "apollo_visit_prep": "apollo",
    "apollo_record_delete": "apollo",
    "apollo_food_database": "apollo",
    "apollo_barcode": "apollo",
    "apollo_medicine_label": "apollo",
    "apollo_eating_advice": "apollo",
    "apollo_support": "apollo",
    "apollo_first_aid": "apollo",
    "apollo_symptoms": "apollo",
    "apollo_emergency_card": "apollo",
    "apollo_vital_log": "apollo",
    "apollo_vital_trend": "apollo",
    "apollo_health_profile": "apollo",
    "apollo_body_numbers": "apollo",
    "apollo_heart_zones": "apollo",
    "apollo_body_signals": "apollo",
    "apollo_lab_explain": "apollo",
    "apollo_lab_import": "apollo",
    "apollo_risk_check": "apollo",
    "apollo_medical_calc": "apollo",
    "apollo_medicine_mix": "apollo",
    "apollo_checkups": "apollo",
    "apollo_health_topic": "apollo",
    "apollo_evidence": "apollo",
    "apollo_breathe": "apollo",
    "apollo_mind_check": "apollo",
    "apollo_mind_answer": "apollo",
    "apollo_strength_log": "apollo",
    "apollo_strength_progress": "apollo",
    "apollo_race_time": "apollo",
    "apollo_outside": "apollo",
    "apollo_quit_smoking": "apollo",
    "apollo_caffeine": "apollo",
    "apollo_bedtime": "apollo",
    "apollo_triggers": "apollo",
    "apollo_cycle": "apollo",
    "apollo_nutrient_gaps": "apollo",
    "apollo_health_check": "apollo",
    "apollo_health_report": "apollo",
    "apollo_import_workout": "apollo",

    # --- Tethys (looking after this laptop) ---
    "tethys_inspect": "tethys",
    "tethys_change": "tethys",
    "tethys_run_script": "tethys",
    "tethys_scripts": "tethys",
    "tethys_history": "tethys",
    "tethys_undo": "tethys",
    "tethys_snapshot": "tethys",
    "tethys_compare": "tethys",
    "tethys_restore": "tethys",
    "tethys_report": "tethys",
    "tethys_capabilities": "tethys",
    "tethys_diagnose": "tethys",
    "tethys_disk_forecast": "tethys",
    "tethys_organise": "tethys",
    "tethys_organise_undo": "tethys", "tethys_calc_edit": "tethys", "tethys_office_check": "tethys", "tethys_calc_undo": "tethys",
    "tethys_copies": "tethys",
    "tethys_copies_aside": "tethys",
    "tethys_workspace_save": "tethys",
    "tethys_workspace_open": "tethys",
    "tethys_workspace_list": "tethys",
    "tethys_controls": "tethys",
    "tethys_press": "tethys",
    "tethys_screen_do": "tethys",
    "tethys_screen_stop": "tethys",
    "tethys_screen_mode": "tethys",
    "tethys_screen_learn": "tethys",
    "tethys_screen_log": "tethys",
    "tethys_app_time": "tethys",
    "tethys_make_folder": "tethys",
    "tethys_graphics_card": "tethys",
    "tethys_sound": "tethys",
    "tethys_playback": "tethys",
    "tethys_brightness": "tethys",
    "tethys_window": "tethys",
    "tethys_open_place": "tethys",
    "tethys_screenshot": "tethys",
    "tethys_rest": "tethys",
    "tethys_battery": "tethys",
    "tethys_new_file": "tethys",
    "tethys_phone_screen": "tethys",

    # --- Charon (travel) ---
    "charon_trip": "charon",
    "charon_trips": "charon",
    "charon_booking": "charon",
    "charon_bookings": "charon",
    "charon_search": "charon",
    "charon_itinerary": "charon",
    "charon_visa": "charon",
    "charon_document": "charon",
    "charon_trip_money": "charon",
    "charon_destination": "charon",
    "charon_companion": "charon",
    "charon_disruption": "charon",
    "charon_loyalty": "charon",
    "charon_travel_prefs": "charon",
    "charon_travel_stats": "charon",
    "charon_best_dates": "charon",
    "charon_jet_lag": "charon",
    "charon_pin_code": "charon",
    "charon_live_flight": "charon",
    "charon_traffic": "charon",
    "charon_charging": "charon",
    "charon_country": "charon",

    # --- Aeolus (the house) ---
    "aeolus_control": "aeolus",
    "aeolus_status": "aeolus",
    "aeolus_devices": "aeolus",
    "aeolus_firmware": "aeolus",
    "aeolus_automation": "aeolus",
    "aeolus_automation_list": "aeolus",
    "aeolus_energy": "aeolus",
    "aeolus_environment": "aeolus",
    "aeolus_water": "aeolus",
    "aeolus_presence": "aeolus",
    "aeolus_security": "aeolus",
    "aeolus_insights": "aeolus",
    "aeolus_connection": "aeolus",
    "aeolus_properties": "aeolus",
    "aeolus_dashboard": "aeolus",
    "aeolus_simulate": "aeolus",
    "aeolus_preheat": "aeolus",
    "aeolus_energy_saver": "aeolus",
    "aeolus_solar_forecast": "aeolus",
    "aeolus_battery_plan": "aeolus",
    "aeolus_best_time": "aeolus",
    "aeolus_climate_plan": "aeolus",
    "aeolus_breakdown": "aeolus",
    "aeolus_appliance_health": "aeolus",
    "aeolus_air_advice": "aeolus",
    "aeolus_home_map": "aeolus",
    "aeolus_tv": "aeolus",
    # --- Soteria (safety) ---
    "soteria_check": "soteria",
    "soteria_secure": "soteria",
    "soteria_changes": "soteria",
    "soteria_undo": "soteria",
    "soteria_filter": "soteria",
    "soteria_site": "soteria",
    "soteria_blocked": "soteria",
    "soteria_router": "soteria",
    "soteria_network": "soteria",
    "soteria_watch": "soteria",
    "soteria_name_device": "soteria",
    "soteria_device_rule": "soteria",
    "soteria_vpn": "soteria",
    "soteria_vpn_device": "soteria",
    "soteria_malware": "soteria",
    "soteria_file": "soteria",
    "soteria_quarantine": "soteria",
    "soteria_status": "soteria",
    "soteria_check_link": "soteria",
    "soteria_check_address": "soteria",
    "soteria_domain": "soteria",
    "soteria_breached_company": "soteria",
    "soteria_cve": "soteria",
    "soteria_exploited": "soteria",
    "soteria_device_maker": "soteria",
    "soteria_fortress": "soteria",
    "soteria_bubble": "soteria",
    "soteria_guards": "soteria",
    "soteria_camera": "soteria",
    "soteria_talking": "soteria",
    "soteria_leaks": "soteria",
    "soteria_passwords": "soteria",
    "soteria_scam": "soteria",
    "soteria_scan": "soteria",
    "soteria_safe_browser": "soteria",
    "soteria_room": "soteria",
    "soteria_shred": "soteria",
    "soteria_behind": "soteria",
    "soteria_safebox": "soteria",
    "soteria_family": "soteria",
    "soteria_tunnel": "soteria",

    # --- Demeter (the kitchen) ---
    "demeter_pantry_add": "demeter",
    "demeter_pantry_show": "demeter",
    "demeter_pantry_use": "demeter",
    "demeter_expiring": "demeter",
    "demeter_leftovers": "demeter",
    "demeter_shopping_add": "demeter",
    "demeter_shopping_show": "demeter",
    "demeter_shopping_done": "demeter",
    "demeter_recipe_show": "demeter",
    "demeter_recipe_find": "demeter",
    "demeter_recipe_save": "demeter",
    "demeter_recipe_list": "demeter",
    "demeter_recipe_rate": "demeter",
    "demeter_recipe_delete": "demeter",
    "demeter_what_to_cook": "demeter",
    "demeter_recipe_invent": "demeter",
    "demeter_cook_start": "demeter",
    "demeter_cook_step": "demeter",
    "demeter_cook_ask": "demeter",
    "demeter_cook_clock": "demeter",
    "demeter_cook_finish": "demeter",
    "demeter_meal_plan": "demeter",
    "demeter_meal_today": "demeter",
    "demeter_meal_swap": "demeter",
    "demeter_plan_shopping": "demeter",
    "demeter_ready_at": "demeter",
    "demeter_substitute": "demeter",
    "demeter_convert": "demeter",
    "demeter_food_safety": "demeter",
    "demeter_cooking_time": "demeter",
    "demeter_rescue": "demeter",
    "demeter_dough": "demeter",
    "demeter_in_season": "demeter",
    "demeter_food_prefs": "demeter",
    "demeter_good_for_me": "demeter",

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
    "orpheus_scan_meter": "orpheus",
    "orpheus_find_rhymes": "orpheus",
    "orpheus_story_arc": "orpheus",
    "orpheus_make_clip": "orpheus",
    "orpheus_make_song": "orpheus",
    "orpheus_make_music": "orpheus",
    "orpheus_make_film": "orpheus",
    "orpheus_make_audiobook": "orpheus",
    "orpheus_make_comic": "orpheus",
    "orpheus_make_picture": "orpheus",
    "orpheus_speak_as": "orpheus",
    "orpheus_voices": "orpheus",
    "orpheus_my_works": "orpheus",
    "orpheus_make_again": "orpheus",
    "orpheus_soundscape": "orpheus",
    "orpheus_studio_check": "orpheus",
    "orpheus_make_any": "orpheus",
    "orpheus_convert": "orpheus",
    "orpheus_can_make": "orpheus",
    "orpheus_narrate": "orpheus",
    "orpheus_content_week": "orpheus",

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
    "metis_deep_review": "metis",
    "metis_compare_drafts": "metis",
    "metis_check_spreadsheet": "metis",
    "metis_make_spreadsheet": "metis",
    "metis_ask_table": "metis",
    "metis_make_file": "metis",
    "metis_invoice": "metis",
    "metis_invoice_details": "metis",
    "metis_define_word": "metis",
    "metis_other_words": "metis",
    "metis_quick_translation": "metis",
    "metis_free_photo": "metis",
    "metis_ideas": "metis",
    "metis_combine": "metis",
    "metis_unblock": "metis",
    "metis_concept": "metis",
    "metis_character": "metis",
    "metis_screenplay": "metis",
    "metis_series": "metis",
    "metis_slogans": "metis",
    "metis_explain_again": "metis",
    "metis_judge_answer": "metis",
    "metis_feedback_themes": "metis",
    "metis_process_guide": "metis",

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
    "dionysus_taste_profile": "dionysus",
    "dionysus_marathon": "dionysus",
    "dionysus_where_to_watch": "dionysus",
    "dionysus_trending": "dionysus",
    "dionysus_tv_schedule": "dionysus",
    "dionysus_podcast": "dionysus",
    "dionysus_radio": "dionysus",
    "dionysus_book": "dionysus",
    "dionysus_anime": "dionysus",
    "dionysus_game_lookup": "dionysus",
    "dionysus_free_games": "dionysus",
    "dionysus_similar_artists": "dionysus",
    "dionysus_sport": "dionysus",
    "dionysus_fun": "dionysus",
    "dionysus_songs": "dionysus",
    "dionysus_game_move": "dionysus",
    "dionysus_party_game": "dionysus",
    "dionysus_party_room": "dionysus",
    "dionysus_party_checklist": "dionysus",
    "dionysus_party_quantities": "dionysus",
    "dionysus_party_playlist": "dionysus",
    "dionysus_karaoke": "dionysus",
    "dionysus_drink": "dionysus",
    "dionysus_drink_count": "dionysus",
    "dionysus_party_plan": "dionysus",
    "dionysus_party_show": "dionysus",
    "dionysus_party_guests": "dionysus",
    "dionysus_party_timeline": "dionysus",
    "dionysus_party_invite": "dionysus",
    "dionysus_party_costs": "dionysus",
    "dionysus_party_theme": "dionysus",
    "dionysus_gift_ideas": "dionysus",
    "dionysus_date_night": "dionysus",
    "dionysus_play": "dionysus",
    "dionysus_game_scores": "dionysus",
    "dionysus_roll": "dionysus",
    "dionysus_choose": "dionysus",
    "dionysus_teams": "dionysus",
    "dionysus_secret_santa": "dionysus",
    "dionysus_party_prompt": "dionysus",
    "dionysus_scavenger_hunt": "dionysus",
    "dionysus_bucket_list": "dionysus",
    "dionysus_fun_diary": "dionysus",
    "dionysus_listen": "dionysus",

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
    "ares_decision_value": "ares",
    "ares_pairwise_ranking": "ares",
    "ares_update_belief": "ares",
    "ares_game_theory": "ares",
    "ares_break_plan": "ares",
    "ares_decision_entry": "ares",
    "ares_look_back": "ares",
    "ares_judgement": "ares",
    "ares_deal_set": "ares",
    "ares_deal_review": "ares",
    "ares_compare_criteria": "ares",
    "pluto_tax_aware_sell": "pluto",
    "pluto_reverse_stress_test": "pluto",
    "pluto_recovery_time": "pluto",
    "pluto_sensitivity_analysis": "pluto",
    "pluto_autopilot_review": "pluto",
    "pluto_cash_flow": "pluto",
    "pluto_split_savings": "pluto",
    "pluto_set_pay_day": "pluto",
    "pluto_reconcile": "pluto",
    "pluto_subscriptions": "pluto",
    "pluto_dashboard": "pluto",
    "pluto_fund_nav": "pluto",
    "pluto_gold_rate": "pluto",
    "pluto_crypto_price": "pluto",
    "pluto_company": "pluto",
    "pluto_bank_branch": "pluto",
    "pluto_country_figures": "pluto",
    "pluto_mandi_price": "pluto",
    "pluto_cash_forecast": "pluto",
    "pluto_receivable": "pluto",
    "pluto_share_price": "pluto",
    "pluto_fund_statement": "pluto",

    # --- Hephaestus (browser automation) ---
    "prometheus_browser_action": "prometheus",
    "prometheus_search_web": "prometheus",
    "prometheus_check_flight": "prometheus",
    "prometheus_scrape_page": "prometheus",
    "hephaestus_open_app": "hephaestus",
    # Page monitoring, form filling, repo summary
    "prometheus_watch_page": "prometheus",
    "prometheus_list_watches": "prometheus",
    "prometheus_stop_watching": "prometheus",
    "prometheus_check_watches": "prometheus",
    "prometheus_fill_form": "prometheus",
    "hephaestus_summarize_repo": "hephaestus",
    "prometheus_price_history": "prometheus",
    "prometheus_site_check": "prometheus",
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
    "prometheus_ask_web": "prometheus",
    "prometheus_deep_research": "prometheus",
    "prometheus_fact_check": "prometheus",
    "prometheus_page_ask": "prometheus",
    "prometheus_browser_tabs": "prometheus",
    "prometheus_history_search": "prometheus",
    "prometheus_compare_pages": "prometheus",
    "prometheus_video_summary": "prometheus",
    "prometheus_text_tool": "prometheus",
    "prometheus_web_agent": "prometheus",
    "prometheus_agent_continue": "prometheus",
    "prometheus_web_tasks": "prometheus",
    "prometheus_task_cancel": "prometheus",
    "prometheus_connect_browser": "prometheus",
    "hephaestus_analyse_object": "hephaestus",
    "hephaestus_design_history": "hephaestus",
    "hephaestus_design_compare": "hephaestus",
    "hephaestus_design_revert": "hephaestus",
    "hephaestus_uncertainty": "hephaestus",
    "hephaestus_optimize_design": "hephaestus",
    "hephaestus_fatigue_life": "hephaestus",
    "hephaestus_topology": "hephaestus",
    "hephaestus_math": "hephaestus",
    "hephaestus_check_units": "hephaestus",
    "hephaestus_fluid_state": "hephaestus",
    "hephaestus_optimise": "hephaestus",
    "hephaestus_pareto": "hephaestus",
    "hephaestus_sensitivity": "hephaestus",
    "hephaestus_mesh_convergence": "hephaestus",
    "hephaestus_cfd_case": "hephaestus",
    "hephaestus_run_simulation": "hephaestus",
    "hephaestus_plot": "hephaestus",
    "hephaestus_analyse_data": "hephaestus",
    "hephaestus_repo_map": "hephaestus",
    "hephaestus_code_review": "hephaestus",
    "hephaestus_dependency_check": "hephaestus",
    "hephaestus_sbom": "hephaestus",
    "hephaestus_run_code": "hephaestus",
    "hephaestus_substance": "hephaestus",
    "hephaestus_crystal": "hephaestus",
    "hephaestus_wolfram": "hephaestus",
    "hephaestus_part": "hephaestus",
    "hephaestus_package_version": "hephaestus",
    "hephaestus_still_supported": "hephaestus",
    "hephaestus_github": "hephaestus",
    "hephaestus_stack_overflow": "hephaestus",
    "hephaestus_tech_news": "hephaestus",
    "hephaestus_control": "hephaestus",
    "hephaestus_simulate": "hephaestus",
    "hephaestus_vibration": "hephaestus",
    "hephaestus_linkage": "hephaestus",
    "hephaestus_robot_arm": "hephaestus",
    "hephaestus_cycle": "hephaestus",
    "hephaestus_moist_air": "hephaestus",
    "hephaestus_heat_exchanger": "hephaestus",
    "hephaestus_battery_pack": "hephaestus",
    "hephaestus_drone": "hephaestus",
    "hephaestus_circuit": "hephaestus",
    "hephaestus_resistor": "hephaestus",
    "hephaestus_gear_train": "hephaestus",
    "hephaestus_drawing": "hephaestus",
    "hephaestus_printer": "hephaestus",
    "hephaestus_serial": "hephaestus",
    "hephaestus_experiment_plan": "hephaestus",
    "hephaestus_doe_effects": "hephaestus",
    "hephaestus_reliability": "hephaestus",
    "hephaestus_fmea": "hephaestus",
    "hephaestus_maker_plan": "hephaestus",
    "hephaestus_maker_build": "hephaestus",
    "hephaestus_maker_use": "hephaestus",
    "hephaestus_what_moved": "hephaestus",
    "hephaestus_sum": "hephaestus",
    "hephaestus_orc": "hephaestus",
    "hephaestus_sco2": "hephaestus",
    "hephaestus_combined_cycle": "hephaestus",
    "hephaestus_root_locus": "hephaestus",
    "hephaestus_solar_year": "hephaestus",
    "hephaestus_impeller": "hephaestus",
    "prometheus_news_sources": "prometheus",
    "prometheus_feed_follow": "prometheus",
    "prometheus_feed_news": "prometheus",
    "prometheus_feed_list": "prometheus",
    "prometheus_feed_stop": "prometheus",
    "prometheus_page_past": "prometheus",
    "prometheus_page_changes": "prometheus",
    "prometheus_page_archive": "prometheus",
    "prometheus_site_built": "prometheus",
    "prometheus_site_trackers": "prometheus",
    "prometheus_site_audit": "prometheus",
    "prometheus_broken_links": "prometheus",
    "prometheus_terms": "prometheus",
    "prometheus_outage": "prometheus",
    "prometheus_link_expand": "prometheus",
    "prometheus_shop_check": "prometheus",
    "prometheus_domain_ideas": "prometheus",
    "prometheus_read_later": "prometheus",
    "prometheus_saved_pages": "prometheus",
    "prometheus_saved_read": "prometheus",
    "prometheus_make_ebook": "prometheus",
    "prometheus_table_grab": "prometheus",
    "prometheus_collect": "prometheus",
    "prometheus_page_files": "prometheus",
    "prometheus_video_moment": "prometheus",
    "prometheus_video_worth": "prometheus",
    "prometheus_site_learn": "prometheus",
    "prometheus_site_ask": "prometheus",
    "prometheus_site_known": "prometheus",
    "prometheus_trends": "prometheus",
    "prometheus_opinions": "prometheus",
    "prometheus_best_price": "prometheus",
    "prometheus_small_web": "prometheus",
    "prometheus_qr_code": "prometheus",
    "prometheus_make_website": "prometheus",
    "prometheus_find_leads": "prometheus",
    "prometheus_rival_add": "prometheus",
    "prometheus_rival_report": "prometheus",
    "prometheus_weigh_evidence": "prometheus",
    "prometheus_headlines": "prometheus",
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
REGISTRY_VERSION: str = "3.658.0"


def registry_fingerprint() -> str:
    """Short, stable hash of the full intent->module mapping.

    Order-independent (the map is sorted before hashing) so reordering
    entries for readability doesn't look like a breaking change, while any
    real addition, removal or reassignment does.

    Returns:
        str: The text.
    """
    import hashlib

    payload = ";".join(f"{k}={v}" for k, v in sorted(INTENT_MODULE_MAP.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def registry_info() -> dict:
    """Version metadata for clients and the /health endpoints.

    Kept as a plain dict (no dataclass) so it can be returned straight
    from FastAPI and the sync API without a serialiser.

    Returns:
        dict: A dictionary with ``version``, ``fingerprint``, ``intent_count`` and ``module_count``.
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
        intent (str): What the request is about, such as ``chronos_set_reminder``.

    Returns:
        str | None: The module name that owns *intent*, or None if unregistered.
    """
    return INTENT_MODULE_MAP.get(intent)


def strip_module_prefix(intent: str) -> str:
    """Remove a known module prefix from *intent*, if present.

    Args:
        intent (str): What the request is about, such as ``chronos_set_reminder``.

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
    "forget_fact": DESTRUCTIVE, "prometheus_stop_watching": DESTRUCTIVE,
    "iris_forget_faces": DESTRUCTIVE, "metis_clear_style_profile": DESTRUCTIVE,
    "remove_goal": DESTRUCTIVE, "remove_habit": DESTRUCTIVE,
    "unmark_holiday": DESTRUCTIVE,
    # Removing a saved bill, loan, goal or bond deletes data you typed in: destructive, so it can be undone.
    "pluto_remove_bill": DESTRUCTIVE, "pluto_remove_loan": DESTRUCTIVE, "pluto_remove_target": DESTRUCTIVE,
    "pluto_remove_bond": DESTRUCTIVE,
    "send_email": EXTERNAL, "create_event": EXTERNAL, "book_meeting_slot": EXTERNAL,
    "todoist_add_task": EXTERNAL, "todoist_complete_task": EXTERNAL,
    "pluto_sync_broker": EXTERNAL, "obsidian_sync": EXTERNAL,
    "prometheus_search_web": EXTERNAL,
    # The workshop: site_check reaches the internet (never guessed); the rest only read and measure.
    "prometheus_site_check": EXTERNAL,
    "hephaestus_machine_status": READ, "hephaestus_port_check": READ, "hephaestus_repo_health": READ,
    "hephaestus_large_files": READ, "hephaestus_dev_tool": READ, "hephaestus_explain_error": READ,
    "self_check": WRITE, "learning_report": READ, "forget_learned": WRITE,
    # The Oracle only reads other modules (its own snapshots and forecasts are bookkeeping).
    "oracle_habit_mood_correlation": READ, "oracle_burnout_risk": READ, "oracle_collisions": READ,
    "oracle_pace_forecast": READ, "oracle_weekly_foresight": READ, "oracle_calibration": READ,
    # Tethys changes Windows, which core/undo.py can't put back, so its changes are EXTERNAL and it keeps its own undo.
    # EXTERNAL also means the offline classifier never guesses one and nothing can raise it above "ask first".
    "tethys_change": EXTERNAL, "tethys_run_script": EXTERNAL, "tethys_undo": EXTERNAL, "tethys_restore": EXTERNAL,
    "tethys_inspect": READ, "tethys_history": READ, "tethys_compare": READ, "tethys_report": READ, "tethys_capabilities": READ,
    "tethys_scripts": WRITE, "tethys_snapshot": WRITE,
    # Charon only keeps records and looks things up; it never books or pays. Unlocking and disarming in Aeolus need a yes
    # inside the module; a firmware update can't be undone, so it is EXTERNAL.
    "charon_trips": READ,
    "charon_bookings": READ,
    "charon_search": READ,
    "charon_visa": READ,
    "charon_destination": READ,
    "charon_travel_stats": READ,
    "aeolus_status": READ,
    "aeolus_automation_list": READ,
    "aeolus_energy": READ,
    "aeolus_environment": READ,
    "aeolus_water": READ,
    "aeolus_presence": READ,
    "aeolus_security": READ,
    "aeolus_insights": READ,
    "aeolus_connection": READ,
    "aeolus_dashboard": READ,
    "charon_trip": WRITE, "charon_booking": WRITE, "charon_itinerary": WRITE, "charon_document": WRITE, "charon_trip_money": WRITE,
    "charon_companion": WRITE, "charon_disruption": WRITE, "charon_loyalty": WRITE, "charon_travel_prefs": WRITE,
    "aeolus_control": WRITE, "aeolus_devices": WRITE, "aeolus_automation": WRITE, "aeolus_properties": WRITE, "aeolus_firmware": EXTERNAL,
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
    "prometheus_ask_web": EXTERNAL, "prometheus_deep_research": EXTERNAL, "prometheus_fact_check": EXTERNAL,
    "prometheus_page_ask": EXTERNAL, "prometheus_compare_pages": EXTERNAL, "prometheus_video_summary": EXTERNAL,
    "prometheus_web_agent": EXTERNAL, "prometheus_agent_continue": EXTERNAL,
    "prometheus_history_search": READ, "prometheus_text_tool": READ, "prometheus_web_tasks": READ,
    "prometheus_browser_tabs": WRITE, "prometheus_task_cancel": WRITE, "prometheus_connect_browser": WRITE,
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
    # What runs underneath and the abilities added with it (core/platform.py and the modules' *_skills.py files)
    "job_list": READ, "job_estimate": READ, "answer_check": READ, "watching_list": READ,
    "briefing": READ, "safety_log": READ, "safety_rules": READ, "workflow_list": READ,
    "workflow_suggest": READ, "model_choice": READ, "tool_list": READ, "vault_list": READ,
    "resource_status": READ, "prompt_versions": READ, "repair_propose": READ, "device_abilities": READ,
    "mnemosyne_fact_then": READ, "mnemosyne_search_all": READ, "mnemosyne_study_next": READ, "mnemosyne_exam_answers": READ,
    "athena_find_papers": READ, "athena_check_references": READ, "athena_equation": READ, "athena_experiments": READ,
    "athena_venues": READ, "athena_findings": READ, "iris_watch_video": READ, "iris_screen": READ,
    "iris_read_drawing": READ, "iris_read_handwriting": READ, "iris_media_search": READ, "hermes_triage": READ,
    "hephaestus_math": READ, "hephaestus_check_units": READ, "hephaestus_fluid_state": READ, "hephaestus_optimise": READ,
    "hephaestus_sensitivity": READ, "hephaestus_mesh_convergence": READ, "hephaestus_repo_map": READ, "hephaestus_code_review": READ,
    "hephaestus_dependency_check": READ, "pluto_subscriptions": READ, "pluto_dashboard": READ, "apollo_sleep_rhythm": READ,
    "apollo_workout_now": READ, "apollo_records": READ, "apollo_lab_trend": READ, "apollo_visit_prep": READ,
    "artemis_okr_show": READ, "metis_check_spreadsheet": READ, "metis_ask_table": READ, "tethys_copies": READ,
    "tethys_workspace_list": READ, "tethys_controls": READ, "tethys_screen_log": READ, "iris_look": READ, "aeolus_solar_forecast": READ, "aeolus_battery_plan": READ,
    "aeolus_best_time": READ, "aeolus_climate_plan": READ, "aeolus_breakdown": READ, "aeolus_appliance_health": READ,
    "aeolus_air_advice": READ, "aeolus_home_map": READ,
    # The web and the workshop (modules/prometheus, modules/hephaestus): what changes something elsewhere asks first.
    "prometheus_feed_follow": EXTERNAL, "prometheus_feed_news": READ, "prometheus_feed_list": READ, "prometheus_feed_stop": WRITE,
    "prometheus_page_past": EXTERNAL, "prometheus_page_changes": EXTERNAL, "prometheus_page_archive": EXTERNAL, "prometheus_site_built": EXTERNAL,
    "prometheus_site_trackers": EXTERNAL, "prometheus_site_audit": EXTERNAL, "prometheus_broken_links": EXTERNAL, "prometheus_terms": EXTERNAL,
    "prometheus_outage": READ, "prometheus_link_expand": EXTERNAL, "prometheus_shop_check": EXTERNAL, "prometheus_domain_ideas": EXTERNAL,
    "prometheus_read_later": EXTERNAL, "prometheus_saved_pages": READ, "prometheus_saved_read": READ, "prometheus_make_ebook": WRITE,
    "prometheus_table_grab": EXTERNAL, "prometheus_collect": EXTERNAL, "prometheus_page_files": EXTERNAL, "prometheus_video_moment": EXTERNAL,
    "prometheus_video_worth": EXTERNAL, "prometheus_site_learn": EXTERNAL, "prometheus_site_ask": READ, "prometheus_site_known": READ,
    "prometheus_trends": READ, "prometheus_opinions": EXTERNAL, "prometheus_best_price": EXTERNAL, "prometheus_small_web": EXTERNAL,
    "prometheus_qr_code": WRITE, "prometheus_make_website": WRITE, "hephaestus_control": READ, "hephaestus_simulate": READ,
    "hephaestus_vibration": READ, "hephaestus_linkage": READ, "hephaestus_robot_arm": READ, "hephaestus_cycle": READ,
    "hephaestus_moist_air": READ, "hephaestus_heat_exchanger": READ, "hephaestus_battery_pack": READ, "hephaestus_drone": READ,
    "hephaestus_circuit": READ, "hephaestus_resistor": READ, "hephaestus_gear_train": READ, "hephaestus_drawing": WRITE,
    "hephaestus_printer": READ, "hephaestus_serial": WRITE, "hephaestus_experiment_plan": WRITE, "hephaestus_doe_effects": READ,
    "hephaestus_reliability": READ, "hephaestus_fmea": WRITE,
    # The kitchen (modules/demeter). Everything stays in her own book; a meal goes to Apollo only after a yes.
    "demeter_pantry_add": WRITE, "demeter_pantry_show": READ, "demeter_pantry_use": WRITE, "demeter_expiring": READ,
    "demeter_leftovers": WRITE, "demeter_shopping_add": WRITE, "demeter_shopping_show": READ, "demeter_shopping_done": WRITE,
    "demeter_recipe_show": READ, "demeter_recipe_find": READ, "demeter_recipe_save": WRITE, "demeter_recipe_list": READ,
    "demeter_recipe_rate": WRITE, "demeter_recipe_delete": WRITE, "demeter_what_to_cook": READ, "demeter_recipe_invent": WRITE,
    "demeter_cook_start": WRITE, "demeter_cook_step": WRITE, "demeter_cook_ask": READ, "demeter_cook_clock": WRITE,
    "demeter_cook_finish": WRITE, "demeter_meal_plan": WRITE, "demeter_meal_today": READ, "demeter_meal_swap": WRITE,
    "demeter_plan_shopping": WRITE, "demeter_ready_at": READ, "demeter_substitute": READ, "demeter_convert": READ,
    "demeter_food_safety": READ, "demeter_cooking_time": READ, "demeter_rescue": READ, "demeter_dough": READ,
    "demeter_in_season": READ, "demeter_food_prefs": WRITE, "demeter_good_for_me": READ, "apollo_eating_advice": READ,
    # Health (modules/apollo). It all stays in the medical file; nothing goes to anybody.
    "apollo_support": READ, "apollo_first_aid": READ, "apollo_symptoms": READ, "apollo_emergency_card": WRITE,
    "apollo_vital_log": WRITE, "apollo_vital_trend": READ, "apollo_health_profile": WRITE, "apollo_body_numbers": READ,
    "apollo_heart_zones": READ, "apollo_body_signals": READ, "apollo_lab_explain": READ, "apollo_lab_import": WRITE,
    "apollo_risk_check": READ, "apollo_medical_calc": READ, "apollo_medicine_mix": READ, "apollo_checkups": WRITE,
    "apollo_health_topic": READ, "apollo_evidence": READ, "apollo_breathe": READ, "apollo_mind_check": WRITE,
    "apollo_mind_answer": WRITE, "apollo_strength_log": WRITE, "apollo_strength_progress": READ, "apollo_race_time": READ,
    "apollo_outside": READ, "apollo_quit_smoking": WRITE, "apollo_caffeine": WRITE, "apollo_bedtime": WRITE,
    "apollo_triggers": READ, "apollo_cycle": WRITE, "apollo_nutrient_gaps": READ, "apollo_health_check": READ,
    "apollo_health_report": WRITE,
    # Parties and games (modules/dionysus). Opening the room to guests asks by itself; invitations are only written.
    "dionysus_game_move": READ, "dionysus_party_game": WRITE, "dionysus_party_room": WRITE, "dionysus_party_checklist": WRITE,
    "dionysus_party_quantities": READ, "dionysus_party_playlist": READ, "dionysus_karaoke": READ, "dionysus_drink": READ,
    "dionysus_drink_count": READ, "dionysus_party_plan": WRITE, "dionysus_party_show": WRITE, "dionysus_party_guests": WRITE,
    "dionysus_party_timeline": READ, "dionysus_party_invite": WRITE, "dionysus_party_costs": WRITE, "dionysus_party_theme": READ,
    "dionysus_gift_ideas": READ, "dionysus_date_night": READ, "dionysus_play": READ, "dionysus_game_scores": READ,
    "dionysus_roll": READ, "dionysus_choose": READ, "dionysus_teams": READ, "dionysus_secret_santa": READ,
    "dionysus_party_prompt": READ, "dionysus_scavenger_hunt": READ, "dionysus_bucket_list": WRITE, "dionysus_fun_diary": WRITE,
    # The studio (modules/orpheus) and the ideas behind it (modules/metis). Works are new files; nothing is published.
    "orpheus_make_clip": WRITE, "orpheus_make_song": WRITE, "orpheus_make_music": WRITE, "orpheus_make_film": WRITE,
    "orpheus_make_audiobook": WRITE, "orpheus_make_comic": WRITE, "orpheus_make_picture": WRITE, "orpheus_speak_as": WRITE,
    "orpheus_voices": READ, "orpheus_my_works": WRITE, "orpheus_make_again": WRITE, "orpheus_soundscape": WRITE,
    "orpheus_studio_check": READ, "metis_ideas": READ, "metis_combine": READ, "metis_unblock": READ,
    "metis_concept": WRITE, "metis_character": WRITE, "metis_screenplay": WRITE, "metis_series": WRITE,
    "metis_slogans": READ,
    # Any other kind of file (modules/orpheus/forge.py, core/convert.py). New files only; originals stay as they are.
    "orpheus_make_any": WRITE, "orpheus_convert": WRITE, "orpheus_can_make": READ,
    # The fortress (modules/soteria/fortress.py). What changes the system asks first, and can be undone.
    "soteria_fortress": WRITE, "soteria_bubble": WRITE, "soteria_guards": WRITE, "soteria_camera": READ, "soteria_talking": READ,
    "soteria_leaks": WRITE, "soteria_passwords": READ, "soteria_scam": READ, "soteria_scan": WRITE, "soteria_safe_browser": WRITE,
    "soteria_room": WRITE, "soteria_shred": WRITE, "soteria_behind": READ, "soteria_safebox": WRITE, "soteria_family": WRITE,
    "soteria_tunnel": WRITE,
    # Hecate leads the modules as one team (modules/hecate/conductor.py). She only looks and makes; what changes something waits for a yes.
    "team_run": WRITE, "team_report": READ, "team_stop": WRITE, "team_rate": WRITE, "team_wish": WRITE,
    # Projects and everyday jobs that need several modules (modules/hestia/project_skills.py, joint_skills.py); they only offer changes.
    "pv_project_run": WRITE, "pv_project_correct": WRITE, "pv_project_show": READ, "joint_study": WRITE, "joint_deadlines": WRITE,
    "joint_receipt": WRITE, "joint_travel_check": WRITE, "joint_meals": WRITE, "hardware_checks": READ, "hardware_check_set": WRITE,
    "aeolus_tv": WRITE,
    "team_who": READ, "alexa_status": READ, "team_teach": WRITE, "team_lesson": READ, "team_lessons": READ, "athena_teaching_plan": READ,
    "metis_explain_again": READ, "metis_judge_answer": READ, "iris_explain_picture": WRITE, "orpheus_narrate": WRITE,
    # Free services on the internet (core/api_catalogue.py): they look something up; only messages to others change anything.
    "chronos_earthquakes": READ, "chronos_disaster_alerts": READ, "chronos_on_this_day": READ, "chronos_space": READ,
    "chronos_forecasts_agree": READ, "chronos_air_station": READ, "pluto_fund_nav": READ, "pluto_gold_rate": READ,
    "pluto_crypto_price": READ, "pluto_company": READ, "pluto_bank_branch": READ, "pluto_country_figures": READ,
    "pluto_mandi_price": READ, "athena_free_copy": READ, "athena_datasets": READ, "athena_wikipedia": READ,
    "hephaestus_substance": READ, "hephaestus_crystal": READ, "hephaestus_wolfram": READ, "hephaestus_part": READ,
    "hephaestus_package_version": READ, "hephaestus_still_supported": READ, "hephaestus_github": READ, "hephaestus_stack_overflow": READ,
    "hephaestus_tech_news": READ, "prometheus_news_sources": READ, "charon_pin_code": READ, "charon_live_flight": READ,
    "charon_traffic": READ, "charon_charging": READ, "charon_country": READ, "dionysus_where_to_watch": READ,
    "dionysus_trending": READ, "dionysus_tv_schedule": READ, "dionysus_podcast": READ, "dionysus_radio": READ,
    "dionysus_book": READ, "dionysus_anime": READ, "dionysus_game_lookup": READ, "dionysus_free_games": READ,
    "dionysus_similar_artists": READ, "dionysus_songs": READ, "dionysus_sport": READ, "dionysus_fun": READ, "apollo_food_database": READ,
    "apollo_barcode": READ, "apollo_medicine_label": READ, "metis_define_word": READ, "metis_other_words": READ,
    "metis_quick_translation": READ, "metis_free_photo": READ, "soteria_check_link": READ, "soteria_check_address": READ,
    "soteria_domain": READ, "soteria_breached_company": READ, "soteria_cve": READ, "soteria_exploited": READ,
    "soteria_device_maker": READ, "push_phone": WRITE, "post_channel": EXTERNAL, "notion_pages": WRITE,
    "api_status": READ, "api_key_help": READ, "api_test": READ, "ask_free_model": READ,
    "job_start": WRITE, "job_cancel": WRITE, "job_retry": WRITE, "objective_add": WRITE,
    "opportunity_watch": WRITE, "watching_stop": WRITE, "safety_stop": WRITE, "safety_resume": WRITE,
    "workflow_run": WRITE, "workflow_approve": WRITE, "workflow_switch": WRITE, "workflow_record": WRITE,
    "workflow_save": WRITE, "backup_encrypted": WRITE, "prompt_back": WRITE, "repair_apply": WRITE,
    "device_screen": WRITE, "mnemosyne_tidy": WRITE, "mnemosyne_privacy": WRITE, "mnemosyne_wishes": WRITE,
    "mnemosyne_syllabus": WRITE, "mnemosyne_topic_result": WRITE, "mnemosyne_exam_questions": WRITE, "athena_literature_matrix": WRITE,
    "athena_log_experiment": WRITE, "athena_experiment_result": WRITE, "athena_finding_add": WRITE, "iris_transcribe": WRITE,
    "iris_read_table": WRITE, "hermes_keep_touch": WRITE, "chronos_replan_missed": WRITE, "hephaestus_pareto": WRITE,
    "hephaestus_cfd_case": WRITE, "hephaestus_run_simulation": WRITE, "hephaestus_plot": WRITE, "hephaestus_analyse_data": WRITE,
    "hephaestus_sbom": WRITE, "hephaestus_run_code": WRITE, "pluto_reconcile": WRITE, "apollo_nutrition": WRITE,
    "apollo_movement": WRITE, "apollo_record_add": WRITE, "apollo_lab_add": WRITE, "apollo_medicine_add": WRITE,
    "apollo_medicine_taken": WRITE, "artemis_okr_set": WRITE, "artemis_okr_update": WRITE, "metis_make_spreadsheet": WRITE,
    "metis_make_file": WRITE, "metis_invoice": WRITE, "metis_invoice_details": WRITE, "tethys_organise": WRITE,
    "tethys_organise_undo": WRITE, "tethys_calc_edit": WRITE, "tethys_office_check": READ, "tethys_calc_undo": WRITE, "tethys_copies_aside": WRITE, "tethys_workspace_save": WRITE, "tethys_workspace_open": WRITE,
    "tethys_press": WRITE, "tethys_screen_do": WRITE, "tethys_screen_stop": WRITE, "tethys_screen_mode": WRITE, "tethys_screen_learn": WRITE, "tethys_app_time": WRITE, "tethys_make_folder": WRITE,
    "workflow_delete": DESTRUCTIVE, "apollo_record_delete": DESTRUCTIVE,
    "tool_use": EXTERNAL, "model_ask": EXTERNAL,
    # Soteria: what changes something shows it and waits for a yes (modules/soteria/skills.py)
    "soteria_check": READ, "soteria_changes": READ, "soteria_blocked": READ, "soteria_router": READ,
    "soteria_network": READ, "soteria_malware": READ, "soteria_file": READ, "soteria_status": READ,
    "soteria_secure": WRITE, "soteria_undo": WRITE, "soteria_filter": WRITE, "soteria_site": WRITE,
    "soteria_watch": WRITE, "soteria_name_device": WRITE, "soteria_device_rule": WRITE, "soteria_vpn": WRITE,
    "soteria_vpn_device": WRITE, "soteria_quarantine": WRITE,
    # What the phone measured (modules/hestia/phone_data_skills.py)
    "device_usage": READ, "device_day": READ, "device_dashboard": READ,
    "device_sync": WRITE,
    # What the phone you speak to does itself (core/phone_actions.py)
    "phone_do": WRITE, "phone_number": WRITE,
    # Other devices (modules/hestia/device_skills.py). What leaves this computer goes only to your own devices.
    "device_list": READ, "device_status": READ, "device_where": READ, "device_find_file": READ,
    "device_get_file": WRITE, "device_send": WRITE, "device_show": WRITE, "device_ring": WRITE,
    "device_open": WRITE, "device_control": WRITE, "device_wake": WRITE, "device_clipboard": WRITE,
    "device_add": WRITE,
    "device_remove": DESTRUCTIVE,
    # Deeper abilities (each module's skills.py). Those that only calculate or look are READ.
    "agent_run": READ, "agent_report": READ, "agent_abilities": READ, "mnemosyne_exam_plan": READ,
    "mnemosyne_knowledge_map": READ, "athena_verify_claim": READ, "athena_topic_map": READ, "iris_photo_events": READ,
    "iris_best_shots": READ, "hermes_commitments": READ, "hermes_meeting_brief": READ, "chronos_time_audit": READ,
    "hephaestus_uncertainty": READ, "hephaestus_optimize_design": READ, "hephaestus_fatigue_life": READ, "pluto_split_savings": READ,
    "apollo_training_load": READ, "apollo_readiness": READ, "apollo_training_plan": READ, "artemis_habit_forecast": READ,
    "dionysus_taste_profile": READ, "dionysus_marathon": READ, "ares_decision_value": READ, "ares_pairwise_ranking": READ,
    "ares_update_belief": READ, "ares_game_theory": READ, "metis_deep_review": READ, "metis_compare_drafts": READ,
    "orpheus_scan_meter": READ, "orpheus_find_rhymes": READ, "orpheus_story_arc": READ, "oracle_drivers": READ,
    "oracle_changes": READ, "oracle_experiment_result": READ, "tethys_diagnose": READ, "tethys_disk_forecast": READ,
    "charon_best_dates": READ, "charon_jet_lag": READ, "aeolus_simulate": READ, "aeolus_preheat": READ,
    "aeolus_energy_saver": READ,
    "chronos_plan_week": WRITE, "hephaestus_topology": WRITE, "pluto_cash_flow": READ, "artemis_project_plan": WRITE,
    "oracle_experiment": WRITE,
    # Regular jobs, each in the module whose subject it is; Hestia's own are in modules/hestia/desk_skills.py. Whatever keeps notes of its own is WRITE.
    "day_desk": READ, "work_check": READ, "coach_review": READ, "coach_rules": WRITE,
    "routine_list": READ, "routine_set": WRITE, "athena_contract_review": READ, "pluto_cash_forecast": READ,
    "pluto_receivable": WRITE, "artemis_career_gap": READ, "artemis_resume_set": WRITE, "hermes_meetings_brief": READ,
    "hermes_promise_log": WRITE, "hermes_promise_set": WRITE, "prometheus_find_leads": EXTERNAL, "prometheus_rival_add": WRITE,
    "prometheus_rival_report": EXTERNAL, "prometheus_weigh_evidence": EXTERNAL, "ares_break_plan": READ, "ares_decision_entry": WRITE,
    "ares_look_back": WRITE, "ares_judgement": READ, "ares_deal_set": WRITE, "ares_deal_review": READ,
    "metis_feedback_themes": READ, "metis_process_guide": WRITE, "orpheus_content_week": WRITE, "hephaestus_maker_plan": WRITE,
    "hephaestus_maker_build": WRITE, "hephaestus_maker_use": READ, "hephaestus_what_moved": WRITE, "mnemosyne_course_start": WRITE,
    "mnemosyne_course_today": WRITE, "mnemosyne_course_answer": WRITE, "mnemosyne_course_review": WRITE,
    "cloud_switch": WRITE, "cloud_sent": READ, "hear_teach": WRITE, "hear_taught": READ, "tethys_sound": WRITE, "tethys_playback": WRITE, "tethys_brightness": WRITE, "tethys_window": WRITE,
    "tethys_open_place": WRITE, "tethys_screenshot": WRITE, "tethys_rest": WRITE, "artemis_todo_add": WRITE, "artemis_todo_show": READ, "artemis_todo_done": WRITE,
    "pluto_share_price": READ, "prometheus_headlines": READ, "dionysus_listen": WRITE, "hermes_next_event": READ, "hermes_am_i_free": READ, "hermes_open_mail": READ, "hermes_mail_summary": READ, "hermes_mail_code": READ, "hermes_newsletters": READ, "hermes_find_mail": READ, "hermes_contact": WRITE, "hermes_watch_mail": WRITE, "hermes_attachments": WRITE, "hermes_file_mail": WRITE, "hermes_connection": WRITE, "hermes_mail_to_event": WRITE, "hermes_move_event": WRITE, "hermes_cancel_event": WRITE, "hermes_reply": EXTERNAL, "hermes_forward": EXTERNAL, "hermes_write_mail": EXTERNAL, "hermes_unsubscribe": EXTERNAL, "hermes_mail_dues": READ, "hermes_parcels": READ, "hermes_mail_tickets": READ, "hermes_mail_files": READ, "hermes_conversation": READ, "hermes_mail_brief": READ, "hermes_remind_before": WRITE, "hermes_outbox": WRITE, "hermes_snooze": WRITE, "hermes_mail_rule": WRITE, "hermes_mail_group": WRITE, "hermes_mail_task": WRITE, "hermes_send_later": EXTERNAL, "hermes_send_file": EXTERNAL, "hephaestus_orc": READ, "hephaestus_impeller": WRITE, "hephaestus_sco2": READ, "hephaestus_combined_cycle": READ, "hephaestus_root_locus": READ, "hephaestus_solar_year": READ, "ares_compare_criteria": READ, "pluto_fund_statement": READ,
    "tethys_phone_screen": WRITE, "apollo_import_workout": WRITE, "athena_zotero": READ,
    "mcp_access": WRITE, "mcp_apps": READ, "mcp_waiting": READ, "mcp_decide": WRITE, "mcp_answer": WRITE, "mcp_given": READ, "hephaestus_sum": READ, "tethys_battery": READ, "tethys_new_file": WRITE,
    "take_note": WRITE, "learn_fact": WRITE, "save_name": WRITE,
    "set_reminder": WRITE, "add_habit": WRITE, "add_goal": WRITE,
    "pluto_log_expense": WRITE,
}

#: Pluto's calculators and reports work something out and change nothing.
_RISK_OVERRIDES.update({f"pluto_{name}": READ for name in (
    'convert_currency analyze_asset optimize_portfolio backtest_strategy backtest_sweep forecast_spending safe_to_spend net_worth emergency_fund '
    'real_return emi_calculator insurance_need retirement_plan fire_number bucket_plan cagr doubling_time step_up_sip sip_vs_lumpsum swp_plan loan_balance '
    'loan_prepayment debt_payoff hra_exemption capital_gains_tax tax_saving_headroom ppf_calc nps_calc rent_vs_buy property_cost budget_rule '
    'valuation_ratios xirr esop_tax capital_gains_other balance_sheet fi_progress can_i_afford credit_card_cost fd_calc ctc_to_inhand gratuity epf_calc '
    'advance_tax unusual_spending reinvestment_relief loss_setoff risk_dashboard value_at_risk stress_test target_probability '
    'correlation_check concentration_check risk_contribution performance_attribution liquidity_check risk_limits_check monte_carlo bond_calc tbill_yield '
    'rate_shock bond_ladder credit_loss yield_curve deposit_insurance_check dcf_valuation reverse_dcf comparable_valuation dupont_analysis altman_z '
    'piotroski_f beneish_m roic_wacc fcf_analysis earnings_quality debt_sustainability price_forecast volatility_forecast market_regime cointegration_check '
    'optimize_allocation efficient_frontier tail_risk wealth_simulation safe_withdrawal human_capital job_loss_runway prepay_or_invest opportunity_cost '
    'inflation_drag lifestyle_inflation tax_aware_sell reverse_stress_test recovery_time sensitivity_analysis '
).split()})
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
        str: Risk class for an intent (override table first, then name heuristics).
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
    "iris_forget_faces", "metis_clear_style_profile", "prometheus_stop_watching",
    "dionysus_clear_group_outing",
})
