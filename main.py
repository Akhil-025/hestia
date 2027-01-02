"""
main.py

Hestia: personal AI assistant — entry point and wiring layer.

Responsibilities
----------------
- Load configuration.
- Initialise all subsystems in dependency order.
- Wire the event bus.
- Expose process_text() as the single query entry point.
- Provide voice and CLI run-loops.

Nothing in this file contains business logic; every decision is delegated
to the appropriate module.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import logging
import os
import re
import shutil
import uuid
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Environment – must happen before any ML library import
# ---------------------------------------------------------------------------

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_NOISY_LOGGERS = (
    "huggingface_hub", "transformers", "sentence_transformers",
    "torch", "urllib3", "httpx", "httpcore", "asyncio", "werkzeug",
)

import signal  # noqa: E402

from core.observability import (  # noqa: E402  (must precede _configure_logging)
    Diagnostics,
    RequestIdFilter,
    Timer,
    current_request_id,
    new_request_id,
)


def _configure_logging(verbosity: str = "normal") -> logging.Logger:
    """Configure logging once, at import time, and again if --verbose/--quiet
    is passed.

    `verbosity` is one of:
      "quiet"   WARNING on Hestia's own logger  — daily use; only problems
      "normal"  INFO                            — the previous behaviour
      "verbose" DEBUG everywhere, including the routing/dispatch traces
                Hecate and the orchestrator already emit at debug level

    Every record also carries the in-flight request id via
    RequestIdFilter, so one query's full trace across core/, modules/ and
    api.py can be grepped with a single `grep req=<id>`. The filter is
    attached to the root handler rather than to individual loggers so
    module-level `logging.getLogger(__name__)` calls anywhere in the tree
    pick it up without changes.

    Args:
        verbosity (str): How much is written to the log. Defaults to ``'normal'``.

    Returns:
        logging.Logger: What came out of it.
    """
    warnings.filterwarnings("ignore")
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(
            logging.DEBUG if verbosity == "verbose" else logging.ERROR
        )
    logging.basicConfig(
        level=logging.DEBUG if verbosity == "verbose" else logging.WARNING,
        format="%(asctime)s  %(levelname)-8s  req=%(request_id)s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    request_id_filter = RequestIdFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(request_id_filter)
    # Opt-in JSON format and rotating log file (HESTIA_LOG_FORMAT / HESTIA_LOG_FILE, core/log_setup.py).
    try:
        from core import log_setup
        log_setup.apply(filters=(request_id_filter,))
    except Exception as exc:  # logging must never stop Hestia from starting
        print(f"Hestia: log setup failed ({exc}); using the console only.", file=sys.stderr)

    logger = logging.getLogger("hestia")
    logger.setLevel(
        {"quiet": logging.WARNING, "verbose": logging.DEBUG}.get(
            verbosity, logging.INFO
        )
    )
    return logger

logger = _configure_logging()

# ---------------------------------------------------------------------------
# Third-party + internal imports (after env / logging setup)
# ---------------------------------------------------------------------------

import yaml

from core import gpu
from core.barge_in import BargeInListener
from core.echo_cancel import EchoReference, NLMSEchoCanceller
from core.mic_calibration import (
    current_input_device_name,
    format_report,
    load_calibration,
    run_calibration,
    save_calibration,
)
from core.politeness import bare
from core.voice_commands import (
    DND_OFF,
    DND_ON,
    DND_STATUS,
    REPEAT,
    SET_SENSITIVITY,
    VoiceCommand,
    parse_voice_command,
)
from core.ack import Ack
from core.voice_state import (
    STATE_INACTIVE,
    STATE_LISTENING,
    STATE_SPEAKING,
    STATE_THINKING,
    STATE_TYPED,
    STATE_WAKE,
    VoiceState,
)
from core.config_validation import ConfigError, validate_config, validate_or_raise
from core import crypto_store
from core import speaker_id as speaker_id_mod
from core.module_loader import discover_skills
from core.query_splitter import candidate_segments
from core.intent_chains import apply_chain, detect_chain_reference, detect_summary_reference
from core.hot_reload import FileWatcher
from core.browser_agent import HestiaBrowserAgent
from core.event_bus import bus
from core.heartbeat import HestiaHeartbeat
from core.consensus import ConsensusEngine
from core.conference import Conference, ollama_synthesizer
from core.whatif import WhatIfEngine
from core.db_backup import DBBackup
from core.db_maintenance import DBMaintenance
from core.intent_classifier import ClassifierService
from core.classifier_data import make_examples_fn
from core.shadow import ShadowRecorder, ShadowRules
from core.event_queue import EventBridge, EventQueue
from core.process_split import (
    CoreQueryServer, RoleProfile, SAY_TOPIC, Supervisor, VoiceFrontend,
    profile_for, queue_path,
)
from core.llm import HestiaLLM
from core.todoist_agent import TodoistAgent
from core.known_routes import asks_for_action
from core.request_origin import remember_typed
from core.travel_time import TravelTimeEstimator
from core.nlu import HestiaNLU
from core.ollama_manager import OllamaManager
from core.stt import HestiaSTT
from core.tts import HestiaTTS, NullTTS
from core.wake_word import WakeWordDetector
from modules.apollo import ApolloEngine
from modules.ares import AresEngine
from modules.artemis import ArtemisEngine
from modules.chronos.engine import ChronosEngine
from modules.dionysus import DionysusEngine
from modules.hecate import HecateEngine
from modules.hecate.intent_registry import (
    MODULE_PREFIXES,
    module_for_intent,
    registry_info,
    strip_module_prefix,
)
from modules.hephaestus.engine import HephaestusEngine
from modules.prometheus.engine import PrometheusEngine
from modules.prometheus.monitor import MonitorStore
from modules.prometheus.scrapers import ScraperRegistry
from modules.hermes.engine import HermesEngine
from modules.hestia.core_module import CoreModule
from modules.hestia.orchestrator import HestiaOrchestrator
from modules.mnemosyne.engine import MnemosyneEngine
from modules.orpheus import OrpheusEngine
from modules.metis import MetisEngine
from modules.pluto import PlutoEngine

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG = Path("config/laptop_config.yaml")
_EXIT_WORDS: frozenset[str] = frozenset({"bye", "byee", "goodbye", "quit", "exit", "stop", "shutdown"})
# "you know" is only a filler when it is set off by commas ("I was, you know,
# tired"). Bare "you know" is a real verb phrase: "what do you know about me?"
_FILLER_RE = re.compile(
    r"\b(?:uh|um)\b\s*|,\s*you know\s*(?=[,.?!]|$)|\byou know\s*,\s*",
    re.IGNORECASE)
_OLLAMA_STARTUP_DELAY = 2          # seconds after ensure_running()
_STT_MAX_DURATION = 10             # seconds per utterance
_WAKE_WORD_TIMEOUT = 30            # seconds per listen cycle
_MIN_VOICE_INPUT_LEN = 2           # discard utterances shorter than this
_MAX_VOICE_FAILURES = 3            # consecutive mic/STT errors before falling back to typing
# Conversation mode: after Hestia answers she keeps listening this long for a follow-up, no wake word needed.
_FOLLOW_UP_SECONDS = 6.0
_END_PHRASE = (r"(?:ok(?:ay)?|thanks?(?: you)?(?: so much)?|thank you|that'?s (?:all|it)|nothing(?: else)?|"
               r"no(?:pe)?(?:,? thanks?)?|never ?mind|got it|cool|great|perfect|done|stop|bye|goodbye|see you|"
               r"good ?night|all good|i'?m good)")
_END_CONVERSATION_RE = re.compile(
    rf"^{_END_PHRASE}(?:[\s,.!]+(?:and\s+)?{_END_PHRASE})*[\s.!,]*(?:hestia)?[\s.!]*$", re.I)


def _format_minutes(minutes: float) -> str:
    """Spoken form of a duration: 30 -> "30 minutes", 90 -> "1 hour 30 minutes".

    Args:
        minutes (float): Duration in minutes.

    Returns:
        str: The formatted minutes.
    """
    total = int(round(minutes))
    hours, mins = divmod(total, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours != 1 else ''}")
    if mins or not hours:
        parts.append(f"{mins} minute{'s' if mins != 1 else ''}")
    return " ".join(parts)
_RECENT_CONTEXT_TURNS = 5


# ---------------------------------------------------------------------------
# HestiaBuilder
# ---------------------------------------------------------------------------

def _ip_location_wanted(config: dict) -> bool:
    """Whether to guess the location from the internet address at startup (``mnemosyne.ip_location``).

    Args:
        config (dict): The settings.

    Returns:
        bool: True unless it was switched off.
    """
    return (config.get("mnemosyne") or {}).get("ip_location", True) is not False


def _web_options(config: dict) -> dict:
    """The options of Prometheus. What an older configuration still has under ``hephaestus`` counts too.

    Args:
        config (dict): The whole configuration.

    Returns:
        dict: ``monitors``, ``scrapers``, ``forms``, ``navigator`` and so on.
    """
    old = config.get("hephaestus") or {}
    kept = {k: old[k] for k in ("min_request_interval_seconds", "monitors", "scrapers", "scraper_dir", "forms", "forms_store_path", "navigator") if k in old}
    return {**kept, **(config.get("prometheus") or {})}


def _moved_file(wanted: str, new: str, old: str) -> str:
    """Take a file of the time when Hephaestus did the web along to its new name, once.

    Args:
        wanted (str): The configured path.
        new (str): The path it has now.
        old (str): The path it had.

    Returns:
        str: The path to use.
    """
    if wanted == old:
        wanted = new
    if wanted == new and os.path.exists(old) and not os.path.exists(new):
        try:
            for tail in ("-wal", "-shm", ""):
                if os.path.exists(old + tail):
                    os.replace(old + tail, new + tail)
            logger.info("Moved %s to %s.", old, new)
        except OSError:
            logger.warning("Could not move %s; still using it.", old, exc_info=True)
            return old
    return wanted


class _Skipped(Exception):
    """Internal: a component this process role doesn't build."""


class HestiaBuilder:
    """
    Constructs Hestia's subsystems from configuration.

    Each ``build_*`` method is a factory that takes its dependencies as
    explicit arguments (not a ``Hestia`` instance) and returns a fully
    constructed object. That makes every subsystem independently
    constructible and testable in isolation — e.g.
    ``HestiaBuilder(cfg).build_llm(manager)`` can be unit-tested, or a
    single subsystem swapped for a mock, without booting the rest of the
    app.

    ``Hestia.__init__`` is left owning only *wiring*: deciding the
    dependency order, holding the resulting references, and connecting
    already-built subsystems together (e.g. the event bus). Construction
    (this class) and wiring/startup (``Hestia``) are deliberately kept
    separate.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialise the ``HestiaBuilder``.

        Args:
            config (dict[str, Any]): Configuration mapping.
        """
        self.config = config
        self.unavailable: dict[str, str] = {}                       # modules that didn't start -> why, in a sentence
        # Set up field encryption before any module opens its
        # database. Raises (fail fast) if encrypt_at_rest is on with no usable key.
        if crypto_store.configure_from_config(config):
            logger.info("Encryption at rest is ON for health notes and expense descriptions.")
        self.ollama_cfg: dict[str, Any] = config.get("ollama", {})
        self.google_cfg: dict[str, Any] = config.get("google", {})
        self.sync_cfg: dict[str, Any] = config.get("sync", {})

    # -- Core inference stack -------------------------------------------------

    def build_ollama_manager(self) -> OllamaManager:
        """Prepare the connection to Ollama and start it if needed.

        Returns:
            OllamaManager: The connection to Ollama.
        """
        from core import ollama_client
        keep = self.ollama_cfg.get("keep_alive")
        ollama_client.KEEP_ALIVE = str(keep) if keep not in (None, "") else None
        manager = OllamaManager(
            host=self.ollama_cfg.get("host", "localhost"),
            port=self.ollama_cfg.get("port", 11434),
        )
        manager.ensure_running()
        time.sleep(_OLLAMA_STARTUP_DELAY)
        logger.info("Ollama running at %s:%s.", manager.host, manager.port)
        return manager

    def build_llm(self, ollama_manager: OllamaManager) -> HestiaLLM:
        """Prepare the language model.

        Args:
            ollama_manager (OllamaManager): Starts Ollama when it isn't running.

        Returns:
            HestiaLLM: The language model.
        """
        return HestiaLLM(
            ollama_manager.host,
            ollama_manager.port,
            self.ollama_cfg.get("model", "mistral"),
        )

    @staticmethod
    def _classifier_kwargs(cfg: dict, mode: str) -> dict:
        """``ClassifierService`` keyword arguments from the ``classifier:`` config
        block. Thresholds left out of the config stay ``None`` so the
        loaded model's own (calibrated) ones apply. An unknown backend falls back
        to tfidf; the transformer backend reads a model DIRECTORY, so a leftover
        ``.npz`` path from the tfidf setup is replaced by the default one.

        Args:
            cfg (dict): Configuration mapping.
            mode (str): Mode to run in.

        Returns:
            dict: A dictionary with ``model_path``, ``mode``, ``backend``, ``min_prob``,
                ``min_margin``, ``examples_fn``, ``embedding_model`` and ``device``.
        """
        backend = str(cfg.get("backend") or "tfidf").lower()
        if backend not in ("tfidf", "embedding", "ensemble", "transformer"):
            logger.warning("classifier.backend %r is not tfidf/embedding/ensemble/transformer; using tfidf.",
                           cfg.get("backend"))
            backend = "tfidf"
        model_path = cfg.get("model_path", "data/intent_classifier.npz")
        if backend == "transformer" and str(model_path).endswith(".npz"):
            model_path = "data/intent_distilbert"
        mp, mm = cfg.get("min_probability"), cfg.get("min_margin")
        return dict(
            model_path=model_path, mode=mode, backend=backend,
            min_prob=None if mp is None else float(mp),
            min_margin=None if mm is None else float(mm),
            examples_fn=make_examples_fn(augment=bool(cfg.get("augment", False)),
                                         augment_target=int(cfg.get("augment_target", 6))),
            embedding_model=cfg.get("embedding_model"),
            device=str(cfg.get("device", "cpu")),
        )

    def build_classifier(self) -> Optional[ClassifierService]:
        """The trained intent classifier, or None when off.

        ``assist`` by default: it is consulted only where Hestia would otherwise give up (Ollama unreachable or
        failing, or no routing tier matched), and never for an intent that deletes data or acts outside Hestia
        (see core/intent_classifier.RISKY_FOR_GUESSING). Measured with Ollama unreachable: typo and paraphrase
        requests routed correctly went from 21% to 77%, with 1.3% routed wrongly. Set ``classifier.mode: off`` to
        turn it off, ``primary`` to consult it earlier. Training runs on a background thread the first time, so
        startup is never delayed.

        Returns:
            Optional[ClassifierService]: The trained intent classifier, or None when off.
        """
        cfg = self.config.get("classifier") or {}
        raw_mode = cfg.get("mode", "assist")
        # YAML 1.1 reads a bare `off` as boolean False; treat that as "off".
        mode = "off" if raw_mode in (False, None) else str(raw_mode).lower()
        if mode not in ("assist", "primary"):
            if mode != "off":
                logger.warning("classifier.mode %r is not off/assist/primary; classifier left off.", raw_mode)
            return None
        from modules.hecate.intent_registry import ALL_INTENTS
        svc = ClassifierService(valid_intents=ALL_INTENTS, **self._classifier_kwargs(cfg, mode))
        svc.ensure_ready(background=True)
        return svc

    def build_shadow(self) -> Optional[ShadowRecorder]:
        """Shadow-mode recorder, or None when no rules are enabled.

        Returns:
            Optional[ShadowRecorder]: The ``ShadowRecorder``.
        """
        rules = ShadowRules.from_config(self.config.get("shadow"))
        for bad in rules.rejected:
            logger.warning("Shadow rule rejected: %s", bad)
        if not rules.enabled or not rules.rules:
            return None
        return ShadowRecorder(rules)

    def build_nlu(self) -> HestiaNLU:
        """NLU classification and general reasoning are different workloads sharing one model/one Ollama
        instance today: classification is a small schema-constrained JSON call that runs on EVERY query
        (see core/nlu.py), often with up to 3 retries, while reasoning (chat, RAG synthesis, Pluto's
        multi-step ReAct loop) is much heavier generation — see core/ollama_client.py's new latency
        logging for how to tell which one is actually the bottleneck before deciding this is worth
        acting on. HestiaNLU already accepts an independent model/host/port (see its `providers`
        handling); this was never wired up to config, so NLU was silently forced onto whatever
        `ollama.model` was. `nlu.model` (and optionally `nlu.host`/`nlu.port`, for pointing NLU at an
        entirely separate Ollama instance) let classification run on a smaller/faster model
        independently of reasoning. All three are optional and fall back to the `ollama:` block, so
        existing configs behave exactly as before until set.

        Returns:
            HestiaNLU: The ``HestiaNLU``.
        """
        nlu_cfg = self.config.get("nlu", {})
        return HestiaNLU(
            model=nlu_cfg.get("model") or self.ollama_cfg.get("model", "mistral"),
            host=nlu_cfg.get("host") or self.ollama_cfg.get("host", "127.0.0.1"),
            port=nlu_cfg.get("port") or self.ollama_cfg.get("port", 11434),
            prompt_path=nlu_cfg.get("prompt_path"),
            prompt_mode=nlu_cfg.get("prompt_mode", "retrieval"),       # "legacy" sends the whole prompt file, more than a small model can hold
            examples_path=nlu_cfg.get("examples_path", "config/nlu_examples.yaml"),
            top_k_examples=nlu_cfg.get("top_k_examples", 8),
            candidate_k=nlu_cfg.get("candidate_k", 30),
            include_response=nlu_cfg.get("include_response", True),
            max_attempts=nlu_cfg.get("max_attempts", 3),
            time_budget_s=nlu_cfg.get("time_budget_s"),
            include_facts=nlu_cfg.get("include_facts", True),
            classifier_first_threshold=nlu_cfg.get("classifier_first_threshold", 0.5),
            use_known=bool(nlu_cfg.get("use_known", True)),
            # How long Ollama keeps the NLU model in RAM after a query.
            keep_alive=str(nlu_cfg.get("keep_alive", "5m")),
        )

    def build_mnemosyne(self, llm: HestiaLLM) -> MnemosyneEngine:
        """Mnemosyne is the single mandatory memory store.

        Every other module that needs memory receives a reference to this
        instance; no other memory object is created.

        Args:
            llm (HestiaLLM): Language-model client.

        Returns:
            MnemosyneEngine: Mnemosyne is the single mandatory memory store.
        """
        mnemosyne = MnemosyneEngine(llm)
        # Optional features (Obsidian sync, arXiv monitoring, episode
        # embeddings) live under `mnemosyne:` in laptop_config.yaml and are
        # all off by default — see MnemosyneEngine.configure_extensions.
        configure = getattr(mnemosyne, "configure_extensions", None)
        if callable(configure):
            try:
                configure(self.config.get("mnemosyne") or {})
            except Exception:
                logger.exception("Mnemosyne extension config failed; using defaults.")
        logger.info("Mnemosyne engine initialised.")
        return mnemosyne

    # -- Optional, feature-flagged modules ------------------------------------

    def build_optional_modules(self, llm: HestiaLLM) -> dict[str, Any]:
        """Build feature-flagged modules (Athena, Iris, Google, browser).

        Each is ``None`` in the returned dict when disabled or when its own
        initialisation fails, so callers can guard with ``if modules["x"]``.

        Args:
            llm (HestiaLLM): Language-model client.

        Returns:
            dict[str, Any]: A dictionary with ``athena``, ``iris``, ``google_agent``,
                ``browser_agent``, ``monitor_browser`` and ``llm``.
        """
        modules: dict[str, Any] = {
            "athena": None,
            "iris": None,
            "google_agent": None,
            "browser_agent": None,
            # Separate headless agent for scheduled page monitors; see
            # PrometheusEngine's docstring for why it isn't shared.
            "monitor_browser": None,
            # Handed through so HermesEngine can word email drafts.
            "llm": llm,
        }

        for name, who in (("athena", "Athena, who looks after your documents and papers,"), ("iris", "Iris, who looks after your photos,")):
            if not (self.config.get(name) or {}).get("enabled", False):
                self.unavailable[name] = f"{who} is switched off. Set {name}.enabled to true in config/laptop_config.yaml and restart me."
        if self.config.get("athena", {}).get("enabled", False):
            try:
                from modules.athena.engine import AthenaEngine
                modules["athena"] = AthenaEngine(llm)
                logger.info("Athena enabled.")
                # Paper discovery is Athena's. Older setups configured it under mnemosyne.papers and kept its
                # tables in Mnemosyne's database; both are still honoured (the tables are copied over once).
                papers_cfg = (self.config.get("athena") or {}).get("papers") \
                    or (self.config.get("mnemosyne") or {}).get("papers") or {}
                if papers_cfg.get("enabled"):
                    from modules.athena.papers import migrate_from
                    papers_db = papers_cfg.get("db_path", "data/athena/papers.db")
                    mn_db = (self.config.get("mnemosyne") or {}).get("db_path")
                    if not mn_db:
                        from modules.mnemosyne.config import MnemosyneConfig
                        mn_db = MnemosyneConfig().db_path
                    try:
                        migrate_from(mn_db, papers_db)
                    except Exception:
                        logger.warning("Could not copy old paper-discovery data.", exc_info=True)
                    modules["athena"].configure_papers(papers_cfg, papers_db, llm=llm)
            except Exception as exc:
                logger.exception("Athena failed to initialise; disabling.")
                self.unavailable["athena"] = _not_started("Athena, who looks after your documents and papers", exc)

        if self.config.get("iris", {}).get("enabled", False):
            try:
                from modules.iris import IrisEngine
                modules["iris"] = IrisEngine(llm)
                logger.info("Iris enabled.")
            except Exception as exc:
                logger.exception("Iris failed to initialise; disabling.")
                self.unavailable["iris"] = _not_started("Iris, who looks after your photos", exc)

        if self.google_cfg.get("enabled", False):
            try:
                from core.google_agent import HestiaGoogleAgent
                agent = HestiaGoogleAgent(
                    credentials_path=self.google_cfg.get("credentials_path"),
                    token_path=self.google_cfg.get("token_path"),
                    # Previously omitted, so HestiaGoogleAgent silently
                    # defaulted to "UTC" regardless of the chronos.timezone
                    # config value — see HermesEngine registration below.
                    timezone=self.google_cfg.get(
                        "timezone",
                        self.config.get("chronos", {}).get("timezone", "Asia/Kolkata"),
                    ),
                    # Opt-in: also requests the Gmail modify scope so
                    # inbox-zero can archive mail after a "yes". Off by default;
                    # turning it on needs one re-authorisation.
                    allow_mailbox_changes=bool(
                        (self.config.get("hermes", {}) or {}).get("allow_mailbox_changes", False)
                    ),
                )
                modules["google_agent"] = agent                  # also when signed out: Hermes says so and can sign in again
                agent.authenticate(interactive=False)            # waiting for a browser here would hold up everything else
                logger.info("Google agent authenticated.")
            except Exception as exc:
                logger.warning("Google isn't signed in: %s", exc)

        # `browser:` options. `enabled` and `headless` were documented in the
        # example config but never read; they are now. `--headed`
        # overrides headless from the command line.
        browser_cfg = self.config.get("browser", {}) or {}
        if browser_cfg.get("enabled", True):
            idle = browser_cfg.get("idle_timeout_seconds", 300)                      # an open Chromium holds some hundred megabytes
            try:
                from core.light_browser import LightBrowser
                modules["browser_agent"] = HestiaBrowserAgent(
                    headless=bool(browser_cfg.get("headless", True)),
                    screenshot_dir=browser_cfg.get("screenshot_dir") or None,
                    slow_mo_ms=browser_cfg.get("slow_mo_ms", 0),
                    idle_timeout_seconds=idle,
                    light=LightBrowser() if browser_cfg.get("light", True) else None,
                    pool_size=browser_cfg.get("pool_size", 1),
                )
                if (_web_options(self.config).get("monitors") or {}).get("enabled", True):
                    modules["monitor_browser"] = HestiaBrowserAgent(
                        headless=True,
                        idle_timeout_seconds=idle,                                  # no light browser here: two browsers read a page a little differently, and that would look like a change
                        screenshot_dir=browser_cfg.get("screenshot_dir") or None,
                    )
            except Exception:
                logger.exception("Browser agent failed to initialise; disabling.")

        return modules

    # -- Orchestrator + module registration -----------------------------------

    def _configure_error_alerts(self) -> None:
        """Speak (and, with Telegram on, send) one alert when a module keeps failing, instead of only
        logging it. Config ``metrics.alerts``: enabled (default true), threshold (3 failures), window_minutes (10),
        cooldown_minutes (60).
        """
        cfg = (self.config.get("metrics") or {}).get("alerts") or {}
        try:
            from core.metrics import METRICS
            if not cfg.get("enabled", True):
                METRICS.configure_alerts(None)
                return
            METRICS.configure_alerts(
                lambda text: bus.emit("speak", {"text": text}),
                threshold=int(cfg.get("threshold", 3)),
                window_seconds=float(cfg.get("window_minutes", 10)) * 60,
                cooldown_seconds=float(cfg.get("cooldown_minutes", 60)) * 60,
            )
        except Exception:
            logger.debug("could not configure module error alerts", exc_info=True)

    def _configure_undo(self) -> None:
        """The undo window for destructive actions (config ``undo``: enabled, window_minutes 30,
        max_entries 20).
        """
        cfg = self.config.get("undo") or {}
        try:
            from core.undo import UNDO
            UNDO.configure(window_minutes=float(cfg.get("window_minutes", 30)),
                           max_entries=int(cfg.get("max_entries", 20)), enabled=bool(cfg.get("enabled", True)))
        except Exception:
            logger.debug("could not configure the undo journal", exc_info=True)

    def build_orchestrator(
        self,
        mnemosyne: MnemosyneEngine,
        optional_modules: dict[str, Any],
        diagnostics: Any = None,
    ) -> tuple[HestiaOrchestrator, ApolloEngine]:
        """Build the orchestrator and register every module in priority order.

        Mandatory modules are registered unconditionally; optional ones are
        skipped when their subsystem is ``None``. Returns the orchestrator
        together with the ``ApolloEngine`` instance, since ``Hestia`` keeps
        a direct reference to Apollo for the web UI's mood endpoint.

        Args:
            mnemosyne (MnemosyneEngine): The Mnemosyne memory engine.
            optional_modules (dict[str, Any]): The modules that aren't needed for the start.
            diagnostics (Any): Keeps the figures for the status page. Optional.

        Returns:
            tuple[HestiaOrchestrator, ApolloEngine]: In this order: ``orchestrator``, ``apollo``,
                ``pluto``, ``artemis`` and ``chronos``.
        """
        athena       = optional_modules.get("athena")
        iris         = optional_modules.get("iris")
        google_agent = optional_modules.get("google_agent")
        browser_agent = optional_modules.get("browser_agent")

        orchestrator = HestiaOrchestrator(
            ollama_cfg=self.ollama_cfg,
            # Configurable via `hecate.session_ttl_seconds`
            # in laptop_config.yaml; defaults to 30 minutes if unset.
            session_ttl_seconds=float(
                self.config.get("hecate", {}).get("session_ttl_seconds", 1800)
            ),
        )
        orchestrator.register_hecate(HecateEngine())
        orchestrator.unavailable = self.unavailable
        from core.ollama_client import silent
        orchestrator.model_down = lambda: silent(self.ollama_cfg.get("host", "127.0.0.1"), self.ollama_cfg.get("port", 11434))
        self._configure_error_alerts()
        self._configure_undo()

        # Core – always first so chat fallback is always available.
        # Same config key ChronosEngine/HermesEngine use below — without
        # this, CoreModule's get_user_info()/get_system_info() fall back to
        # server-local time instead of the user's configured timezone,
        # disagreeing with Chronos for the exact date/time questions the
        # NLU sometimes misroutes to Core (see core_module.py).
        core_module = CoreModule(
            memory=mnemosyne,
            ollama_cfg=self.ollama_cfg,
            timezone_name=self.config.get("chronos", {}).get("timezone", "Asia/Kolkata"),
            # Backs the modules_status / explain_routing /
            # report_mistake intents.
            diagnostics=diagnostics,
        )
        orchestrator.register(core_module)
        # One inbox across modules. The orchestrator is the only holder of every module, so it hands
        # CoreModule a function that lists each module's inbox_items(), never the modules themselves.
        try:
            from core.inbox import get_store
            inbox_cfg = self.config.get("inbox") or {}
            core_module.attach_inbox(get_store(inbox_cfg.get("db_path", "data/inbox.db")),
                                     orchestrator.inbox_providers)
            core_module.attach_daily_score(orchestrator.daily_score_providers)
        except Exception:
            logger.warning("Inbox unavailable; the inbox intent will say so.", exc_info=True)

        # Memory
        orchestrator.register(mnemosyne)

        # Optional knowledge modules
        for mod in (athena, iris):
            if mod is not None:
                orchestrator.register(mod)

        # Time / calendar / communication
        # Chronos options. Every key is optional; the
        # defaults reproduce the earlier behaviour plus the always-safe
        # extras (recurring / snooze / ICS), so an old config keeps working.
        chronos_cfg = self.config.get("chronos", {}) or {}
        # Chronos keeps reminders, holidays and places in its own database; rows from the older shared
        # database are copied across once.
        from modules.chronos.store import ChronosStore, migrate_from as chronos_migrate
        chronos_store = ChronosStore(chronos_cfg.get("db_path", "data/chronos/chronos.db"))
        try:
            chronos_migrate(getattr(getattr(mnemosyne, "config", None), "db_path", ""), chronos_store)
        except Exception:
            logger.warning("Could not copy old reminders into Chronos's database.", exc_info=True)
        chronos = ChronosEngine(
            store=chronos_store,
            local_tz=chronos_cfg.get("timezone", "Asia/Kolkata"),
            skip_public_holidays=bool(chronos_cfg.get("skip_public_holidays", False)),
            holiday_country=chronos_cfg.get("holiday_country"),
            exports_dir=chronos_cfg.get("exports_dir"),
            default_snooze_minutes=chronos_cfg.get("default_snooze_minutes", 10),
            proactive_weather=bool(chronos_cfg.get("proactive_weather", False)),
            data_dir=chronos_cfg.get("data_dir"),
            work_hours=tuple(chronos_cfg.get("work_hours") or (9, 18)),
        )
        orchestrator.register(chronos)
        artemis_cfg = self.config.get("artemis") or {}
        artemis = ArtemisEngine(ollama_cfg=self.ollama_cfg,
                                habit_grace_days=int(artemis_cfg.get("habit_grace_days", 0) or 0),
                                timezone_name=artemis_cfg.get("timezone")
                                or chronos_cfg.get("timezone", "Asia/Kolkata"),
                                nudges=artemis_cfg.get("nudges") or {},
                                # {habit: [event topics]}, or false to turn habit linking off.
                                habit_links=artemis_cfg.get("habit_links"))
        orchestrator.register(artemis)
        # Artemis owns goals; active goals from the older shared database are copied across once.
        try:
            from modules.artemis.migrate import migrate_goals_from
            migrate_goals_from(getattr(getattr(mnemosyne, "config", None), "db_path", ""), artemis.tracker)
        except Exception:
            logger.warning("Could not copy old goals into Artemis.", exc_info=True)

        hermes = None
        # Todoist is independent of Google: a token alone is enough to
        # get Hermes' task intents.
        todoist_cfg = self.config.get("todoist", {}) or {}
        todoist_agent = None
        if todoist_cfg.get("enabled", False):
            todoist_agent = TodoistAgent(
                token=todoist_cfg.get("api_token"),
                timeout=float(todoist_cfg.get("timeout_seconds", 10)),
            )
            if not todoist_agent.is_ready():
                logger.warning(
                    "todoist.enabled is true but no token is set (todoist.api_token "
                    "or TODOIST_API_TOKEN); Todoist intents will say it isn't connected."
                )
        hermes_on = (self.config.get("hermes", {}) or {}).get("enabled", True)
        if hermes_on:
            # Same config key ChronosEngine uses above — without this,
            # HermesEngine defaults to UTC and every created event lands
            # offset by the difference between UTC and the user's real
            # timezone (e.g. "3pm" becomes "8:30pm" for Asia/Kolkata).
            hermes_tz = chronos_cfg.get("timezone", "Asia/Kolkata")
            # Hermes options. Every key is optional; see
            # config/laptop_config.example.yaml.
            hermes_cfg = self.config.get("hermes", {}) or {}
            work_hours = hermes_cfg.get("work_hours")
            # Driving-time lookups for "back-to-back" checks. The default
            # provider "flat" never calls out; osrm/google send event
            # locations to that service.
            travel_cfg = hermes_cfg.get("travel") or {}
            travel = TravelTimeEstimator(
                provider=str(travel_cfg.get("provider", "flat")),
                google_api_key=str(travel_cfg.get("google_api_key") or ""),
            )
            from modules.hermes.connect import hub_from
            owner = lambda: str(mnemosyne.db.get_fact("user_name") or "") if mnemosyne is not None else ""                 # noqa: E731
            hub = hub_from(hermes_cfg, google_agent, hermes_tz, owner)
            hermes = HermesEngine(
                hub,
                timezone_name=hermes_tz,
                llm=optional_modules.get("llm"),
                contacts=hermes_cfg.get("contacts") or {},
                vip_senders=hermes_cfg.get("vip_senders") or [],
                work_hours=tuple(work_hours) if work_hours else None,
                buffer_minutes=hermes_cfg.get("buffer_minutes", 10),
                travel_minutes=hermes_cfg.get("travel_minutes", 30),
                travel=travel,
                todoist=todoist_agent,
                allow_mailbox_changes=bool(hermes_cfg.get("allow_mailbox_changes", False)),
                digest_time=hermes_cfg.get("digest_time"),
                state_path=hermes_cfg.get("state_path", "data/hermes_state.json"),
                store_path=hermes_cfg.get("store_path", "data/hermes/hermes.db"),
            )
            hermes.owner = owner
            orchestrator.register(hermes)
            from modules.hermes.mail_skills import start_watch
            look_out = threading.Timer(90, start_watch, (hermes,))           # once everything runs, go on looking for mail you wanted to hear about
            look_out.daemon = True
            look_out.start()
        else:
            self.unavailable.setdefault("hermes", "Mail and calendar are switched off in the config (hermes.enabled).")

        # Prometheus (the web) and Hephaestus (engineering). Every key is optional; see config/laptop_config.example.yaml.
        web_cfg = _web_options(self.config)
        mon_cfg = web_cfg.get("monitors", {}) or {}
        monitor_store = None
        db_path = _moved_file(str(mon_cfg.get("db_path") or "data/prometheus.db"), "data/prometheus.db", "data/hephaestus.db")
        forms_path = _moved_file(str(web_cfg.get("forms_store_path") or "data/prometheus_forms.json"), "data/prometheus_forms.json", "data/hephaestus_forms.json")
        if browser_agent is not None and mon_cfg.get("enabled", True):
            try:
                if db_path != ":memory:":
                    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
                monitor_store = MonitorStore(
                    db_path, max_monitors=int(mon_cfg.get("max_monitors", 20)),
                )
            except Exception:
                logger.exception("Prometheus's watch store failed to open; page watching disabled.")
        scrapers = ScraperRegistry()
        scrapers.load_config(web_cfg.get("scrapers"))
        scrapers.load_plugins(web_cfg.get("scraper_dir"))
        prometheus = PrometheusEngine(
            browser_agent,
            monitor_store=monitor_store,
            monitor_browser=optional_modules.get("monitor_browser"),
            scrapers=scrapers,
            forms=web_cfg.get("forms") or {},
            forms_store_path=forms_path,
            llm=optional_modules.get("llm"),
            navigator=web_cfg.get("navigator") or {},
            min_host_interval=web_cfg.get("min_request_interval_seconds", 1.0),
            quiet_hours=mon_cfg.get("quiet_hours", (22, 7)),
        )
        orchestrator.register(prometheus)
        heph_cfg = self.config.get("hephaestus", {}) or {}
        orchestrator.register(
            HephaestusEngine(
                heph_cfg.get("app_map"),
                llm=optional_modules.get("llm"),
                repo_review=heph_cfg.get("repo_review") or {},
                repo_roots=heph_cfg.get("repo_roots") or [],
                engineering=heph_cfg.get("engineering") or {},
                open_site=lambda url: prometheus.handle("browser_action", {"url": url}, {}),
            )
        )

        # Specialist modules
        # Apollo's `apollo:` block (units, hydration, weekly summary, step
        # import folder, ...). Its timezone defaults to Chronos's so "today"
        # means the same day everywhere.
        apollo_cfg = dict(self.config.get("apollo") or {})
        apollo_cfg.setdefault(
            "timezone",
            (self.config.get("chronos") or {}).get("timezone", "Asia/Kolkata"),
        )
        apollo = ApolloEngine(ollama_cfg=self.ollama_cfg, config=apollo_cfg)
        orchestrator.register(apollo)
        # Ares keeps tracked decisions, outcomes and playbooks
        # in its own SQLite file; `ares:` in laptop_config.yaml is optional.
        ares_cfg = self.config.get("ares") or {}
        ares_db_path = ares_cfg.get("db_path") or str(
            Path(__file__).resolve().parent / "data" / "ares" / "ares.db"
        )
        os.makedirs(os.path.dirname(os.path.abspath(ares_db_path)), exist_ok=True)
        ares = AresEngine(
            memory=mnemosyne,
            ollama_cfg=self.ollama_cfg,
            db_path=ares_db_path,
            auto_review_days=ares_cfg.get("auto_review_days"),
        )
        orchestrator.register(ares)
        # Writing pair. A writing session in Metis asks Orpheus to draft, and Orpheus asks
        # Metis for its optional polish pass, each as a plan step through the orchestrator
        # (neither holds the other). Options live under `writing:` in laptop_config.yaml.
        writing_cfg = self.config.get("writing", {}) or {}
        orpheus = OrpheusEngine(
            ollama_cfg=self.ollama_cfg, memory=mnemosyne,
            export_dir=writing_cfg.get("export_dir"),
            polish_default=bool(writing_cfg.get("polish_pass", False)),
        )
        metis = MetisEngine(
            ollama_cfg=self.ollama_cfg, memory=mnemosyne,
            export_dir=writing_cfg.get("export_dir"),
        )
        orpheus.attach_metis(metis)
        metis.attach_orpheus(orpheus)
        # Plagiarism spot-check needs a live search. Read-only, no
        # confirmation needed; without a browser Metis falls back to
        # handing you the passages to search yourself.
        if (
            browser_agent is not None
            and bool(writing_cfg.get("plagiarism_web_check", True))
            and hasattr(browser_agent, "search_web_results")
        ):
            metis.attach_web_search(
                browser_agent.search_web_results,
                getattr(browser_agent, "get_page_text", None),
            )
        orchestrator.register(orpheus)
        orchestrator.register(metis)
        # mood-aware picks, only when the user gave no mood.
        dionysus_mood_aware = bool(
            (self.config.get("dionysus") or {}).get("mood_aware", True)
        )
        # Dismissals stop counting after this many days
        # (0 = never expire).
        dionysus_expire_days = (self.config.get("dionysus") or {}).get(
            "dismiss_expire_days", 180
        )
        dionysus = DionysusEngine(
            ollama_cfg=self.ollama_cfg,
            browser_agent=browser_agent,
            memory=mnemosyne,
            mood_aware=dionysus_mood_aware,
            dismiss_expire_days=dionysus_expire_days,
        )
        _attach_apollo = getattr(dionysus, "attach_apollo", None)
        if dionysus_mood_aware and callable(_attach_apollo):
            _attach_apollo(apollo)
        orchestrator.register(dionysus)
        # Chronos is registered before these exist, so hand them over now:
        # the "what's on my plate" timeline reads Hermes + Artemis, and
        # weather-triggered suggestions can offer Dionysus's indoor plans.
        chronos.attach_sources(hermes=hermes, artemis=artemis, dionysus=dionysus)
        # Recharge routines are repeating Chronos reminders.
        _attach_chronos = getattr(dionysus, "attach_chronos", None)
        if callable(_attach_chronos):
            _attach_chronos(chronos)
        pluto = PlutoEngine(ollama_cfg=self.ollama_cfg)
        orchestrator.register(pluto)
        # Ares owns decisions: Pluto's older decision journal is copied into Ares's once.
        try:
            from modules.ares.journal import migrate_decisions_from
            migrate_decisions_from(getattr(getattr(pluto, "db", None), "_db_path", ""), ares._db)
        except Exception:
            logger.warning("Could not copy Pluto's decision journal into Ares.", exc_info=True)
        # The Oracle combines several modules' data (read-only, through the Query Port).
        oracle_cfg = self.config.get("oracle") or {}
        if oracle_cfg.get("enabled", True):
            from modules.oracle import OracleEngine
            from modules.oracle.store import OracleStore
            oracle_cfg = {"timezone": (self.config.get("chronos") or {}).get("timezone", "Asia/Kolkata"), **oracle_cfg}
            try:
                orchestrator.register(OracleEngine(
                    store=OracleStore(oracle_cfg.get("db_path", "data/oracle/oracle.db")), config=oracle_cfg))
            except Exception:
                logger.exception("Oracle failed to initialise; disabling.")
        # Tethys changes this laptop, always after asking.
        tethys_cfg = self.config.get("tethys") or {}
        if tethys_cfg.get("enabled", True):
            from modules.tethys import TethysEngine
            from modules.tethys.store import TethysStore
            try:
                orchestrator.register(TethysEngine(
                    store=TethysStore(str(Path(tethys_cfg.get("data_dir", "data/tethys")) / "tethys.db")), config=tethys_cfg,
                    llm=optional_modules.get("llm")))
                from modules.tethys import app_time, hands_skills
                app_time.resume()
                if (tethys_cfg.get("hands") or {}).get("enabled", True):
                    hands_skills.learn_programs()
            except Exception:
                logger.exception("Tethys failed to initialise; disabling.")
        # Charon keeps trips. It never books or pays.
        charon_cfg = self.config.get("charon") or {}
        if charon_cfg.get("enabled", True):
            from modules.charon import CharonEngine
            from modules.charon.store import TripStore
            try:
                travel_cfg = (self.config.get("hermes") or {}).get("travel") or {}
                orchestrator.register(CharonEngine(
                    store=TripStore(str(Path(charon_cfg.get("data_dir", "data/charon")) / "charon.db")), config=charon_cfg,
                    drive=TravelTimeEstimator(provider=str(travel_cfg.get("provider", "flat")), google_api_key=str(travel_cfg.get("google_api_key") or ""))))
            except Exception:
                logger.exception("Charon failed to initialise; disabling.")
        # Aeolus runs the house through Home Assistant.
        aeolus_cfg = self.config.get("aeolus") or {}
        if aeolus_cfg.get("enabled", True):
            from modules.aeolus import AeolusEngine
            from modules.aeolus.store import HomeStore
            try:
                orchestrator.register(AeolusEngine(
                    store=HomeStore(str(Path(aeolus_cfg.get("data_dir", "data/aeolus")) / "aeolus.db")), config=aeolus_cfg))
            except Exception:
                logger.exception("Aeolus failed to initialise; disabling.")
        # Soteria keeps the devices, the home network and your privacy safe.
        soteria_cfg = self.config.get("soteria") or {}
        if soteria_cfg.get("enabled", True):
            from modules.soteria import SoteriaEngine
            try:
                orchestrator.register(SoteriaEngine({"web_port": (self.config.get("webui") or {}).get("port") or 5000, **soteria_cfg}))
            except Exception:
                logger.exception("Soteria failed to initialise; disabling.")
        # Demeter runs the kitchen; she asks Apollo about your health before she suggests a dish.
        demeter_cfg = self.config.get("demeter") or {}
        if demeter_cfg.get("enabled", True):
            from modules.demeter import DemeterEngine
            try:
                orchestrator.register(DemeterEngine(demeter_cfg, llm=optional_modules.get("llm")))
            except Exception:
                logger.exception("Demeter failed to initialise; disabling.")
        # Cross-module reads for Apollo (habit/mood, burnout
        # signals). Read-only: Apollo never writes to Artemis or Pluto.
        for _hook, _target in (("attach_artemis", artemis), ("attach_pluto", pluto)):
            _fn = getattr(apollo, _hook, None)
            if callable(_fn):
                _fn(_target)
        # Surface disagreements between Apollo ("rest") and
        # Artemis ("push"). Append-only; `consensus.enabled: false` kills it.
        consensus_cfg = self.config.get("consensus") or {}
        consensus_engine = None
        if consensus_cfg.get("enabled", True) and hasattr(orchestrator, "attach_consensus"):
            consensus_engine = ConsensusEngine(
                apollo=apollo,
                artemis=artemis,
                intents=consensus_cfg.get("intents") or None,
            )
            orchestrator.attach_consensus(consensus_engine)
        # cross-module reasoning, convened here because
        # this is where every module is in hand. Both are read-only, and both
        # have a kill switch. Hecate decides who sits at a conference; this
        # only supplies the means to ask them.
        conference_cfg = self.config.get("conference") or {}
        if conference_cfg.get("enabled", True) and hasattr(orchestrator, "attach_conference"):
            orchestrator.attach_conference(
                Conference(
                    orchestrator.call_module,
                    synthesize=(
                        ollama_synthesizer(self.ollama_cfg)
                        if conference_cfg.get("llm_summary", True) else None
                    ),
                    consensus=consensus_engine,
                )
            )
        whatif_cfg = self.config.get("whatif") or {}
        if whatif_cfg.get("enabled", True) and hasattr(orchestrator, "attach_whatif"):
            orchestrator.attach_whatif(
                WhatIfEngine(pluto=pluto, artemis=artemis, apollo=apollo)
            )

        # Drop-in skills: single-file BaseModule subclasses
        # under `skills.path`, auto-discovered and registered here rather
        # than requiring an edit to this method for every new one. See
        # core/module_loader.py for the file convention. Every built-in
        # module above is already registered by this point, so a skill
        # cannot accidentally shadow one — discover_skills() checks
        # registered_modules and skips any name collision.
        skills_cfg = self.config.get("skills", {})
        if skills_cfg.get("enabled", True):
            for skill in discover_skills(
                skills_cfg.get("path", "skills"),
                ollama_cfg=self.ollama_cfg,
                memory=mnemosyne,
                skip_names=orchestrator.registered_modules,
            ):
                orchestrator.register(skill)

        logger.info(
            "Orchestrator ready (%d module(s) registered).",
            len(orchestrator.registered_modules),
        )
        return orchestrator, apollo, pluto, artemis, chronos

    # -- I/O --------------------------------------------------------------

    def build_io(
        self,
        only: Optional[frozenset] = None,
    ) -> tuple[
        Optional[HestiaSTT],
        "HestiaTTS | NullTTS",
        Optional[WakeWordDetector],
        Optional[BargeInListener],
    ]:
        """Build the voice I/O components, degrading instead of crashing.

        Each component is constructed independently: a missing
        Vosk model, a Whisper load failure or an absent audio stack costs you
        *that* feature, not the whole assistant. A component that fails comes
        back as ``None`` (``NullTTS`` for speech) and the reason is recorded in
        ``self.io_errors`` so the voice loop can fall back to typed input and
        say why. Hestia itself still starts, text/web/Telegram keep working.

        Args:
            only (Optional[frozenset]): The parts to start; all when left out.

        Returns:
            In this order: ``stt``, ``tts``, ``wake_detector`` and ``barge_in``.
        """
        stt_cfg = self.config.get("stt", {})
        tts_cfg = self.config.get("tts", {})
        wake_cfg = self.config.get("wake_word", {})
        barge_in_cfg = self.config.get("barge_in", {})
        self.io_errors: dict[str, str] = {}
        # Process roles build only some components; None builds all.
        want = (lambda name: only is None or name in only)

        # Saved per-device calibration: fills in only the
        # settings the config leaves unset, and is ignored if it was made
        # on a different input device.
        calib: Optional[dict] = None
        if barge_in_cfg.get("use_calibration", True):
            try:
                calib = load_calibration(device=current_input_device_name())
            except Exception:
                calib = None
        if calib:
            logger.info(
                "Using saved mic calibration (min_rms=%g, vad=%d, wake=%s). "
                "Settings in your config take precedence.",
                calib["min_rms"], calib["vad_aggressiveness"], calib["wake_sensitivity"],
            )
        calib_vad = calib["vad_aggressiveness"] if calib else 2

        stt: Optional[HestiaSTT] = None
        try:
            if not want("stt"):
                raise _Skipped()
            stt = HestiaSTT(
                model_size=stt_cfg.get("model_size", "base.en"),
                device=stt_cfg.get("device", "cuda"),
                compute_type=stt_cfg.get("compute_type", "int8"),
                samplerate=stt_cfg.get("samplerate", 16000),
                noise_filter=stt_cfg.get("noise_filter", True),
                silence_frames=stt_cfg.get("silence_frames", 33),
                vad_aggressiveness=stt_cfg.get("vad_aggressiveness", calib_vad),
                language=str(stt_cfg.get("language", "en")),
                lazy=True,
                languages=stt_cfg.get("languages"),
                smart_end=bool(stt_cfg.get("smart_end", True)),
            )
        except _Skipped:
            pass
        except Exception as exc:
            self.io_errors["stt"] = str(exc) or exc.__class__.__name__
            logger.warning("Speech-to-text unavailable: %s", self.io_errors["stt"])

        # Echo cancellation needs a playback reference, which only Piper
        # exposes. Off unless explicitly enabled.
        ec_cfg = barge_in_cfg.get("echo_cancel") or {}
        echo_reference = None
        if ec_cfg.get("enabled", False):
            if tts_cfg.get("engine", "pyttsx3") in ("piper", "kokoro"):
                echo_reference = EchoReference()
            else:
                logger.warning(
                    "barge_in.echo_cancel.enabled needs tts.engine: piper or kokoro "
                    "(pyttsx3 plays through the OS, so there is no playback "
                    "reference to cancel); leaving echo cancellation off."
                )

        try:
            if not want("tts"):
                raise _Skipped()
            tts = HestiaTTS(
                engine=tts_cfg.get("engine", "pyttsx3"),
                rate=tts_cfg.get("rate", 175),
                volume=tts_cfg.get("volume", 1.0),
                piper_model_path=tts_cfg.get("piper_model_path"),
                voices=tts_cfg.get("voices"),
                echo_reference=echo_reference,
                kokoro_voice=str(tts_cfg.get("kokoro_voice") or "af_heart"),
                kokoro_hindi=str(tts_cfg.get("kokoro_hindi_voice") or "hf_alpha"),
                acknowledge=float(tts_cfg.get("acknowledge_after", 0.9) or 0),
            )
        except _Skipped:
            tts = NullTTS()
        except Exception as exc:
            tts = NullTTS()
            self.io_errors["tts"] = str(exc) or exc.__class__.__name__
            logger.warning("Text-to-speech unavailable: %s", self.io_errors["tts"])

        if echo_reference is not None and getattr(tts, "engine", None) not in ("piper", "kokoro"):
            logger.warning(
                "Piper or Kokoro isn't the active TTS engine (model missing?); "
                "echo cancellation is off."
            )
            echo_reference = None

        wake_detector: Optional[WakeWordDetector] = None
        try:
            if not want("wake"):
                raise _Skipped()
            wake_detector = WakeWordDetector(
                model_path=wake_cfg.get("model_path", "models/vosk-model-small-en-us-0.15"),
                wake_words=wake_cfg.get("wake_words"),
                sensitivity=wake_cfg.get(
                    "sensitivity", calib["wake_sensitivity"] if calib else "normal"
                ),
            )
        except _Skipped:
            pass
        except Exception as exc:
            self.io_errors["wake_word"] = str(exc) or exc.__class__.__name__
            logger.warning("Wake-word detection unavailable: %s", self.io_errors["wake_word"])

        # Barge-in is opt-out (default true): it only ever runs while
        # Hestia is speaking (see Hestia._speak_streaming /
        # _speak_with_barge_in), so leaving it enabled costs nothing when
        # the user never interrupts, and lets them the moment they do.
        barge_in: Optional[BargeInListener] = None
        try:
            if not want("barge"):
                raise _Skipped()
            if calib and calib.get("echo_loud") and echo_reference is None and not barge_in_cfg.get("force", False):
                logger.info("Talking over her is off: with this microphone she hears herself louder than you. "
                            "Use a headset, or set barge_in.force to try it all the same.")
                raise _Skipped()
            canceller = None
            if echo_reference is not None:
                canceller = NLMSEchoCanceller(
                    echo_reference,
                    filter_len=int(ec_cfg.get("filter_len", 1024)),
                    mu=float(ec_cfg.get("mu", 0.4)),
                    delay_ms=float(ec_cfg.get("delay_ms", 0.0)),
                )
            barge_in = BargeInListener(
                samplerate=barge_in_cfg.get("samplerate", stt_cfg.get("samplerate", 16000)),
                vad_aggressiveness=barge_in_cfg.get("vad_aggressiveness", calib_vad),
                speech_frames_to_trigger=barge_in_cfg.get("speech_frames_to_trigger", 3),
                # See core/barge_in.py's docstring: min_rms is the cheap
                # lever against false self-interruptions from Hestia's own
                # voice bleeding into the mic on shared speaker/mic
                # hardware (e.g. a laptop). `python main.py --calibrate-mic`
                # measures a value for this device; an explicit value here
                # always wins over the saved calibration. Raise it if she's
                # interrupting herself; lower it (or use a headset, the
                # real fix) if real interruptions go unnoticed.
                # 300 is what the settings file came with, not a choice of yours; what was measured here is better.
                min_rms=calib["min_rms"] if calib and float(barge_in_cfg.get("min_rms", 300.0)) == 300.0 else barge_in_cfg.get("min_rms", 300.0),
                pre_roll_frames=barge_in_cfg.get("pre_roll_frames", 10),
                post_trigger_silence_frames=barge_in_cfg.get(
                    "post_trigger_silence_frames", stt_cfg.get("silence_frames", 33) - 8
                ),
                max_capture_seconds=barge_in_cfg.get("max_capture_seconds", 12.0),
                echo_canceller=canceller,
            )
        except _Skipped:
            pass
        except Exception as exc:
            self.io_errors["barge_in"] = str(exc) or exc.__class__.__name__
            logger.warning("Barge-in unavailable: %s", self.io_errors["barge_in"])

        return stt, tts, wake_detector, barge_in

    # -- Heartbeat / web UI / sync API ------------------------------------

    def build_heartbeat(
        self, mnemosyne: MnemosyneEngine, diagnostics: Any = None,
        apollo: Any = None, artemis: Any = None, prometheus: Any = None,
        pluto: Any = None, classifier: Any = None, hermes: Any = None,
    ) -> HestiaHeartbeat:
        """Diagnostics powers the nightly low-confidence review; optional, so a heartbeat built without one
        just never runs that job, same as every other diagnostics-gated feature.

        Args:
            mnemosyne (MnemosyneEngine): The Mnemosyne memory engine.
            diagnostics (Any): Keeps the figures for the status page. Optional.
            apollo (Any): The Apollo health engine. Optional.
            artemis (Any): The Artemis habit engine. Optional.
            prometheus (Any): The Prometheus web engine. Optional.
            pluto (Any): The Pluto finance engine. Optional.
            classifier (Any): The fast classifier. Optional.
            hermes (Any): The Hermes email and calendar engine. Optional.

        Returns:
            HestiaHeartbeat: Diagnostics powers the nightly low-confidence review; optional, so a
                heartbeat built without one just never runs that job, same as every other
                diagnostics-gated feature.
        """
        maintenance = None
        maint_cfg = self.config.get("maintenance") or {}
        if maint_cfg.get("enabled", True):
            maintenance = DBMaintenance(
                paths=maint_cfg.get("extra_paths") or None,
                free_ratio_threshold=float(maint_cfg.get("free_ratio_threshold", 0.2)),
                min_interval_days=int(maint_cfg.get("min_interval_days", 7)),
            )
        # Daily verified snapshots of every SQLite database (core/db_backup.py). On by default: it only reads the
        # databases and writes a few small files under data/backups/.
        backup = None
        backup_cfg = self.config.get("backup") or {}
        if backup_cfg.get("enabled", True):
            backup = DBBackup(
                backup_dir=(Path(backup_cfg["dir"]) if backup_cfg.get("dir") else None),
                keep=int(backup_cfg.get("keep", 7)),
                paths=backup_cfg.get("extra_paths") or None,
                start_hour=int(backup_cfg.get("start_hour", 2)),
                keep_weekly=int(backup_cfg.get("keep_weekly", 4)),
                keep_monthly=int(backup_cfg.get("keep_monthly", 6)),
                mirror_dir=(Path(backup_cfg["mirror_dir"]) if backup_cfg.get("mirror_dir") else None),
            )
        # Hourly per-module metrics are also appended to data/metrics/ (30 days kept); `python -m core.metrics report`.
        metrics_cfg = self.config.get("metrics") or {}
        metrics_dir = Path(metrics_cfg.get("dir", "data/metrics")) if metrics_cfg.get("persist", True) else None
        logging_cfg = self.config.get("logging") or {}
        return HestiaHeartbeat(
            interval=1800, mnemosyne=mnemosyne, diagnostics=diagnostics,
            apollo=apollo, maintenance=maintenance, artemis=artemis,
            prometheus=prometheus, pluto=pluto, classifier=classifier,
            hermes=hermes, backup=backup, metrics_dir=metrics_dir,
            logs_dir=Path(logging_cfg.get("dir", "logs")),
            log_retention_days=int(logging_cfg.get("retention_days", 30)),
        )

    def build_web_ui(
        self,
        mnemosyne: MnemosyneEngine,
        process_fn,
        apollo: Optional[ApolloEngine],
        pluto: Optional[Any] = None,
        artemis: Optional[Any] = None,
        chronos: Optional[Any] = None,
        athena: Optional[Any] = None,
        skill_loader: Optional[Any] = None,
        stt: Optional[HestiaSTT] = None,
        tts: Optional[HestiaTTS] = None,
        voice_state: Optional[Any] = None,
        iris: Optional[Any] = None,
        process_traced_fn=None,
        config_path: Optional[Path] = None,
        stream_fn=None,
        devices: Optional[Any] = None,
    ) -> Optional[Any]:
        """Build the web app and start it.

        Args:
            mnemosyne (MnemosyneEngine): The Mnemosyne memory engine.
            process_fn: Answers a request.
            apollo (Optional[ApolloEngine]): The Apollo health engine.
            pluto (Optional[Any]): The Pluto finance engine. Optional.
            artemis (Optional[Any]): The Artemis habit engine. Optional.
            chronos (Optional[Any]): The Chronos time engine. Optional.
            athena (Optional[Any]): The Athena research engine. Optional.
            skill_loader (Optional[Any]): Loads added modules. Optional.
            stt (Optional[HestiaSTT]): Turns speech into text. Optional.
            tts (Optional[HestiaTTS]): Turns text into speech. Optional.
            voice_state (Optional[Any]): Shows whether Hestia listens or speaks. Optional.
            iris (Optional[Any]): The Iris vision engine. Optional.
            process_traced_fn: Answers a request and says how it was understood. Optional.
            config_path (Optional[Path]): The settings file. Optional.
            stream_fn: Gives an answer piece by piece while it is written. Optional.
            devices (Optional[Any]): The device hub. Optional.

        Returns:
            Optional[Any]: The web app, already running. None if ``Exception`` is caught.
        """
        try:
            from web_ui import HestiaWebUI

            # `webui:` in laptop_config.yaml. host/port were validated but never
            # passed on, so the page always bound to 127.0.0.1:5000. Secrets
            # prefer the environment so they need not live in the YAML.
            wcfg = self.config.get("webui") or {}
            web_ui = HestiaWebUI(
                memory=mnemosyne,
                process_fn=process_fn,
                host=str(wcfg.get("host") or "127.0.0.1"),
                port=int(wcfg.get("port") or 5000),
                api_key=os.environ.get("HESTIA_WEB_API_KEY") or wcfg.get("api_key") or None,
                password=os.environ.get("HESTIA_WEB_PASSWORD") or wcfg.get("password") or None,
                password_hash=wcfg.get("password_hash") or None,
                secret_key=os.environ.get("HESTIA_WEB_SECRET") or wcfg.get("secret_key") or None,
                session_hours=float(wcfg.get("session_hours") or 12),
                cookie_secure=bool(wcfg.get("cookie_secure", False)),
                allowed_origins=wcfg.get("allowed_origins") or None,
                apollo=apollo,
                pluto=pluto,
                artemis=artemis,
                chronos=chronos,
                athena=athena,
                iris=iris,
                skill_loader=skill_loader,
                stt=stt,
                tts=tts,
                voice_state=voice_state,
                process_traced_fn=process_traced_fn,
                config_path=config_path,
                stream_fn=stream_fn,
                devices=devices,
            )
            web_ui.start()
            logger.info("Web UI started.")
            return web_ui
        except Exception:
            logger.exception("Web UI failed to start; continuing without it.")
            return None

    def build_telegram_bot(
        self,
        process_fn,
        stt: Optional[HestiaSTT],
        memory: Optional[Any] = None,
        *,
        classify_fn=None,
        pending_fn=None,
        snooze_fn=None,
        ingest_photo_fn=None,
        ingest_document_fn=None,
        should_push_fn=None,
        tts=None,
        stream_fn=None,
        identify_photo_fn=None,
    ) -> Optional[Any]:
        """Start the Telegram bot in-process, using the already-initialised
        Hestia stack.

        Previously this was only reachable via ``python -m core.telegram_bot``,
        but that module has no ``__main__`` entry point — running it standalone
        does nothing (imports the class, then exits). Wiring it here, the same
        way web UI and the sync API are wired, is what actually starts it, and
        gives it access to a fully-initialised ``process_fn`` (STT, memory,
        orchestrator, etc.) instead of requiring a second, separate init path.

        Note: the bot token is read directly from the ``TELEGRAM_BOT_TOKEN``
        environment variable, same as Dionysus reads its API keys —
        ``config/laptop_config.yaml`` deliberately has no ``token:`` key.
        (An earlier version of that file wrote one as
        ``${TELEGRAM_BOT_TOKEN}``, but ``_load_config`` uses plain
        ``yaml.safe_load`` with no env-var interpolation, so that
        placeholder was never actually resolved — it just looked like it
        worked. Removed rather than "fixed" via interpolation, since
        secrets belong in the environment regardless.)

        The keyword hooks are what turn the bot from a text relay into the
        full Telegram front-end; each is optional and the
        bot degrades to its plain behaviour without it. Config under
        ``telegram:`` (all optional, see laptop_config.example.yaml):
        ``roles`` / ``role_policies`` (per-chat intent scoping),
        ``push_notifications`` (mirror reminders and other proactive
        announcements to the owner chats, with Snooze/Done buttons) and
        ``snooze_minutes``.

        Args:
            process_fn: Answers a request.
            stt (Optional[HestiaSTT]): Turns speech into text.
            memory (Optional[Any]): Memory engine to use. Optional.
            classify_fn: Names the intent of a request. Optional.
            pending_fn: Says whether something waits for your yes. Optional.
            snooze_fn: Puts the last reminder off. Optional.
            ingest_photo_fn: Takes in a photo. Optional.
            ingest_document_fn: Takes in a document. Optional.
            should_push_fn: Says whether a message may be sent now. Optional.
            tts: Turns text into speech. Optional.
            stream_fn: Gives an answer piece by piece while it is written. Optional.
            identify_photo_fn: Says what is on a photo. Optional.

        Returns:
            Optional[Any]: The bot, already running. None when there is nothing to give.
        """
        telegram_cfg = self.config.get("telegram", {})
        if not telegram_cfg.get("enabled", False):
            return None

        token = os.getenv("TELEGRAM_BOT_TOKEN", "")
        if not token:
            logger.warning(
                "Telegram enabled in config but TELEGRAM_BOT_TOKEN is not set "
                "in the environment; skipping Telegram bot startup."
            )
            return None

        ids = [i for i in (telegram_cfg.get("allowed_chat_ids") or []) if str(i) != "123456789"]      # that one stood in the example configuration
        if not ids and not telegram_cfg.get("roles"):
            logger.warning("Telegram is off: put your own chat id under telegram.allowed_chat_ids in the config (message @userinfobot to get it). Without one, anybody could use the bot.")
            return None

        try:
            from core.telegram_bot import HestiaTelegramBot
            bot = HestiaTelegramBot(
                token=token,
                process_fn=process_fn,
                allowed_chat_ids=ids,
                stt=stt,
                memory=memory,
                roles=telegram_cfg.get("roles"),
                role_policies=telegram_cfg.get("role_policies"),
                classify_fn=classify_fn,
                pending_fn=pending_fn,
                snooze_fn=snooze_fn,
                ingest_photo_fn=ingest_photo_fn,
                ingest_document_fn=ingest_document_fn,
                should_push_fn=should_push_fn,
                snooze_minutes=telegram_cfg.get("snooze_minutes") or (10, 60),
                tts=tts,
                stream_fn=stream_fn,
                identify_photo_fn=identify_photo_fn,
                voice_replies=str(telegram_cfg.get("voice_replies", "auto")),
                live_replies=bool(telegram_cfg.get("live_replies", True)),
            )
            if telegram_cfg.get("push_notifications", False):
                bot.attach_event_bus(bus)
            bot.start()
            logger.info("Telegram bot started.")
            return bot
        except Exception:
            logger.exception("Telegram bot failed to start; continuing without it.")
            return None

    # Hosts that are only reachable from this machine. Anything else means
    # /sync/* is potentially reachable by other devices/users. Mirrors the
    # same constant/contract in web_ui.py's _register_auth_guard.
    _LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

    def start_sync_api(
        self,
        mnemosyne: MnemosyneEngine,
        diagnostics: Any = None,
        nlu: Any = None,
    ) -> None:
        """Start the interface for syncing with other devices, if it is switched on.

        Args:
            mnemosyne (MnemosyneEngine): The Mnemosyne memory engine.
            diagnostics (Any): Keeps the figures for the status page. Optional.
            nlu (Any): The part that understands requests. Optional.
        """
        if not self.sync_cfg.get("enabled", False):
            return

        host = self.sync_cfg.get("host", "127.0.0.1")
        port = int(self.sync_cfg.get("port", 5001))

        # Shared secret for /sync/*, same convention as TELEGRAM_BOT_TOKEN:
        # read from the environment, never from the YAML, so it can't end
        # up committed or zipped up alongside the rest of the config.
        api_key = os.getenv("HESTIA_SYNC_API_KEY", "").strip() or None

        if not api_key and host not in self._LOOPBACK_HOSTS:
            logger.error(
                "Refusing to start Sync API: host=%r is not loopback-only "
                "and HESTIA_SYNC_API_KEY is not set. Set that environment "
                "variable, or bind sync.host to 127.0.0.1 for strictly-"
                "local use.", host,
            )
            return

        if not api_key:
            logger.warning(
                "Sync API starting without HESTIA_SYNC_API_KEY — /sync/* "
                "is unauthenticated. This is only safe because host=%r is "
                "loopback-only.", host,
            )

        try:
            import uvicorn
            from api import create_app

            # diagnostics/nlu power /health/modules; both
            # are optional there, so passing None degrades the endpoint to
            # status="unknown" rather than breaking the sync API.
            sync_app = create_app(api_key=api_key, diagnostics=diagnostics, nlu=nlu,
                                  rate_limit_per_minute=int(self.sync_cfg.get("rate_limit_per_minute", 120) or 0))
            sync_app.state.memory = mnemosyne

            def _run() -> None:
                """Serve the sync interface."""
                uvicorn.run(sync_app, host=host, port=port, log_level="warning")

            threading.Thread(target=_run, daemon=True, name="SyncAPI").start()
            logger.info(
                "Sync API running at http://%s:%d%s",
                host, port, " (authenticated)" if api_key else "",
            )
        except Exception:
            logger.exception("Sync API failed to start; continuing without it.")


# ---------------------------------------------------------------------------
# Hestia
# ---------------------------------------------------------------------------

class Hestia:
    """
    Top-level wiring class.

    Delegates all subsystem construction to ``HestiaBuilder`` and owns only
    the dependency order, the resulting references, and connecting
    already-built subsystems together (the event bus). Exposes
    ``process_text`` as the single synchronous query entry point.
    """

    # Last thing Hestia said in reply to you or announced proactively, for
    # "repeat that". Deliberately NOT updated by "Yes?" /
    # "I didn't catch that." / local-command acknowledgements.
    _last_spoken: str = ""
    # Routing record of the query this thread handled last (see
    # process_text_traced). Thread-local so concurrent web/Telegram/voice
    # queries cannot read each other's.
    _trace_local = threading.local()
    _voice_io_errors: dict = {}
    # Speaker identification: None = off; the identity is for the
    # voice utterance being handled right now and is cleared after each turn.
    speaker_id: Optional[speaker_id_mod.SpeakerID] = None
    _speaker_identity: Optional[speaker_id_mod.Identity] = None

    @property
    def voice_state(self) -> VoiceState:
        """Shared listening-state + do-not-disturb holder (see
        core/voice_state.py). Created on first use so the object also exists
        on instances built without running __init__.

        Returns:
            VoiceState: Shared listening-state + do-not-disturb holder (see core/voice_state.py).
        """
        vs = self.__dict__.get("_voice_state")
        if vs is None:
            vs = VoiceState()
            self.__dict__["_voice_state"] = vs
        return vs

    # Class-level defaults so a bare/stand-in instance behaves as the original
    # single process.
    role: str = "all"
    profile: Optional[RoleProfile] = None
    _queue: Optional[EventQueue] = None

    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG, headed: bool = False,
                 role: str = "all", headless: bool = False) -> None:
        """Initialise the ``Hestia``.

        Args:
            config_path (str | Path): The settings file. Defaults to ``_DEFAULT_CONFIG``.
            headed (bool): Whether browser windows are shown. Defaults to ``False``.
            role (str): Which part of Hestia this program is. Defaults to ``'all'``.
            headless (bool): Leave out the wake word and everything that keeps the microphone open. Defaults to ``False``.
        """
        logger.info("Initialising Hestia…")
        # Process role. "all" is the original single process; "core"
        # and "jobs" build only their half (see core/process_split.py).
        self.role: str = role
        self.profile: RoleProfile = profile_for(role)
        if headless:
            self.profile = dataclasses.replace(self.profile, wake_word=False, barge_in=False)
        self._queue: Optional[EventQueue] = None
        self._bridge: Optional[EventBridge] = None
        self._query_server: Optional[CoreQueryServer] = None
        self._config_path = Path(config_path)
        self.config = _load_config(self._config_path)
        self.speaker_id = speaker_id_mod.SpeakerID.from_config(self.config.get("speaker_id"))
        if headed:
            # --headed: show the browser and slow it down so you can
            # follow what it's doing. An explicit slow_mo_ms in the config wins.
            browser_cfg = self.config.setdefault("browser", {})
            browser_cfg["headless"] = False
            browser_cfg.setdefault("slow_mo_ms", 250)
        builder = HestiaBuilder(self.config)

        # Derived config sections (read-only after __init__)
        self._ollama_cfg: dict[str, Any] = builder.ollama_cfg
        self._google_cfg: dict[str, Any] = builder.google_cfg
        self._sync_cfg: dict[str, Any] = builder.sync_cfg

        # -- Construction (via builder), in dependency order --------------
        self.ollama_manager = builder.build_ollama_manager()

        self.llm = builder.build_llm(self.ollama_manager)
        self.nlu = builder.build_nlu()
        # Trained intent classifier: off unless classifier.mode is set.
        self.classifier = builder.build_classifier()
        self.nlu.attach_classifier(self.classifier)
        if role != "all":
            self._queue = EventQueue(queue_path(self.config), origin=role)

        self.mnemosyne = builder.build_mnemosyne(self.llm)
        self.nlu.set_memory(self.mnemosyne)

        # Lowest-priority location source (see MnemosyneEngine.
        # ensure_device_location_via_ip docstring for the full priority
        # order). Backgrounded so a slow/unreachable IP-geolocation API
        # never delays CLI startup; it's a no-op once GPS/Telegram has
        # already provided a location.
        if _ip_location_wanted(self.config):
            threading.Thread(
                target=self.mnemosyne.ensure_device_location_via_ip,
                daemon=True,
                name="IPLocationFallback",
            ).start()

        # Observability first: the routing log has to be ready before the
        # very first query, and Diagnostics is injected into CoreModule
        # during orchestrator construction below. The orchestrator itself
        # is bound afterwards (chicken-and-egg: modules_status needs the
        # orchestrator, the orchestrator's CoreModule needs Diagnostics).
        self.diagnostics = Diagnostics()

        from core import packages
        lacking = packages.sentence(packages.missing())
        if lacking:
            logger.warning("%s. Some abilities won't work until you run: %s", lacking, packages.HOW)

        optional_modules = builder.build_optional_modules(self.llm)
        self.athena        = optional_modules["athena"]
        self.iris           = optional_modules["iris"]
        self.google_agent   = optional_modules["google_agent"]
        self.browser_agent: Optional[HestiaBrowserAgent] = optional_modules["browser_agent"]

        # Quizzes draw their questions from Athena's documents, and the
        # arXiv monitor hands new papers to Athena's ingest.
        attach_athena = getattr(self.mnemosyne, "attach_athena", None)
        if self.athena is not None and callable(attach_athena):
            attach_athena(self.athena)
        # The memory web links photos (captions, places, text) with everything else Hestia remembers.
        attach_iris = getattr(self.mnemosyne, "attach_iris", None)
        if self.iris is not None and callable(attach_iris):
            attach_iris(self.iris)

        self.orchestrator, self.apollo, self.pluto, self.artemis, self.chronos = (
            builder.build_orchestrator(
                self.mnemosyne, optional_modules, diagnostics=self.diagnostics
            )
        )
        self.diagnostics.bind_orchestrator(self.orchestrator)
        self.orchestrator.attach_classifier(self.classifier)
        self.rectifier = self._build_self_improvement()                # self-correction + self-check
        self.nlu.set_pending_probe(self.orchestrator.is_pending_reply)
        self.orchestrator.attach_event_bus(bus)
        plans_cfg = self.config.get("plans") or {}
        try:
            self.orchestrator.attach_plans(
                store_path=plans_cfg.get("store_path", "data/hecate/plans.db"),
                policy_path=plans_cfg.get("policy_path", "data/hecate/autonomy.json"),
            )
        except Exception:
            logger.warning("Plans could not be stored on disk; keeping them in memory.", exc_info=True)
        self._attach_platform()
        self.shadow = builder.build_shadow()
        if self.shadow is not None:
            self.orchestrator.attach_shadow(self.shadow)
            logger.info("Shadow mode on for %d rule(s).", len(self.shadow.rules.rules))

        prof = self.profile
        io_parts = frozenset(
            name for name, on in (("stt", prof.stt), ("tts", prof.tts),
                                  ("wake", prof.wake_word), ("barge", prof.barge_in)) if on)
        self.stt, self.tts, self.wake_detector, self.barge_in = builder.build_io(only=io_parts)
        self._voice_io_errors = dict(getattr(builder, "io_errors", {}) or {})
        # Barge-in needs a working listener; if it failed to build there is
        # simply nothing to arm (see build_io).
        self._barge_in_enabled: bool = bool(
            self.config.get("barge_in", {}).get("enabled", True)
            and self.barge_in is not None
        )

        # -- Wiring: connect already-built subsystems together -------------
        self._init_event_bus()

        self.hephaestus = getattr(self.orchestrator, "_modules", {}).get("hephaestus")
        self.prometheus = getattr(self.orchestrator, "_modules", {}).get("prometheus")
        self.hermes = getattr(self.orchestrator, "_modules", {}).get("hermes")
        self.heartbeat = builder.build_heartbeat(
            self.mnemosyne, diagnostics=self.diagnostics, apollo=self.apollo,
            artemis=self.artemis, prometheus=self.prometheus, pluto=self.pluto,
            classifier=self.classifier, hermes=self.hermes,
        )
        # Modules with their own scheduled work (core/heartbeat.py runs run_background_jobs on each).
        self.heartbeat.background_modules = [
            m for m in (self.athena, self.hermes, self.artemis, self.chronos, self.pluto,
                        self.prometheus, getattr(self.orchestrator, "_modules", {}).get("oracle"),
                        getattr(self.orchestrator, "_modules", {}).get("charon"),
                        getattr(self.orchestrator, "_modules", {}).get("demeter"),
                        getattr(self.orchestrator, "_modules", {}).get("tethys"))
            if m is not None and callable(getattr(m, "run_background_jobs", None))]
        self.heartbeat.reminder_store = getattr(self.chronos, "_store", None)
        # Pluto's alerts are published as alert.raised; the attention engine decides how to deliver them.
        self.heartbeat.attention = getattr(self, "attention", None)
        # Chronos owns reminder delivery (recurring, snooze, location and the
        # missed-reminder catch-up on startup -). When its
        # scheduler is running the heartbeat must not also fire one-shot
        # reminders, or each would be announced twice.
        chronos_cfg = self.config.get("chronos", {}) or {}
        if chronos_cfg.get("scheduler_enabled", True) and prof.chronos_scheduler:
            try:
                started = self.chronos.start_scheduler(
                    chronos_cfg.get("scheduler_interval_seconds")
                )
            except Exception:
                logger.exception("Chronos scheduler failed to start; heartbeat keeps reminders.")
                started = False
            if started:
                self.heartbeat.handle_reminders = False
                logger.info("Chronos scheduler started; heartbeat reminders disabled.")
        if getattr(self, "_self_check_fn", None) is not None:
            self.heartbeat.self_check = self._self_check_fn
        if prof.heartbeat:
            self.heartbeat.start()
            aeolus = getattr(self.orchestrator, "_modules", {}).get("aeolus")
            if aeolus is not None:
                aeolus.start()                              # watches the house and runs its automations
            soteria = getattr(self.orchestrator, "_modules", {}).get("soteria")
            if soteria is not None:
                soteria.start()                             # goes on with the filter and the watch, if you switched them on
            logger.info("Heartbeat started (interval=1800 s).")
            # Background work runs only in the process that owns the heartbeat, so a second Hestia process
            # (voice, sync) never starts a duplicate.
            starter = getattr(self.prometheus, "start_background_tasks", None)
            if callable(starter):
                starter()       # recurring web briefs and agent tasks resume after a restart
            athena_bg = getattr(self.athena, "start_background_tasks", None) if self.athena is not None else None
            if callable(athena_bg):
                try:
                    athena_bg()     # keeps the laptop index fresh, once you have asked for a first scan
                except Exception:
                    logger.exception("Athena background tasks failed to start")
        else:
            logger.info("Heartbeat not started in the %s process.", role)

        self.devices = self._build_devices() if prof.web_ui else None
        core_module = getattr(self.orchestrator, "_modules", {}).get("core")
        self.platform = self._build_platform(core_module) if prof.web_ui else None
        keeper = getattr(self.orchestrator, "_modules", {}).get("soteria")
        if keeper is not None and self.platform is not None:
            keeper.phrase = self.platform.phrase                    # opens the safe box with copies of your documents
        if core_module is not None:
            core_module.devices = self.devices
        self.web_ui = None if not prof.web_ui else builder.build_web_ui(
            self.mnemosyne,
            self.process_text,
            self.apollo,
            pluto=self.pluto,
            artemis=self.artemis,
            chronos=self.chronos,
            athena=self.athena,
            stt=self.stt,
            # A NullTTS has nothing to synthesise with; hand the web UI None
            # so /api/tts reports "not available" instead of failing per call.
            tts=self.tts if getattr(self.tts, "available", True) else None,
            voice_state=self.voice_state,
            iris=self.iris,
            process_traced_fn=self.process_text_traced,
            config_path=self._config_path,
            stream_fn=self.process_text_stream,
            devices=self.devices,
        )
        if self.web_ui is not None:
            self.web_ui.pending_fn = self._has_pending_confirmation
            self.web_ui.aeolus = getattr(self.orchestrator, "_modules", {}).get("aeolus")
            self.web_ui.soteria = getattr(self.orchestrator, "_modules", {}).get("soteria")
            self.web_ui.demeter = getattr(self.orchestrator, "_modules", {}).get("demeter")
            self.web_ui.charon = getattr(self.orchestrator, "_modules", {}).get("charon")
            self.web_ui.dionysus = getattr(self.orchestrator, "_modules", {}).get("dionysus")
            self.web_ui.orpheus = getattr(self.orchestrator, "_modules", {}).get("orpheus")
            self.web_ui.modules_on = lambda: set(getattr(self.orchestrator, "_modules", {}))
            self.web_ui.platform = self.platform
            self.web_ui.team, self.web_ui.teacher = getattr(core_module, "team_lead", None), getattr(core_module, "teacher", None)

        self.alexa = self._build_alexa() if prof.web_ui else None
        if core_module is not None:
            core_module.alexa = self.alexa

        self.telegram_bot = None if not prof.telegram else builder.build_telegram_bot(
            self.process_text, self.stt, self.mnemosyne,
            classify_fn=self._classify_for_telegram,
            pending_fn=self._has_pending_confirmation,
            snooze_fn=self._telegram_snooze,
            ingest_photo_fn=self._telegram_ingest_photo,
            ingest_document_fn=self._telegram_ingest_document,
            should_push_fn=lambda: not self.voice_state.dnd_active(),
            tts=self.tts if getattr(self.tts, "available", True) else None,
            stream_fn=self.process_text_stream,
            identify_photo_fn=self._identify_photo,
        )

        if prof.sync_api:
            builder.start_sync_api(
                self.mnemosyne, diagnostics=self.diagnostics, nlu=self.nlu
            )

        # Cross-process wiring: bridge chosen bus topics to the
        # local queue, and let the voice process ask this one questions.
        if self._queue is not None:
            self._bridge = EventBridge(
                bus, self._queue, consumer=f"bridge.{role}",
                export=prof.export_topics, imports=prof.import_topics)
            self._bridge.start()
            if prof.serve_queries:
                self._query_server = CoreQueryServer(self._queue, self.process_text)
                self._query_server.start()
            logger.info("Process role %r connected to the queue at %s.", role, self._queue.path)

        self._start_hot_reload_watchers()

        gpu.preload_soon(self.config.get("ollama"))
        logger.info("Hestia is ready.")

    # ------------------------------------------------------------------
    # Event-bus wiring (connects already-built subsystems; not construction)
    # ------------------------------------------------------------------

    def _build_self_improvement(self):
        """Learning from corrections (core/self_improve.py) and the daily self-check (core/self_check.py).

        Nothing here is required: a failure is logged and Hestia runs exactly as before.

        Returns:
            Learning from corrections (core/self_improve.py) and the daily self-check
                (core/self_check.py). None if ``Exception`` is caught or ``cfg.get('enabled', True)
                is False``.
        """
        try:
            from core.self_improve import Rectifier
            from core import self_check
        except Exception:
            logger.warning("Self-improvement unavailable.", exc_info=True)
            return None
        nlu, classifier, orchestrator = self.nlu, self.classifier, self.orchestrator

        def _route(text: str):
            """Say how a sentence would be understood.

            Args:
                text (str): The text to work on.

            Returns:
                The value of ``(res.get('intent'), float(res.get('confidence') or 0.0))``.
            """
            res = nlu.understand(text) or {}
            return res.get("intent"), float(res.get("confidence") or 0.0)

        def _aliases_changed():
            """Read the learned phrases again."""
            n = nlu.reload_aliases()
            logger.info("Alias layer reloaded after learning (%d phrases).", n)

        cfg = (self.config.get("self_improvement") or {}) if isinstance(self.config, dict) else {}
        if cfg.get("enabled", True) is False:
            return None
        rect = Rectifier(router=_route,
                         retrain=getattr(classifier, "train", None) if getattr(classifier, "enabled", False) else None,
                         on_aliases_changed=_aliases_changed,
                         promote_after=int(cfg.get("promote_after", 2)))
        self.diagnostics.attach_rectifier(rect)

        def _run_check():
            """Run the nightly self-check.

            Returns:
                The result of the check.
            """
            return self_check.run(orchestrator=orchestrator, classifier=classifier, rectifier=rect)

        core = getattr(orchestrator, "_modules", {}).get("core")
        if core is not None and hasattr(core, "attach_self_improvement"):
            core.attach_self_improvement(rect, _run_check)
        self._self_check_fn = _run_check
        return rect

    def _attach_platform(self) -> None:
        """Connect Hestia's own platform pieces: alert ranking, "when X, do Y" rules, and the intents that
        let you approve plans and set how much Hestia does without asking.

        * The attention engine (core/attention.py) hears every ``alert.raised``, ``risk.raised``,
          ``email.reply_overdue``, ``goal.at_risk`` and ``insight.created`` event, and decides between
          speaking now, the inbox and the morning brief (``attention:`` in the config).
        * Rules (core/event_rules.py, kept in ``data/event_rules.json``) run their action as a plan when
          their event happens, under the same autonomy policy as everything else.
        """
        from core.attention import AttentionEngine
        from core.event_rules import RuleEngine, RuleStore
        att_cfg = self.config.get("attention") or {}
        rules_cfg = self.config.get("rules") or {}
        inbox_store = None
        try:
            from core.inbox import get_store
            inbox_store = get_store((self.config.get("inbox") or {}).get("db_path", "data/inbox.db"))
        except Exception:
            logger.debug("inbox unavailable for the attention engine", exc_info=True)
        if inbox_store is not None:
            self.orchestrator.deliver = lambda asked, text: inbox_store.add("hestia", f"later:{time.time():.0f}", f"Finished: {asked}", kind="result", detail=text[:4000], priority=1)
        self.orchestrator.on_work = lambda god, intent, on: bus.emit("at_work", {"god": god, "doing": intent.replace("_", " "), "on": on})
        self.voice_state.on_change = lambda state: bus.emit("at_work", {"type": "voice", "state": state})
        self.attention = AttentionEngine(lambda d: bus.emit("speak", d), inbox=inbox_store, config=att_cfg,
                                         state_path=att_cfg.get("state_path", "data/attention.json"))
        self.rules = RuleStore(rules_cfg.get("path", "data/event_rules.json"))
        self.rule_engine = RuleEngine(self.rules, lambda: self.orchestrator.plans)

        def _on_any(data: Any) -> None:
            """Pass every module event to the attention engine and the rules.

            Args:
                data (Any): Whatever was emitted; only module event envelopes are used.
            """
            if not isinstance(data, dict) or "type" not in data or "payload" not in data:
                return
            try:
                self.attention.on_event(data)
            except Exception:
                logger.exception("attention engine failed on %s", data.get("type"))
            try:
                self.rule_engine.on_event(data)
            except Exception:
                logger.exception("rules failed on %s", data.get("type"))

        bus.on("*", _on_any)
        core = getattr(self.orchestrator, "_modules", {}).get("core")
        if core is not None and hasattr(core, "attach_platform"):
            core.attach_platform(plans=lambda: self.orchestrator.plans, rules=self.rules,
                                 attention=self.attention, classify=lambda text: self.nlu.understand(text, {}))
            core.agent = self._build_agent()

    def _build_platform(self, core_module: Any) -> Any:
        """Jobs, workflows, rules, the log and the rest of ``core/platform.py``.

        Args:
            core_module (Any): Hestia's core module, which gets the words for them.

        Returns:
            Any: A ``core.platform.Platform``, or None when it can't be built.
        """
        try:
            from core import telemetry
            from core.platform import Platform
            from modules.hecate.intent_registry import module_for_intent, risk_for, strip_module_prefix

            def call(intent: str, entities: dict, role: str) -> Optional[dict]:
                """Carry out an intent for the background.

                Args:
                    intent (str): What the request is about, such as ``chronos_set_reminder``.
                    entities (dict): Its details.
                    role (str): ``agent`` or ``job``.

                Returns:
                    Optional[dict]: The answer.
                """
                return self.orchestrator.call_module(module_for_intent(intent) or "core", strip_module_prefix(intent), entities, {"origin": role})
            p = Platform(self.config, understand=lambda t: self.nlu.understand(t, {}), call=call, risk=risk_for, tell=lambda text: bus.emit("speak", {"text": text[:2000]}))
            telemetry.setup(self.config.get("telemetry"))
            self.orchestrator.policy, self.orchestrator.ledger = p.policy, p.ledger
            aeolus = getattr(self.orchestrator, "_modules", {}).get("aeolus")
            if aeolus is not None:
                self.orchestrator._guest = lambda user: bool(user) and any(m["chat"] == user for m in aeolus.store.members().values())
                from core import request_origin
                request_origin.guest_check = self.orchestrator._guest
            if self.apollo is not None:
                from core.resources import idle
                from modules.apollo.care_skills import nudge
                p.minutely.append(lambda: nudge(self.apollo, idle=idle()))
            if self.hephaestus is not None:
                self.hephaestus._sandbox_weak = bool((self.config.get("sandbox") or {}).get("allow_weak"))
            from core.platform_web import helpers
            p.models.hosts = lambda: helpers(self.devices, (self.config.get("devices") or {}).get("compute"))
            p.agent = getattr(core_module, "agent", None)
            if p.agent is not None:
                p.agent.halted = lambda: p.policy.stopped
            if core_module is not None:
                core_module.platform = p
            self._attach_team(p, core_module)
            self._attach_studio(p)
            bus.on("*", lambda data=None: p.event(str(data["topic"])) if isinstance(data, dict) and data.get("topic") else None)
            p.start()
            return p
        except Exception:
            logger.exception("The background services aren't available.")
            return None

    def _attach_team(self, p: Any, core_module: Any) -> None:
        """Let Hecate lead the modules as one team (``team:`` in the config).

        Args:
            p (Any): The platform.
            core_module (Any): Hestia's core module, which gets the words for it.
        """
        cfg = self.config.get("team") or {}
        if not cfg.get("enabled", True) or core_module is None:
            return
        try:
            from core import creative
            from core.request_origin import request_user
            from modules.hecate import lesson
            from modules.hecate.conductor import Conductor
            from modules.hecate.intent_registry import module_for_intent, strip_module_prefix
            from modules.hecate.toolbox import Toolbox
            orch, agent = self.orchestrator, getattr(core_module, "agent", None)

            def call(intent: str, entities: dict) -> Optional[dict]:
                """Run one ability for the team. Whoever has access to only part of the house keeps these limits.

                Args:
                    intent (str): The ability.
                    entities (dict): Its details.

                Returns:
                    Optional[dict]: The module's response.
                """
                return orch.call_module(module_for_intent(intent) or "core", strip_module_prefix(intent), entities, {} if orch._guest(request_user()) else {"origin": "agent"})

            def lend(intent: str, text: str) -> str:
                """Run one of Hestia's calculators or public look-ups for a language model on the internet (``core/aide.py``).

                Args:
                    intent (str): The ability, one of ``aide.TOOLS``.
                    text (str): The request.

                Returns:
                    str: Its answer.
                """
                return str((call(intent, {"raw_query": text}) or {}).get("response") or "")

            from core import aide
            aide.run = lend
            self._open_to_apps(call, orch)
            if (prometheus := getattr(orch, "_modules", {}).get("prometheus")) is not None:
                aide.web = lambda q, since: prometheus.query_web_results({"q": q, "n": 5, "time": since}) or []

            def think(prompt: str, private: bool, want_json: bool) -> str:
                """Ask a language model: a free one on the internet when nothing in the prompt is yours, else the one on this computer.

                Args:
                    prompt (str): What the language model is asked.
                    private (bool): Whether it holds something about you.
                    want_json (bool): Whether JSON is wanted.

                Returns:
                    str: The reply; empty when none answers.
                """
                try:
                    if not private and self.config.get("creative", {}).get("cloud", True):
                        return creative.write(prompt, want_json=want_json, most=1500)[0]
                    return p.models.ask(prompt, fmt="json" if want_json else None, hard=True, private=True, timeout=float(cfg.get("think_seconds", 90)), options={"temperature": 0.2, "num_ctx": 8192})
                except (ValueError, RuntimeError):
                    return ""
            box = agent.toolbox if agent is not None else Toolbox(path="data/hecate/toolbox.json")
            c = Conductor(box, call, lambda text: self.nlu.understand(text, {}), think, lambda: orch.plans, p.book, config={"experience_file": "data/hecate/team.json", **cfg}, there=lambda name: name in orch._modules)
            c.halted, c.tell = (lambda: p.policy.stopped), (lambda text: bus.emit("speak", {"text": text[:1500]}))
            p.policy.on_stop(c.stop)
            orch.conductor = core_module.team_lead = c
            lesson.teacher = core_module.teacher = lesson.Teacher(c)
        except Exception:
            logger.warning("Hecate can't lead the team.", exc_info=True)

    def _open_to_apps(self, call: Any, orch: Any) -> None:
        """Let AI apps on this computer use Hestia over the Model Context Protocol (``mcp_server:`` in the config).

        Args:
            call (Any): Runs an ability under the rules for programs: its intent and details -> the response.
            orch (Any): The orchestrator.
        """
        from core.mcp import service as services
        cfg = self.config.get("mcp_server") or {}
        services.service = None
        if not cfg.get("enabled", True):
            return

        def route(text: str) -> Any:
            """What a request means, by the same steps as your own words.

            Args:
                text (str): The request.

            Returns:
                Any: The intent with its details and how sure it is, or None when it is only a guess.
            """
            got = self.nlu.understand(text) or {}
            return got if got.get("clarify") or got.get("confidence", 0) >= 0.6 else None
        prometheus = getattr(orch, "_modules", {}).get("prometheus")
        services.service = services.Service(run=call, web=None if prometheus is None else lambda q, since: prometheus.query_web_results({"q": q, "n": 6, "time": since}) or [], route=route, tell=lambda text: bus.emit("speak", {"text": text[:600]}), config=cfg,
                                            ways=lambda intent: self.nlu._known.of(intent) if self.nlu._known is not None else [])

    def _about_you(self) -> set:
        """Everything Hestia knows by heart that would give you away, so that it never goes to a language model on the internet.

        Returns:
            set: Names, contacts, devices and remembered facts. Any fault is raised, because then nothing may go out.
        """
        from core.cloud_gate import phrases
        from core.device_words import connected
        db, facts, k = self.mnemosyne.db, [], 0
        while rows := db.get_all_facts(limit=1000, offset=k):
            facts += [(str(r["key"]), str(r["value"])) for r in rows]
            k += len(rows)
            if len(rows) < 1000:
                break
        names = [str(p.get("name") or "") for p in self.mnemosyne._knowledge_store().people()]
        names += [d[0] for d in connected() if len(d[0]) > 4 and d[0].lower() not in ("laptop", "phone", "tablet", "desktop", "television", "computer")]
        contacts = (self.config.get("hermes") or {}).get("contacts") or {}
        return phrases(facts, [*names, *map(str, contacts), *(str(v) for v in contacts.values() if isinstance(v, str))])

    def _names_you_use(self) -> dict:
        """Names that the speech model on this computer should expect.

        Returns:
            dict: ``people`` (those you told her about, and contacts) and ``things`` (your devices).
        """
        from core.device_words import connected
        contacts = (self.config.get("hermes") or {}).get("contacts") or {}
        people = [str(p.get("name") or "") for p in self.mnemosyne._knowledge_store().people()]
        return {"people": [*people, *map(str, contacts)], "things": [str(d[0]) for d in connected()]}

    def _attach_studio(self, p: Any) -> None:
        """Give Orpheus's studio the queue for the background, and both writers the model on this computer for when no free one answers.

        Args:
            p (Any): The platform.
        """
        from core import cloud_gate, creative, hearing
        from core.ollama_client import generate
        cloud_gate.known, _ = self._about_you, cloud_gate.refresh()
        hearing.known = self._names_you_use
        creative.configure(self.config.get("creative"))
        o = self._ollama_cfg or {}
        creative.local = lambda prompt, want_json: generate(prompt, model=o.get("model", "mistral"), host=o.get("host", "127.0.0.1"), port=o.get("port", 11434), fmt="json" if want_json else None, timeout=300)
        orpheus = getattr(self.orchestrator, "_modules", {}).get("orpheus")
        if orpheus is not None:
            orpheus.studio.attach(p.jobs)

    def _build_devices(self) -> Any:
        """The hub for your phone, tablet, TV and other computers (``devices:`` in the config).

        Returns:
            Any: A ``core.devices.DeviceHub``, or None when it is switched off or can't be built.
        """
        cfg = self.config.get("devices") or {}
        if not cfg.get("enabled", True):
            return None
        try:
            from core import device_words
            from core.device_links import connect
            from core.devices import DeviceHub
            folder, push = str(cfg.get("data_dir") or "data/devices"), None
            if cfg.get("push", True):
                try:
                    from core.web_push import WebPush
                    push = WebPush(str(Path(folder) / "push.key"), contact=str(cfg.get("contact") or "mailto:hestia@localhost.invalid"))
                except Exception:
                    logger.warning("Notifications to other devices aren't available.", exc_info=True)
            hub = DeviceHub(folder, cfg, push)
            try:
                import psutil
                device_words.hub("laptop" if psutil.sensors_battery() else "desktop")
            except Exception:
                logger.debug("No battery information.", exc_info=True)      # "my laptop" then keeps meaning this computer
            connect(hub, memory=self.mnemosyne, apollo=self.apollo, iris=self.iris, chronos=self.chronos,
                    ask=lambda module, intent, entities: self.orchestrator.call_module(module, intent, entities, {"origin": "devices"}))
            wcfg = self.config.get("webui") or {}
            if cfg.get("address") or str(wcfg.get("host") or "127.0.0.1") not in ("127.0.0.1", "localhost", "::1"):
                from core.device_web import home_address
                hub.address = str(cfg.get("address") or f"http://{home_address()}:{int(wcfg.get('port') or 5000)}").rstrip("/")
            hub.tell = lambda text: bus.emit("speak", {"text": text[:900]})
            hub.quiet = lambda: bool(self.voice_state is not None and self.voice_state.dnd_active())
            aeolus = getattr(self.orchestrator, "_modules", {}).get("aeolus")
            if aeolus is not None:                          # people you gave some of the house to may not reach your devices
                hub.limited = lambda user: any(m["chat"] == user for m in aeolus.store.members().values())
            soteria = getattr(self.orchestrator, "_modules", {}).get("soteria")
            if soteria is not None:
                soteria.devices, hub.on_join = hub, soteria.joined
            tethys = getattr(self.orchestrator, "_modules", {}).get("tethys")
            if tethys is not None:
                tethys.devices = hub                        # working on the screens of your other devices
            demeter = getattr(self.orchestrator, "_modules", {}).get("demeter")
            if demeter is not None:
                demeter.devices = hub                       # recipes on the TV
            dionysus = getattr(self.orchestrator, "_modules", {}).get("dionysus")
            if dionysus is not None:
                dionysus.devices = hub                      # the party on the TV
            bus.on("speak", hub.on_speak)
            return hub
        except Exception:
            logger.exception("The device hub isn't available.")
            return None

    def _build_agent(self) -> Any:
        """The agent that works towards a goal with every module (``agent:`` in the config).

        Returns:
            Any: A ``core.agent.Agent``, or None when it is switched off or can't be built.
        """
        cfg = self.config.get("agent") or {}
        if not cfg.get("enabled", True):
            return None
        try:
            from core.agent import Agent
            from core.ollama_client import generate
            from modules.hecate.intent_registry import module_for_intent, strip_module_prefix
            from modules.hecate.toolbox import Toolbox
            ollama = self.config.get("ollama") or {}

            def think(prompt: str) -> Optional[str]:
                """Ask the local language model for one step.

                Args:
                    prompt (str): What the language model is asked.

                Returns:
                    Optional[str]: Its reply, or None when it can't be reached.
                """
                p = getattr(self, "platform", None)
                try:
                    if p is not None and not cfg.get("model") and (p.models.cfg or p.models.hosts()):       # several models or computers to choose from
                        return p.models.ask(prompt, fmt="json", hard=True, timeout=float(cfg.get("step_seconds", 90)), options={"temperature": 0.1, "num_ctx": int(cfg.get("num_ctx", 8192))})
                    return generate(prompt, model=cfg.get("model") or ollama.get("model", "mistral"), host=ollama.get("host", "127.0.0.1"), port=int(ollama.get("port", 11434)),
                                    fmt="json", timeout=float(cfg.get("step_seconds", 90)), options={"temperature": 0.1, "num_ctx": int(cfg.get("num_ctx", 8192))})
                except Exception:
                    logger.warning("The agent couldn't reach the language model.", exc_info=True)
                    return None

            def run(intent: str, entities: dict) -> Optional[dict]:
                """Run one read-only step through the orchestrator's circuit breakers.

                Args:
                    intent (str): Registry intent.
                    entities (dict): Its entities.

                Returns:
                    Optional[dict]: The module's response.
                """
                return self.orchestrator.call_module(module_for_intent(intent) or "core", strip_module_prefix(intent), entities, {"origin": "agent"})
            box = Toolbox(path=str(cfg.get("experience_file", "data/hecate/toolbox.json")), web=bool(cfg.get("web", False)))
            agent = Agent(think, lambda text: self.nlu.understand(text, {}), run, box, lambda: self.orchestrator.plans, box.risk,
                          max_steps=int(cfg.get("max_steps", 8)), max_seconds=float(cfg.get("max_seconds", 300)))
            agent.tell = lambda text: bus.emit("speak", {"text": text[:900]})
            return agent
        except Exception:
            logger.warning("The agent isn't available.", exc_info=True)
            return None

    def _init_event_bus(self) -> None:
        """
        Register all event-bus listeners.

        Listeners are registered with descriptive lambdas or named wrappers
        so that bus.listeners_for() returns meaningful names in diagnostics.
        """
        # Persist every interaction to memory
        mn = self.mnemosyne
        mn.summarise_when_quiet = True

        def _on_interaction(data: dict) -> None:
            """React to interaction.

            Args:
                data (dict): Input data.
            """
            try:
                mn.push(data["query"], data["response"], data["intent"])
            except Exception:
                logger.exception("interaction_logged handler failed.")

        bus.on("interaction_logged", _on_interaction)

        # TTS output (proactive notifications: reminders, nudges, the
        # morning brief...). Honours do-not-disturb: while it
        # is on, announcements are held and read out together afterwards.
        def _on_speak(data: dict) -> None:
            """React to speak.

            Args:
                data (dict): Input data.
            """
            try:
                text = data.get("text", "") or ""
                vs = self.voice_state
                urgent = data.get("priority") == "urgent" and bool(
                    (self.config.get("focus") or {}).get("allow_reminders", True))
                if vs.dnd_active() and not urgent:
                    vs.hold(text)
                    # Also kept in the inbox, so a long focus session doesn't end in a wall of speech.
                    try:
                        from core.inbox import get_store
                        get_store().hold(text, module=str(data.get("module") or ""))
                    except Exception:
                        logger.debug("could not store a held notification in the inbox", exc_info=True)
                    logger.info(
                        "Do-not-disturb: held a notification (%d waiting).",
                        vs.held_count(),
                    )
                    return
                # A timed DND that ran out since the last notification:
                # read what piled up first, in the same utterance (speak()
                # cancels earlier speech, so two calls would clip the digest).
                digest = self._held_notifications_digest()
                if digest:
                    text = f"{digest} {text}".strip()
                self._last_spoken = text
                voice = data.get("voice") or self._voice_profile_for_module(data.get("module"))
                self._speak(text, voice)
            except Exception:
                logger.exception("speak handler failed.")

        if self.role != "jobs":
            bus.on("speak", _on_speak)

        # Focus sessions are Artemis's; holding notifications is Hestia's. While a focus
        # session runs, do-not-disturb is on for its length (focus.hold_notifications: false
        # turns this off), and it goes off when the session ends, unless you turned it on yourself.
        focus_dnd = {"ours": False}

        def _on_focus_started(env: dict) -> None:
            """Turn do-not-disturb on for a focus session.

            Args:
                env (dict): The ``focus.started`` envelope.
            """
            try:
                if not bool((self.config.get("focus") or {}).get("hold_notifications", True)):
                    return
                if self.voice_state.dnd_active():
                    return                                   # already on: leave it as you set it
                minutes = float(((env or {}).get("payload") or {}).get("minutes") or 25)
                self.voice_state.set_dnd(True, minutes)
                focus_dnd["ours"] = True
            except Exception:
                logger.exception("focus.started handler failed.")

        def _on_focus_ended(env: dict) -> None:
            """Turn do-not-disturb off when the focus session that turned it on ends.

            Args:
                env (dict): The ``focus.ended`` envelope.
            """
            try:
                if focus_dnd["ours"]:
                    self.voice_state.set_dnd(False)
                    focus_dnd["ours"] = False
            except Exception:
                logger.exception("focus.ended handler failed.")

        bus.on("artemis.focus_started", _on_focus_started)
        bus.on("artemis.focus_ended", _on_focus_ended)

        # Morning brief
        bus.on(
            "morning_brief_requested",
            lambda _: self.process_text("give me my morning brief"),
        )

        # Summarisation trigger
        bus.on("mnemosyne_summarise", lambda _: mn.trigger_summarise())

        # Unrecognised HEARTBEAT.md task — surface it instead of letting it
        # silently vanish. This isn't an error (the task text may just be
        # awaiting a handler in heartbeat.py's _evaluate_task), so it's
        # logged at warning level rather than raised.
        def _on_heartbeat_unhandled_task(data: dict) -> None:
            """React to heartbeat unhandled task.

            Args:
                data (dict): Input data.
            """
            logger.warning(
                "Heartbeat: no handler for HEARTBEAT.md task %r — "
                "add a case to HestiaHeartbeat._evaluate_task().",
                data.get("task", ""),
            )

        bus.on("heartbeat_unhandled_task", _on_heartbeat_unhandled_task)

        logger.info("Event bus wired.")

    # ------------------------------------------------------------------
    # Voice helpers: per-module voices, local commands, do-not-disturb
    # ------------------------------------------------------------------

    def _speak(self, text: str, voice: Optional[str] = None) -> None:
        """tts.speak(), adding ``voice=`` only when a profile was chosen so
        the default call stays exactly ``speak(text)``.

        In split mode there is no speaker here: the jobs process hands
        the text to core as a ``speak`` notification (core applies
        do-not-disturb), and core queues it for the voice process.

        Args:
            text (str): The text to work on.
            voice (Optional[str]): Which voice speaks. Optional.
        """
        if self.role == "jobs":
            bus.emit("speak", {"text": text, "voice": voice} if voice else {"text": text})
            return
        if self.profile is not None and self.profile.speak_via_queue and self._queue is not None:
            self._queue.publish(SAY_TOPIC, {"text": text, "voice": voice})
            return
        if voice:
            self.tts.speak(text, voice=voice)
        else:
            self.tts.speak(text)

    def _voice_profile_for_module(self, module: Optional[str]) -> Optional[str]:
        """Voice profile configured for *module*, else the
        ``default`` mapping, else None (= the base voice). Configured via
        ``tts.voices`` (the profiles) and ``tts.voice_by_module`` (who uses
        which). A mapping that names a profile that doesn't exist is ignored
        rather than failing.

        Args:
            module (Optional[str]): Voice profile configured for *module*, else the ``default`` mapping, else
                None (= the base voice).

        Returns:
            Optional[str]: Voice profile configured for *module*, else the ``default`` mapping, else
                None (= the base voice).
        """
        tts_cfg = (getattr(self, "config", None) or {}).get("tts") or {}
        mapping = tts_cfg.get("voice_by_module") or {}
        if not mapping or not tts_cfg.get("voices"):
            return None
        profile = mapping.get(module) if module else None
        if not profile:
            profile = mapping.get("default")
        if not profile:
            return None
        has_voice = getattr(self.tts, "has_voice", None)
        if callable(has_voice) and not has_voice(profile):
            return None
        return profile

    def _voice_profile_for_intent(self, intent: Optional[str]) -> Optional[str]:
        """Resolve an NLU intent to its owning module, then to a voice.

        Args:
            intent (Optional[str]): Intent name.

        Returns:
            Optional[str]: An NLU intent to its owning module.
        """
        if not intent:
            return self._voice_profile_for_module(None)
        module = module_for_intent(intent) or next(
            (p.rstrip("_") for p in MODULE_PREFIXES if intent.startswith(p)), None
        )
        return self._voice_profile_for_module(module)

    def _held_notifications_digest(self) -> str:
        """Collect notifications held during do-not-disturb into one
        utterance ("" if DND is still on or nothing was held).

        Returns:
            str: The text.
        """
        vs = self.voice_state
        if vs.dnd_active():
            return ""
        held = vs.release_held()
        if not held:
            return ""
        n = len(held)
        try:
            from core.inbox import HELD, get_store
            store = get_store()
        except Exception:
            store = None
        # A few are read out; more than that waits in the inbox instead of a minute of uninterrupted speech.
        if n > 3 and store is not None:
            return (f"While notifications were muted, {n} came in. They're in your Hestia inbox; "
                    f"ask \"what needs my attention\" when you want them.")
        if store is not None:
            try:
                store.mark_module_seen(HELD)
            except Exception:
                logger.debug("could not mark held notifications as seen", exc_info=True)
        return (
            f"While notifications were muted, {n} came in. " + " ".join(held)
        )

    # ------------------------------------------------------------------
    # Telegram hooks. The bot owns the transport; these
    # give it the bits of Hestia it needs without it importing main.
    # ------------------------------------------------------------------

    def _build_alexa(self) -> Optional[Any]:
        """Open the address for your Echo, if ``alexa.enabled`` is set. Alexa is never needed for anything else.

        Returns:
            Optional[Any]: The skill; None when it couldn't be set up.
        """
        try:
            from core.alexa import AlexaSkill
            skill = AlexaSkill(self.config.get("alexa"), self.process_text, pending=self._has_pending_confirmation)
            skill.start()
            return skill
        except Exception:
            logger.exception("Alexa couldn't be set up.")
            return None

    def _classify_for_telegram(self, text: str) -> list[str]:
        """Every intent *text* could trigger, so a restricted chat's role can be
        enforced before anything runs. Mirrors process_text: the whole
        message and, for a compound query, each half are classified, and all of
        them must be allowed. Assistant-voice controls (do-not-disturb, "repeat
        that") run before NLU and act on the owner's machine, so they are
        reported as an unregistered intent and a restricted chat is refused.

        Args:
            text (str): The message.

        Returns:
            list[str]: Every intent *text* could trigger, so a restricted chat's role can be
                enforced before anything runs.
        """
        cleaned = _clean_input(text)
        if not cleaned:
            return []
        if parse_voice_command(cleaned) is not None:
            return ["voice_control"]
        context = self.mnemosyne.get_recent(_RECENT_CONTEXT_TURNS)
        candidates = [cleaned]
        segments = candidate_segments(cleaned)
        if len(segments) == 2:
            candidates.extend(segments)
        return [self.nlu.understand(c, context).get("intent", "chat") for c in candidates]

    def _has_pending_confirmation(self) -> bool:
        """True while the orchestrator is waiting on a yes/no (drives the
        Confirm/Cancel buttons and keeps confirmations with the chat that
        raised them).

        Returns:
            bool: True for yes, False for no.
        """
        return getattr(self.orchestrator, "_pending", None) is not None

    def _telegram_snooze(self, minutes: int) -> str:
        """Snooze button: snooze the most recently fired reminder, directly
        through Chronos rather than re-parsing "snooze for N minutes" with NLU.

        Args:
            minutes (int): Duration in minutes.

        Returns:
            str: The text.
        """
        result = self.chronos.handle(
            "snooze_reminder",
            {"duration": f"{minutes} minutes", "raw_query": f"snooze {minutes} minutes"},
            {},
        )
        return (result or {}).get("response") or "I couldn't snooze that reminder."

    def _telegram_inbox(self, name: str) -> Path:
        """A place for a file that arrived by Telegram.

        Args:
            name (str): Name to use.

        Returns:
            Path: A place for a file that arrived by Telegram.
        """
        path = Path(__file__).resolve().parent / "data" / "telegram_inbox" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _identify_photo(self, path: str, note: str = "") -> str:
        """A photo someone asked about ("what is this?", "calculate everything about this part"): Iris identifies
        it and, for a part, Hephaestus works it out. The photo is kept in data/iris/uploads so follow-ups
        ("it's 6 mm thick") can refer back to it.

        Args:
            path (str): Filesystem path to work on.
            note (str): Note text. Defaults to ``''``.

        Returns:
            str: A photo someone asked about ("what is this?", "calculate everything about this
                part"): Iris identifies it and, for a part, Hephaestus works it out.
        """
        if self.iris is None:
            return "Photo identification isn't available right now (Iris is off)."
        up = Path("data/iris/uploads")
        up.mkdir(parents=True, exist_ok=True)
        dest = up / f"{uuid.uuid4().hex}{Path(path).suffix.lower() or '.jpg'}"
        shutil.copyfile(path, dest)
        res = self.iris.handle("iris_identify", {"image_path": str(dest), "raw_query": note}, {"raw_query": note})
        return (res or {}).get("response") or "I couldn't make that photo out."

    def _telegram_ingest_photo(self, path: str, filename: str) -> str:
        """A photo (or image sent as a file) from Telegram → Iris. Each upload
        gets its own folder under data/telegram_inbox/ and Iris ingests just
        that folder, so nothing is added to the library folder Iris scans and
        the result describes this one file. Kept only if Iris stored it.

        Args:
            path (str): Filesystem path to work on.
            filename (str): Name of the file.

        Returns:
            str: A photo (or image sent as a file) from Telegram → Iris.
        """
        if self.iris is None:
            return "Photo filing isn't available right now (Iris is off)."
        folder = self._telegram_inbox("photos") / f"{int(time.time() * 1000)}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, folder / Path(filename).name)
        try:
            stats = self.iris.ingest(source_dir=str(folder)) or {}
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        if stats.get("ingested"):
            return "Saved to your photo library."
        shutil.rmtree(folder, ignore_errors=True)
        if stats.get("exceeds_quota"):
            return "Your photo library is over its storage quota, so I didn't add that."
        if stats.get("duplicates_skipped"):
            return "That photo is already in your library."
        return "I couldn't add that to your photo library."

    def _telegram_ingest_document(self, path: str, filename: str) -> str:
        """A PDF from Telegram → Athena's document index under a "Telegram" subject.

        Args:
            path (str): Filesystem path to work on.
            filename (str): Name of the file.

        Returns:
            str: A PDF from Telegram → Athena's document index under a "Telegram" subject.
        """
        if self.athena is None:
            return "Document filing isn't available right now (Athena is off)."
        from modules.athena.config import get_config as get_athena_config

        folder = Path(str(get_athena_config().data_dir)) / "Telegram"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / Path(filename).name
        shutil.copyfile(path, target)
        chunks, status = self.athena.rag.ingest_file({
            "full_path": str(target),
            "file_name": target.name,
            "subject": "Telegram",
            "module": "General",
            "relative_path": os.path.join("Telegram", target.name),
        })
        if status == "failed":
            return f"I couldn't read {target.name}."
        if status == "unchanged":
            return f"{target.name} is already in your documents."
        verb = "Updated" if status == "updated" else "Added"
        return f"{verb} {target.name} in your documents ({chunks} chunks). You can ask me about it now."

    def _try_local_command(self, cleaned: str, voice_turn: bool) -> Optional[str]:
        """Handle assistant-voice control phrases ("repeat that", "do not
        disturb", "I'm in a noisy room") before NLU. Returns the spoken
        reply, or None if *cleaned* is an ordinary query.

        Args:
            cleaned (str): Returns the spoken reply, or None if *cleaned* is an ordinary query.
            voice_turn (bool): Whether you spoke instead of typing.

        Returns:
            Optional[str]: The spoken reply, or None if *cleaned* is an ordinary query. None if
                ``cmd is None``.
        """
        cmd = parse_voice_command(cleaned)
        if cmd is None:
            return None

        logger.info("You: %s", cleaned)
        try:
            if voice_turn and cmd.name == REPEAT and not self._speaker_may_repeat():
                response = "I only repeat things for the owner."
            else:
                response = self._run_voice_command(cmd)
        except Exception:
            logger.exception("Voice command %r failed.", cmd.name)
            response = "Sorry, that didn't work."
        logger.info("Hestia: %s", response)

        try:
            if voice_turn:
                self._speak_with_barge_in(response)
            else:
                self._speak(response)
        except Exception:
            logger.exception("TTS failed.")

        if voice_turn:
            try:
                self.wake_detector.flush_audio_queue()
            except Exception:
                logger.debug("flush_audio_queue() failed; ignoring.")
        return response

    def _run_voice_command(self, cmd: VoiceCommand) -> str:
        """Carry out *cmd* and return the sentence to say back.

        Args:
            cmd (VoiceCommand): What you said, already recognised as a command to the voice itself.

        Returns:
            str: The text.
        """
        vs = self.voice_state

        if cmd.name == REPEAT:
            return self._last_spoken or "I haven't said anything yet."

        if cmd.name == DND_ON:
            vs.set_dnd(True, cmd.minutes)
            if cmd.unparsed:
                return (
                    f"I didn't understand '{cmd.unparsed}' as a length of time, "
                    "so do not disturb is on until you say resume notifications."
                )
            if cmd.minutes:
                return (
                    f"Do not disturb is on for {_format_minutes(cmd.minutes)}. "
                    "I'll hold reminders and nudges until then."
                )
            return (
                "Do not disturb is on. I'll hold reminders and nudges until "
                "you say resume notifications."
            )

        if cmd.name == DND_OFF:
            was_on = vs.dnd_active()
            vs.set_dnd(False)
            digest = self._held_notifications_digest()
            if digest:
                return f"Notifications are back on. {digest}"
            return "Notifications are back on." if was_on else "Notifications weren't muted."

        if cmd.name == DND_STATUS:
            if not vs.dnd_active():
                return "Do not disturb is off."
            held = vs.held_count()
            remaining = vs.dnd_remaining_minutes()
            until = (
                f" for another {_format_minutes(max(remaining, 1))}"
                if remaining is not None else ""
            )
            waiting = f" {held} notification{'s' if held != 1 else ''} waiting." if held else ""
            return f"Do not disturb is on{until}.{waiting}"

        if cmd.name == SET_SENSITIVITY:
            detector = getattr(self, "wake_detector", None)
            if detector is None:
                return (
                    "Wake word detection isn't running, so there's no "
                    "sensitivity to change."
                )
            applied = detector.set_sensitivity(cmd.level)
            return f"Wake word sensitivity set to {applied}."

        return ""

    # ------------------------------------------------------------------
    # Core query entry point
    # ------------------------------------------------------------------

    def process_text(self, text: str) -> str:
        """Accept a raw text query, route it through the pipeline, and return
        a plain-string response.

        Steps
        -----
        1. Sanitise and clean the input.
        2. Fetch recent context from memory.
        3. Run NLU.
        4. Dispatch via orchestrator.
        5. Post-process (unwrap JSON if the LLM leaked a dict).
        6. Speak the response and emit interaction event.

        Never raises; errors produce a safe fallback string.

        Args:
            text (str): The text to work on.

        Returns:
            str: The text.
        """
        self._trace_local.trace = None
        cleaned = _clean_input(text)
        if not cleaned:
            return ""

        early, cleaned = self._before(cleaned)
        if early is not None:
            return early

        # "repeat that" / "do not disturb" / "I'm in a noisy room": controls
        # for the voice pipeline itself, answered before NLU.
        local = self._try_local_command(cleaned, voice_turn=False)
        if local is not None:
            self._trace_local.trace = {
                "module": "core", "intent": "local_command", "confidence": 1.0,
                "source": "local_command",
                "reason": "A voice-control command, answered before language understanding.",
            }
            return local

        expanded = self._run_shortcut(cleaned, self.process_text)
        if expanded is not None:
            return expanded

        # One id per query, attached to a contextvar and stamped onto every
        # log record emitted while this query is in flight.
        new_request_id()
        logger.info("You: %s", cleaned)

        with Timer() as turn_timer:
            multi = self._try_multi_intent(cleaned)
            if multi is not None:
                response, nlu_result = multi
            else:
                try:
                    context = self.mnemosyne.get_recent(_RECENT_CONTEXT_TURNS)
                    nlu_result = self.nlu.understand(cleaned, context)
                except Exception:
                    logger.exception("NLU failed for input=%r.", cleaned[:80])
                    nlu_result = {"intent": "chat", "entities": {}, "response": ""}

                try:
                    response = self.orchestrator.dispatch(cleaned, nlu_result)
                except Exception:
                    logger.exception("Orchestrator dispatch failed.")
                    response = "I'm sorry, something went wrong."

        response = _postprocess(response)

        # Every classification + routing decision, one JSON line each
        #Best-effort: observability must never be the
        # reason a query fails. Skipped for a committed multi-intent split
        # — _try_multi_intent already logged one record per segment, which
        # is the accurate picture; a third combined record here would just
        # misattribute two different routing decisions to one module.
        trace = None
        if nlu_result.get("source") != "multi_intent":
            try:
                trace = self._log_routing(cleaned, nlu_result, turn_timer.ms)
            except Exception:
                logger.debug("Routing log failed; continuing.")
        else:
            trace = {
                "module": "multiple", "intent": "multi_intent",
                "confidence": nlu_result.get("confidence"), "source": "multi_intent",
                "reason": "Split into two separate requests, each routed on its own.",
                "latency_ms": round(turn_timer.ms, 1),
            }
        self._trace_local.trace = trace

        logger.info("Hestia: %s", response)

        self._last_spoken = response
        try:
            self._speak(response, self._voice_profile_for_intent(nlu_result.get("intent")))
        except Exception:
            logger.exception("TTS failed.")

        try:
            if self.wake_detector is not None:
                self.wake_detector.flush_audio_queue()
        except Exception:
            logger.debug("flush_audio_queue() failed; ignoring.")

        bus.emit_sync(
            "interaction_logged",
            {
                "query": cleaned,
                "response": response,
                "intent": nlu_result.get("intent", "chat"),
            },
        )

        return response

    def _before(self, cleaned: str) -> tuple[Optional[str], str]:
        """What is settled before a request is understood: what a guest may ask, and corrections of the last entry.

        Args:
            cleaned (str): The request.

        Returns:
            tuple[Optional[str], str]: A reply, or None and the request to go on with.
        """
        from core.policy import guest_may
        from core.request_origin import is_guest
        if is_guest():
            segments = candidate_segments(cleaned)
            intents = [str(self.nlu.understand(c, []).get("intent") or "chat") for c in [cleaned, *(segments if len(segments) == 2 else [])]]
            answering = self.orchestrator.is_pending_reply(cleaned)
            if parse_voice_command(cleaned) is not None or cleaned.startswith("/") or not (answering or guest_may(intents[0]) or len(intents) == 3 and all(guest_may(i) for i in intents[1:])):
                return "I can help you with the house you were given access to, the time, the weather and first aid. Everything else belongs to the owner.", cleaned
            return None, cleaned
        from core.undo import UNDO, correction
        fixed = correction(cleaned, UNDO.available())
        if fixed is None:
            return None, cleaned
        entry, again = fixed
        done = UNDO.undo(entry)
        if not done["ok"] or not again:
            return done["text"], cleaned
        remember_typed(again)
        return None, again

    def _run_shortcut(self, cleaned: str, run) -> Optional[str]:
        """'/name args' (or "run my standup shortcut") -> run the saved requests one after another (core/shortcuts.py).

        Args:
            cleaned (str): The request without the wake word.
            run: Answers a request.

        Returns:
            Optional[str]: The text. None if ``not text.lstrip().startswith('/')``.
        """
        m = re.match(r"^\s*(?:run|use|do|start)\s+(?:my\s+|the\s+)?(?:shortcut\s+/?([\w-]+)|/?([\w-]+)\s+shortcut)\b\s*(.*)$",
                     cleaned, re.I | re.S)
        text = f"/{m.group(1) or m.group(2)} {m.group(3)}".strip() if m else cleaned
        if not text.lstrip().startswith("/"):
            return None
        from core.shortcuts import Shortcuts
        store = Shortcuts(self.config.get("shortcuts_path", "data/shortcuts.json") if isinstance(self.config, dict) else "data/shortcuts.json")
        parts = store.expand(text)
        if parts is None:
            names = ", ".join("/" + n for n in sorted(store.all())) or "none yet"
            name = text.split()[0]
            return f"I don't have a {name} shortcut. Your shortcuts: {names}. Save one with \"save shortcut /name: what it should do\"."
        replies = []
        for p in parts[:6]:
            replies.append(run(p) or "")
        return "\n\n".join(r for r in replies if r)

    def process_text_stream(self, text: str):
        """``process_text`` as a stream of text chunks, for the web UI's live replies, its voice chat and
        Telegram. Plain chat streams token by token straight from the model (the same path the desktop voice loop
        uses); everything else (commands, modules, confirmations, compound requests) is answered exactly as
        process_text answers it and arrives as one chunk. Nothing is spoken on this machine's speakers: the caller
        decides how to present the reply. The turn is logged once, when the stream ends or is abandoned.

        Args:
            text (str): The text to work on.

        Yields:
            Each item in turn.
        """
        self._trace_local.trace = None
        cleaned = _clean_input(text)
        if not cleaned:
            return
        early, cleaned = self._before(cleaned)
        if early is not None:
            yield early
            return
        local = self._try_local_command(cleaned, voice_turn=False)
        if local is not None:
            yield local
            return
        expanded = self._run_shortcut(cleaned, self.process_text)
        if expanded is not None:
            yield expanded
            return
        new_request_id()
        logger.info("You: %s", cleaned)
        parts: list[str] = []
        nlu_result: dict = {"intent": "chat", "entities": {}, "response": ""}
        try:
            with Timer() as turn_timer:
                multi = self._try_multi_intent(cleaned)
                stream = None
                if multi is not None:
                    response, nlu_result = multi
                else:
                    try:
                        context = self.mnemosyne.get_recent(_RECENT_CONTEXT_TURNS)
                        nlu_result = self.nlu.understand(cleaned, context)
                    except Exception:
                        logger.exception("NLU failed for input=%r.", cleaned[:80])
                    try:
                        stream = self.orchestrator.try_stream_chat(cleaned, nlu_result)
                    except Exception:
                        logger.exception("try_stream_chat() failed; using dispatch().")
                        stream = None
                    response = None
                    if stream is None:
                        try:
                            response = self.orchestrator.dispatch(cleaned, nlu_result)
                        except Exception:
                            logger.exception("Orchestrator dispatch failed.")
                            response = "I'm sorry, something went wrong."
            if stream is not None:
                for chunk in stream:
                    if chunk:
                        parts.append(chunk)
                        yield chunk
            else:
                response = _postprocess(response)
                parts.append(response)
                yield response
        finally:
            reply = "".join(parts).strip()
            if reply:
                self._last_spoken = reply
                if nlu_result.get("source") != "multi_intent":
                    try:
                        self._trace_local.trace = self._log_routing(cleaned, nlu_result, turn_timer.ms)
                    except Exception:
                        logger.debug("Routing log failed; continuing.", exc_info=True)
                logger.info("Hestia: %s", reply)
                bus.emit_sync("interaction_logged", {"query": cleaned, "response": reply,
                                                      "intent": nlu_result.get("intent", "chat")})

    def last_trace(self) -> Optional[dict]:
        """How this thread's last turn was routed (set by process_text and process_text_stream).

        Returns:
            Optional[dict]: How this thread's last turn was routed (set by process_text and
                process_text_stream).
        """
        return getattr(self._trace_local, "trace", None)

    def process_text_traced(self, text: str) -> tuple[str, Optional[dict]]:
        """``process_text`` plus how the query was routed.

        Returns ``(response, trace)``. *trace* is the same record written to
        the routing log: module, intent, confidence, source, reason, latency
        and the tiers Hecate checked. It is None for an empty query. The web
        UI shows it under "Why this answer?".

        Args:
            text (str): The text to work on.

        Returns:
            tuple[str, Optional[dict]]: The values, in a fixed order: ``str``, ``Optional[dict]``.
        """
        response = self.process_text(text)
        return response, getattr(self._trace_local, "trace", None)

    # ------------------------------------------------------------------
    # Multi-intent queries
    # ------------------------------------------------------------------

    def _try_multi_intent(self, cleaned: str) -> Optional[tuple[str, dict]]:
        """Attempt to split *cleaned* into two independent requests and
        dispatch each separately — "log my workout and tell me the
        weather" should do both, not whichever one the NLU happened to
        pick for the whole sentence.

        Returns ``(combined_response, representative_nlu_result)`` if a
        split was committed to, or ``None`` to fall through to the normal
        single-query path in ``process_text``.

        A split is committed to only when BOTH candidate segments
        independently classify — via a real ``self.nlu.understand()``
        call each, not a guess from ``core.query_splitter``'s string
        heuristic alone — to two DIFFERENT, concrete (non-``chat``),
        REGISTERED intents. That's deliberately a much higher bar than
        "the text contains the word 'and'": a wrong split candidate costs
        one discarded NLU call, never a wrong action, because nothing is
        dispatched until both halves already look like two genuine,
        distinct requests. "log my workout and how I felt" (one request,
        two clauses) fails this bar — the second half has no concrete
        intent of its own — and falls through to single-query handling,
        same as before this feature existed.

        Args:
            cleaned (str): The request without the wake word.

        Returns:
            Optional[tuple[str, dict]]: The text to say, and the data behind it. None when there is
                nothing to give.
        """
        segments = candidate_segments(cleaned)
        if len(segments) != 2:
            return None
        from core import stance, urgent
        if stance.of(cleaned) or urgent.emergency(cleaned):              # the second half of "don't log it and don't tell her" has lost its "don't"
            return None
        # A whole request that belongs to one ability ("plan my week: gym 1 hour and report 2 hours") is never cut in two.
        try:
            from core.skills import classify as _skill
            if _skill(cleaned):
                return None
        except Exception:
            logger.debug("skill check failed", exc_info=True)
        # "Restart the print spooler service and clear the DNS cache" is one plan with one confirmation, and so is
        # "plan a trip to Paris and Rome" or "turn off the fan and close the curtains".
        for area in ("tethys", "charon", "aeolus"):
            try:
                if importlib.import_module(f"modules.{area}.route").classify(cleaned):
                    return None
            except Exception:
                logger.debug("%s request check failed", area, exc_info=True)

        # A request Hestia knows as a whole, and "log a meal: dal and rice", where the "and" stands in the content.
        known = getattr(self.nlu, "_from_examples", None)
        if callable(known) and isinstance(known(cleaned), dict):
            return None
        if re.match(r"[^:]{3,40}:\s", cleaned) and " and " in cleaned.split(":", 1)[1] and not asks_for_action(segments[1]):
            return None

        results: list[dict] = []
        for segment in segments:
            try:
                context = self.mnemosyne.get_recent(_RECENT_CONTEXT_TURNS)
                results.append(self.nlu.understand(segment, context))
            except Exception:
                logger.exception(
                    "Multi-intent candidate classification failed for "
                    "segment %r; falling back to single-query handling.",
                    segment[:80],
                )
                return None

        intents = [r.get("intent", "chat") for r in results]
        if "clarify_intent" in intents:
            # One half is "I don't understand": don't answer half a request and
            # tack a generic apology on; handle the sentence as a whole instead.
            return None
        if (
            intents[0] == "chat"
            or intents[1] == "chat"
            or intents[0] == intents[1]
            or module_for_intent(intents[0]) is None
            or module_for_intent(intents[1]) is None
        ):
            return None

        logger.info(
            "Multi-intent split: %r -> [%r (%s), %r (%s)]",
            cleaned[:80], segments[0][:40], intents[0], segments[1][:40], intents[1],
        )

        responses: list[str] = []
        for i, (segment, result) in enumerate(zip(segments, results)):
            # Intent chaining: "summarize this and add IT to
            # my reading list" — the second segment refers back to the
            # first segment's result rather than carrying its own
            # content. Detected purely from the second segment's own
            # text (see core/intent_chains.py); only applies from segment
            # 0 into segment 1, since a two-segment split has nowhere
            # else for a reference to point.
            if i == 1 and responses:
                chain_key = detect_chain_reference(segment, intents[1])
                if detect_summary_reference(segment):
                    # The NLU can't classify a bare "them"; it is always the
                    # previous step's output, so summarise that.
                    chain_key = "text"
                    result = dict(result)
                    result["intent"] = "metis_summarize_text"
                if chain_key is not None and (
                    not responses[0]
                    or responses[0].lower().startswith(("no relevant information", "something went wrong"))
                ):
                    responses.append("there was nothing from the first step to work with")
                    continue
                if chain_key is not None:
                    result = dict(result)
                    result["entities"] = apply_chain(
                        result.get("entities", {}), chain_key, responses[0]
                    )
                    logger.info(
                        "Chained segment 2 (%r) off segment 1's result via "
                        "entity %r.", intents[1], chain_key,
                    )

            try:
                raw = self.orchestrator.dispatch(segment, result)
            except Exception:
                logger.exception(
                    "Multi-intent dispatch failed for segment %r.", segment[:80]
                )
                raw = "something went wrong with that part"
            piece = _postprocess(raw).strip()
            # Each segment is logged individually here (its own accurate
            # module/reason/confidence) rather than once at the end for
            # the combined pair — see process_text's guard on
            # nlu_result["source"] == "multi_intent", which skips a
            # second, misattributing log entry for the pair as a whole.
            try:
                self._log_routing(segment, result, 0.0)
            except Exception:
                logger.debug("Routing log failed for multi-intent segment; continuing.")
            responses.append(piece)

        combined = " Also, ".join(
            r if r.rstrip().endswith((".", "!", "?")) else f"{r}."
            for r in responses if r
        )
        representative = {
            "intent": "multi_intent",
            "entities": {},
            "response": "",
            "confidence": min(
                float(r.get("confidence", 0.0) or 0.0) for r in results
            ),
            "source": "multi_intent",
        }
        return combined or "Done.", representative

    # ------------------------------------------------------------------
    # Hot reload
    # ------------------------------------------------------------------

    def _start_hot_reload_watchers(self) -> None:
        """
        Start the two file watchers described in core/hot_reload.py's
        module docstring: a full reload for the NLU prompt, and a
        detect-and-validate-only watcher for the main config.

        Best-effort like the rest of observability: a watcher that fails
        to start (e.g. the prompt file was deleted between startup and
        here) is logged and skipped, never fatal — hot reload is a
        development convenience, not something a query's correctness
        depends on.
        """
        self._hot_reload_watchers: list[FileWatcher] = []

        prompt_path = getattr(self.nlu, "_prompt_path", None)
        if prompt_path:
            try:
                watcher = FileWatcher(prompt_path, self.nlu.reload_prompt)
                watcher.start()
                self._hot_reload_watchers.append(watcher)
                logger.info("Watching %s for hot reload.", prompt_path)
            except Exception:
                logger.exception("Could not start prompt hot-reload watcher.")

        try:
            self._config_snapshot = dict(self.config)
            watcher = FileWatcher(self._config_path, self._on_config_file_changed)
            watcher.start()
            self._hot_reload_watchers.append(watcher)
            logger.info("Watching %s for changes.", self._config_path)
        except Exception:
            logger.exception("Could not start config change watcher.")

    def _on_config_file_changed(self) -> None:
        """
        Detect-and-report handler for `laptop_config.yaml`.

        Deliberately does NOT re-wire any subsystem — see
        core/hot_reload.py's module docstring for why most config keys
        can't be safely hot-applied. What this DOES do: re-validate the
        edited file exactly as startup would (so a typo is caught in
        seconds, not at the next restart), and log which top-level
        sections changed, so tuning a value and wondering "did that even
        take" has an immediate, honest answer — "no, and here's why" or
        "yes, but not until you restart".
        """
        try:
            with self._config_path.open("r", encoding="utf-8") as fh:
                new_config = yaml.safe_load(fh)
        except (OSError, yaml.YAMLError) as exc:
            logger.warning(
                "%s changed but could not be read: %s", self._config_path, exc
            )
            return

        if not isinstance(new_config, dict):
            logger.warning(
                "%s changed but is no longer a YAML mapping; ignoring.",
                self._config_path,
            )
            return

        report = validate_config(new_config)
        for warning in report.warnings:
            logger.warning("Config: %s", warning)
        if not report.ok:
            logger.error(
                "%s changed but is now invalid — the running process is "
                "UNAFFECTED (it keeps the config it started with), but a "
                "restart right now would fail:\n%s",
                self._config_path, report.format(),
            )
            return

        old_keys = set(self._config_snapshot)
        new_keys = set(new_config)
        changed = sorted(
            k for k in old_keys & new_keys
            if self._config_snapshot.get(k) != new_config.get(k)
        )
        added = sorted(new_keys - old_keys)
        removed = sorted(old_keys - new_keys)
        self._config_snapshot = dict(new_config)

        if not (changed or added or removed):
            return  # touched but not actually different (e.g. a re-save)

        parts = []
        if changed:
            parts.append(f"changed: {', '.join(changed)}")
        if added:
            parts.append(f"added: {', '.join(added)}")
        if removed:
            parts.append(f"removed: {', '.join(removed)}")
        logger.info(
            "%s changed and is valid (%s). Most settings take effect on "
            "the next restart — nothing was hot-applied.",
            self._config_path, "; ".join(parts),
        )

    def _stop_hot_reload_watchers(self) -> None:
        """Stop watching the config and other files."""
        for watcher in getattr(self, "_hot_reload_watchers", []):
            try:
                watcher.stop()
            except Exception:
                logger.debug("Hot-reload watcher stop() raised; ignoring.")

    # ------------------------------------------------------------------
    # Observability helpers
    # ------------------------------------------------------------------

    def _log_routing(self, query: str, nlu_result: dict, latency_ms: float) -> dict:
        """Record one classification + routing decision.

        Reads the module actually chosen from the orchestrator's
        last_decision rather than re-running Hecate, so the log reflects
        what really happened (including fallback tiers and the
        can_handle()-mismatch recovery path) instead of a second, possibly
        different, routing guess.

        Args:
            query (str): The user's query.
            nlu_result (dict): What was understood of the request.
            latency_ms (float): How long it took, in milliseconds.

        Returns:
            dict: A dictionary with the details.
        """
        decision = self.orchestrator.last_decision or {}
        return self.diagnostics.record_classification(
            query=query,
            intent=nlu_result.get("intent", "chat"),
            confidence=nlu_result.get("confidence", 0.0),
            module=decision.get("primary", "unknown"),
            reason=decision.get("reason", ""),
            latency_ms=latency_ms,
            source=nlu_result.get("source", "nlu"),
            checked=decision.get("checked"),
        )

    def resolve_only(self, text: str) -> dict:
        """Run the full routing pipeline WITHOUT executing the handler
        (this is what `--dry-run` calls).

        NLU classification and Hecate's decision both run for real, so the
        answer is the genuine routing decision, not a re-implementation of
        it. What is skipped is `handle()`: no side effects, nothing written
        to any module's database, no LLM generation, no TTS. The resolved
        intent is also NOT recorded to the routing log, since a dry run
        isn't a real interaction and would otherwise pollute the very
        dataset the log exists to build.

        Args:
            text (str): The text to work on.

        Returns:
            dict: A dictionary; the first of its keys are ``query``, ``request_id``, ``intent``,
                ``entities``, ``confidence``, ``nlu_source``, ``nlu_latency_ms``,
                ``registry_module``, ``primary`` and ``secondary``.
        """
        cleaned = _clean_input(text)
        if not cleaned:
            return {"error": "empty query"}

        new_request_id()
        with Timer() as timer:
            try:
                context = self.mnemosyne.get_recent(_RECENT_CONTEXT_TURNS)
                nlu_result = self.nlu.understand(cleaned, context)
            except Exception as exc:
                logger.exception("Dry run: NLU failed.")
                return {"error": f"NLU failed: {exc}"}

        intent = nlu_result.get("intent", "chat")
        active = list(self.orchestrator.registered_modules)
        try:
            decision = self.orchestrator._route(cleaned, nlu_result)
        except Exception as exc:  # pragma: no cover - _route never raises
            return {"error": f"routing failed: {exc}"}

        primary = decision.get("primary", "core")
        dispatch_intent = decision.get("intent") or strip_module_prefix(intent)
        target = self.orchestrator._modules.get(primary)
        can_handle = None
        if target is not None:
            try:
                can_handle = bool(target.can_handle(dispatch_intent))
            except Exception:
                can_handle = None

        return {
            "query": cleaned,
            "request_id": current_request_id(),
            "intent": intent,
            "entities": nlu_result.get("entities", {}),
            "confidence": float(nlu_result.get("confidence", 0.0) or 0.0),
            "nlu_source": nlu_result.get("source", "nlu"),
            "nlu_latency_ms": round(timer.ms, 1),
            "registry_module": module_for_intent(intent),
            "primary": primary,
            "secondary": decision.get("secondary", []),
            "reason": decision.get("reason", ""),
            "dispatch_intent": dispatch_intent,
            "primary_can_handle": can_handle,
            "synthesize": bool(decision.get("synthesize", False)),
            "active_modules": active,
            "executed": False,
        }

    @staticmethod
    def format_dry_run(result: dict) -> str:
        """Render resolve_only() output as an aligned, readable block.

        Args:
            result (dict): Result to inspect.

        Returns:
            str: The formatted dry run.
        """
        if "error" in result:
            return f"dry-run failed: {result['error']}"

        order = [
            ("query", "query"),
            ("request_id", "request id"),
            ("intent", "NLU intent"),
            ("confidence", "confidence"),
            ("nlu_source", "classified by"),
            ("nlu_latency_ms", "NLU latency (ms)"),
            ("entities", "entities"),
            ("registry_module", "registry says"),
            ("primary", "routed to"),
            ("dispatch_intent", "dispatched as"),
            ("primary_can_handle", "target can_handle"),
            ("secondary", "secondary"),
            ("synthesize", "synthesise"),
            ("reason", "Hecate reason"),
        ]
        width = max(len(label) for _, label in order)
        lines = ["", "--- dry run (no handler executed) ---"]
        for key, label in order:
            lines.append(f"  {label.rjust(width)} : {result.get(key)}")

        # A registry/routing disagreement is the single most useful thing
        # a dry run can surface, so call it out rather than leaving it to
        # be spotted by eye in the two adjacent lines above.
        registry_module = result.get("registry_module")
        if registry_module and registry_module != result.get("primary"):
            lines.append(
                f"  NOTE: registry maps this intent to {registry_module!r} but "
                f"Hecate chose {result.get('primary')!r} — check the tier in "
                f"'Hecate reason' above."
            )
        if result.get("primary_can_handle") is False:
            lines.append(
                "  NOTE: the target module's can_handle() rejects this intent, "
                "so a real run would fall back to another module (usually core "
                "chat)."
            )
        lines.append("-------------------------------------")
        return "\n".join(lines)

    def install_signal_handlers(self) -> None:
        """
        Shut down cleanly on SIGTERM/SIGINT.

        Without this, a `kill` (or a systemd stop, or the OS closing the
        process) skipped _shutdown() entirely: the barge-in listener kept
        the microphone open, the heartbeat thread was killed mid-write, and
        the event bus's executor never drained. Registering here rather
        than at import time keeps `import main` side-effect-free for the
        tests.

        Only installs when called from the main thread — Python only
        permits signal registration there, and Hestia is also imported by
        the web UI and test suite from worker threads.
        """
        if threading.current_thread() is not threading.main_thread():
            logger.debug("Not the main thread; skipping signal handlers.")
            return

        def _handle(signum, _frame) -> None:
            """Shut down in order when the computer or you end the program.

            Args:
                signum: The number of the signal.
                _frame: The interrupted code; not used.

            Raises:
                SystemExit: With the message "0".
            """
            name = signal.Signals(signum).name
            logger.info("Received %s — shutting down gracefully.", name)
            self._shutdown()
            raise SystemExit(0)

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handle)
            except (ValueError, OSError, AttributeError):
                # Not available on this platform (SIGTERM on some Windows
                # builds) — the finally: block in the run loops still runs.
                logger.debug("Could not install handler for %s.", sig)

    # ------------------------------------------------------------------
    # Voice-only query entry point (streaming + barge-in)
    # ------------------------------------------------------------------

    def process_voice_turn(self, text: str) -> str:
        """Voice-loop counterpart to process_text(): same NLU → dispatch →
        speak → log pipeline, but for the common "just chatting" case it
        streams the LLM's reply straight into TTS sentence-by-sentence
        (see HestiaOrchestrator.try_stream_chat) instead of waiting for
        the whole response, and lets the user interrupt Hestia mid-reply
        by talking over her (see core/barge_in.py).

        Only used by run_voice_loop() — process_text() remains the
        blocking, single-string-in-single-string-out entry point used by
        the web UI, Telegram bot, and heartbeat, none of which have
        anywhere to send partial output as it streams in.

        Never raises; errors produce a safe fallback string, same
        contract as process_text().

        Args:
            text (str): The text to work on.

        Returns:
            str: The text.
        """
        cleaned = _clean_input(text)
        if not cleaned:
            return ""

        local = self._try_local_command(cleaned, voice_turn=True)
        if local is not None:
            return local
        expanded = self._run_shortcut(cleaned, self.process_voice_turn)
        if expanded is not None:
            return expanded

        logger.info("You: %s", cleaned)
        self.voice_state.set_state(STATE_THINKING)
        ack = Ack(self.tts.interject, float(getattr(self.tts, "acknowledge", 0) or 0))

        speaker = self._speaker_identity if self.speaker_id is not None else None
        try:
            # A guest gets no memory context: it could carry the owner's private turns.
            context = [] if (speaker is not None and not speaker.is_owner) \
                else self.mnemosyne.get_recent(_RECENT_CONTEXT_TURNS)
            nlu_result = self.nlu.understand(cleaned, context)
        except Exception:
            logger.exception("NLU failed for input=%r.", cleaned[:80])
            nlu_result = {"intent": "chat", "entities": {}, "response": ""}

        if speaker is not None:
            refusal = self.speaker_id.refusal_for(speaker, nlu_result.get("intent") or "chat")
            if refusal:
                logger.info("Hestia: %s", refusal)
                self._answers(ack)
                self._speak_with_barge_in(refusal)
                try:
                    self.wake_detector.flush_audio_queue()
                except Exception:
                    logger.debug("flush_audio_queue() failed; ignoring.")
                return refusal

        voice = self._voice_profile_for_intent(nlu_result.get("intent"))

        stream = None
        try:
            stream = self.orchestrator.try_stream_chat(cleaned, nlu_result)
        except Exception:
            logger.exception(
                "try_stream_chat() failed for input=%r; falling back to "
                "blocking dispatch().", cleaned[:80],
            )
            stream = None

        if stream is not None:
            response = self._speak_streaming(self._calling_off(ack, stream), voice)
        else:
            try:
                response = self.orchestrator.dispatch(cleaned, nlu_result)
            except Exception:
                logger.exception("Orchestrator dispatch failed.")
                response = "I'm sorry, something went wrong."

            response = _postprocess(response)
            logger.info("Hestia: %s", response)
            self._answers(ack)
            self._speak_with_barge_in(response, voice)

        self._last_spoken = response

        try:
            self.wake_detector.flush_audio_queue()
        except Exception:
            logger.debug("flush_audio_queue() failed; ignoring.")

        bus.emit_sync(
            "interaction_logged",
            {
                "query": cleaned,
                "response": response,
                "intent": nlu_result.get("intent", "chat"),
            },
        )

        return response

    def _answers(self, ack: Ack) -> None:
        """The answer is there: call "On it" off, or let it finish.

        Args:
            ack (Ack): The one of this turn.
        """
        if ack.off():
            self.tts.wait_until_done()

    @staticmethod
    def _calling_off(ack: Ack, chunks: Any) -> Any:
        """Call "On it" off as soon as the first words arrive.

        Args:
            ack (Ack): The one of this turn.
            chunks (Any): The answer as it is written.

        Yields:
            Any: The same.
        """
        try:
            for c in chunks:
                if c:
                    ack.off()
                yield c
        finally:
            ack.off()

    def _speak_streaming(self, chunks, voice: Optional[str] = None) -> str:
        """Feed a generator of streamed text chunks into HestiaTTS.speak_stream
        while the barge-in listener is armed, and return the full
        concatenated response once playback finishes (or is cut short by
        an interruption).

        Args:
            chunks: Text chunks.
            voice (Optional[str]): Which voice speaks. Optional.

        Returns:
            str: The text.
        """
        parts: list[str] = []

        def _tap():
            """Keep a copy of the answer while it is being spoken.

            Yields:
                Each item in turn.
            """
            for chunk in chunks:
                parts.append(chunk)
                yield chunk

        if voice:
            self._with_barge_in(lambda: self.tts.speak_stream(_tap(), voice=voice))
        else:
            self._with_barge_in(lambda: self.tts.speak_stream(_tap()))

        response = "".join(parts).strip()
        if not response:
            response = "Done."
        logger.info("Hestia: %s", response)
        return response

    def _speak_with_barge_in(self, response: str, voice: Optional[str] = None) -> None:
        """Speak a single finished response with the barge-in listener
        armed, so even non-streamed replies can be interrupted.

        Args:
            response (str): Response to inspect.
            voice (Optional[str]): Which voice speaks. Optional.
        """
        self._with_barge_in(lambda: self._speak(response, voice))

    def _with_barge_in(self, speak_fn) -> None:
        """Run *speak_fn* (a zero-arg callable that queues something on
        self.tts) with the barge-in listener armed for its duration, then
        wait for playback to actually finish before disarming — arming
        only around a single turn, rather than for the whole voice loop,
        is what keeps this from ever conflicting with WakeWordDetector or
        HestiaSTT owning the microphone (see core/barge_in.py's
        docstring).

        Args:
            speak_fn: Speaks the answer.
        """
        vs = self.voice_state
        vs.set_state(STATE_SPEAKING)

        if not self._barge_in_enabled or self.barge_in is None:
            speak_fn()
            self.tts.wait_until_done()
            return

        self.barge_in.reset()
        self.barge_in.start(on_barge_in=self.tts.stop)
        vs.set_barge_in_armed(True)
        try:
            speak_fn()
            self.tts.wait_until_done()
        finally:
            vs.set_barge_in_armed(False)
            self.barge_in.stop()

    # ------------------------------------------------------------------
    # Run-loops
    # ------------------------------------------------------------------

    def run_voice_loop(self) -> None:
        """
        Alternate between wake-word detection and STT, feeding into
        ``process_voice_turn``.

        Normally each cycle starts by waiting for the wake word again.
        But if the user barged in — started talking over Hestia's reply
        before it finished — the next cycle skips straight back to
        listening instead: they're already mid-sentence, so making them
        say "Hestia" again first would be exactly the walkie-talkie
        feeling barge-in exists to avoid.

        When BargeInListener captured the user's follow-up itself (see
        core/barge_in.py — it keeps recording, on the same mic stream,
        from the moment it noticed the interruption), that recording is
        used directly instead of calling stt.listen_once() again: a
        second, freshly-opened microphone stream would only start
        capturing *after* the barge-in listener's stream had already
        closed, losing whatever the user said in that gap. Falling back
        to stt.listen_once() (skip_wake_word) only happens if barge-in
        fired but for some reason didn't end up with usable audio (e.g.
        it hit max_capture_seconds with nothing but noise).
        """
        if self.stt is not None and hasattr(self.stt, "load"):
            try:
                self.stt.load()
            except Exception as exc:
                self._voice_io_errors["stt"] = str(exc) or exc.__class__.__name__
                logger.warning("Speech-to-text unavailable: %s", self._voice_io_errors["stt"])
                self.stt = None
        if self.stt is None or self.wake_detector is None:
            missing = [k for k in ("stt", "wake_word") if k in self._voice_io_errors]
            detail = "; ".join(f"{k}: {self._voice_io_errors[k]}" for k in missing)
            try:
                self._voice_fallback_to_typing(
                    "Voice input isn't available" + (f" ({detail})" if detail else "")
                )
            finally:
                self._shutdown()
            return

        vs = self.voice_state
        logger.info("Voice loop started — listening for wake word.")
        failures = 0
        cfg = getattr(self, "config", None)
        conv_cfg = (cfg.get("conversation") or {}) if isinstance(cfg, dict) else {}
        follow_up_s = float(conv_cfg.get("follow_up_seconds", _FOLLOW_UP_SECONDS) or 0)
        try:
            skip_wake_word = False
            pending_audio = None
            follow_up = False
            while True:
                in_follow_up = False
                try:
                    if pending_audio is not None:
                        vs.set_state(STATE_THINKING)
                        text = self.stt.transcribe_audio(pending_audio)
                        pending_audio = None
                    elif skip_wake_word:
                        skip_wake_word = False
                        vs.set_state(STATE_LISTENING)
                        text = self.stt.listen_once(max_duration=_STT_MAX_DURATION)
                    elif follow_up:
                        # Conversation mode: she has just answered, so keep listening for a reply like a person
                        # would, without "Hestia" first. Silence ends the conversation quietly.
                        follow_up = False
                        in_follow_up = True
                        vs.set_state(STATE_LISTENING)
                        text = self.stt.listen_once(max_duration=_STT_MAX_DURATION, start_timeout=follow_up_s)
                    else:
                        vs.set_state(STATE_WAKE)
                        if not self.wake_detector.listen_for_wake_word(
                            timeout=_WAKE_WORD_TIMEOUT
                        ):
                            self._speak_held_notifications()
                            failures = 0
                            continue

                        vs.set_state(STATE_SPEAKING)
                        gpu.preload_soon((getattr(self, "config", None) or {}).get("ollama"))          # it leaves memory after some idle minutes
                        self.tts.speak("Yes?")
                        self.tts.wait_until_done()
                        vs.set_state(STATE_LISTENING)
                        text = self.stt.listen_once(max_duration=_STT_MAX_DURATION)
                    failures = 0
                except Exception as exc:
                    # Mic unplugged, PortAudio error, model crash... One bad
                    # cycle shouldn't end voice mode, but a mic that keeps
                    # failing means voice mode can't work: drop to typing
                    # instead of spinning.
                    failures += 1
                    logger.warning(
                        "Voice input error (%d/%d): %s",
                        failures, _MAX_VOICE_FAILURES, exc,
                    )
                    pending_audio = None
                    skip_wake_word = False
                    if failures >= _MAX_VOICE_FAILURES:
                        self._voice_fallback_to_typing(
                            f"The microphone keeps failing ({exc})"
                        )
                        break
                    time.sleep(0.5)
                    continue

                if not text or len(text.strip()) < _MIN_VOICE_INPUT_LEN:
                    if in_follow_up:
                        continue            # no follow-up: back to waiting for the wake word, silently
                    vs.set_state(STATE_SPEAKING)
                    self.tts.speak("I didn't catch that.")
                    self.tts.wait_until_done()
                    continue

                if in_follow_up and not self._meant_for_me(text):
                    logger.info("Heard, but not meant for me: %r", text[:80])
                    continue                # people talking in the room: back to waiting for the wake word

                if in_follow_up and _END_CONVERSATION_RE.match(text.strip()) and not self._has_pending_confirmation():
                    continue                # "thanks, that's all": the conversation is over

                if text.lower().strip() in _EXIT_WORDS:
                    vs.set_state(STATE_SPEAKING)
                    self.tts.speak("Goodbye.")
                    self.tts.wait_until_done()
                    break

                self._identify_speaker()
                try:
                    self.process_voice_turn(text)
                finally:
                    self._speaker_identity = None

                if self._barge_in_enabled and self.barge_in.consume_triggered():
                    captured = self.barge_in.consume_captured_audio()
                    if captured is not None and len(captured) > 0:
                        pending_audio = captured
                    else:
                        skip_wake_word = True
                elif follow_up_s > 0:
                    follow_up = True

        except KeyboardInterrupt:
            logger.info("Voice loop interrupted by user.")
        finally:
            vs.set_state(STATE_INACTIVE)
            self._shutdown()

    def _meant_for_me(self, text: str) -> bool:
        """Whether something heard after an answer, without "Hestia" first, was said to her.

        Args:
            text (str): What was heard.

        Returns:
            bool: True for a request, an answer to her question or a goodbye.
        """
        from core.everyday import certain, meant
        t = text.strip()
        if self._has_pending_confirmation() or str(getattr(self, "_last_spoken", "") or "").rstrip().endswith("?"):
            return True
        if _END_CONVERSATION_RE.match(t) or t.lower() in _EXIT_WORDS or meant(t) or certain(t) is not None:
            return True
        try:
            return bool(self.nlu._knows(t))
        except Exception:
            logger.debug("Could not tell whether that was a known request.", exc_info=True)
            return False

    def _identify_speaker(self) -> None:
        """Work out who just spoke. Does nothing unless
        ``speaker_id.enabled``. Missing or unusable audio means guest.
        """
        self._speaker_identity = None
        gate = self.speaker_id
        if gate is None:
            return
        audio = None
        try:
            audio = self.stt.take_last_audio()
        except Exception:
            logger.debug("STT gave no audio for speaker identification.")
        if audio is None:
            ident = speaker_id_mod.Identity(None, speaker_id_mod.GUEST, "no audio captured")
        else:
            ident = gate.identify(audio, getattr(self.stt, "samplerate", speaker_id_mod.SAMPLE_RATE))
        self._speaker_identity = ident
        logger.info("Speaker: %s (%s)%s", ident.name or "guest", ident.reason,
                    "" if ident.distance is None else f" distance={ident.distance:.2f}")

    def _speaker_may_repeat(self) -> bool:
        """Whether the present speaker may have the last answer repeated.

        Returns:
            bool: True if the present speaker may have the last answer repeated, otherwise False.
        """
        if self.speaker_id is None or self._speaker_identity is None:
            return True
        return self.speaker_id.may_repeat(self._speaker_identity)

    def _speak_held_notifications(self) -> None:
        """Read out notifications held during a do-not-disturb that has since
        run out (a timed DND ends silently, so the voice loop checks for
        leftovers each idle cycle).
        """
        try:
            digest = self._held_notifications_digest()
            if digest:
                self._last_spoken = digest
                self.tts.speak(digest)
                self.tts.wait_until_done()
        except Exception:
            logger.exception("Could not read held notifications.")

    def _voice_fallback_to_typing(self, reason: str) -> None:
        """Voice mode can't run: say so and carry on with typed input.
        Replies are still spoken if a speech engine works.

        Args:
            reason (str): Why speaking isn't possible.
        """
        self.voice_state.set_state(STATE_TYPED, detail=reason)
        logger.warning("%s — falling back to typed input.", reason)
        print(
            f"\n[voice] {reason}.\n"
            "[voice] Continuing with typed input; type 'exit' to quit.\n",
            file=sys.stderr,
        )
        while True:
            try:
                user_input = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input:
                continue
            if user_input.lower() in _EXIT_WORDS:
                break
            self.process_text(user_input)

    def run_headless(self) -> None:
        """Run without a terminal or microphone (the core and jobs roles):
        stay alive until SIGTERM/SIGINT, which ``install_signal_handlers`` turns
        into a clean shutdown.
        """
        logger.info("Running headless as the %s process; waiting for work.", self.role)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            logger.info("Headless run interrupted.")
        finally:
            self._shutdown()

    def run_cli_loop(self) -> None:
        """Accept text queries from stdin."""
        logger.info("CLI loop started. Type 'exit' to quit.")
        try:
            while True:
                try:
                    user_input = input("> ").strip()
                except EOFError:
                    break
                if not user_input:
                    continue
                if user_input.lower() in _EXIT_WORDS:
                    break
                self.process_text(user_input)
        except KeyboardInterrupt:
            logger.info("CLI loop interrupted by user.")
        finally:
            self._shutdown()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self) -> None:
        """Gracefully stop background services."""
        try:
            new_request_id()  # don't log shutdown under the last request's id
        except Exception:
            logging.getLogger(__name__).debug("ignored error in _shutdown", exc_info=True)
        logger.info("Shutting down Hestia…")
        try:
            self._stop_hot_reload_watchers()
        except Exception:
            logger.debug("_stop_hot_reload_watchers() raised; ignoring.")

        try:
            # force=True: a mid-capture barge-in listener would otherwise
            # wait for its own natural end-of-utterance (up to
            # max_capture_seconds) before stop() returns — fine during
            # normal turn-taking, but shutdown (e.g. Ctrl-C) should never
            # be held up by that.
            if self.barge_in is not None:
                self.barge_in.stop(force=True)
        except Exception:
            logger.debug("barge_in.stop() raised; ignoring.")

        try:
            self.heartbeat.stop()
        except Exception:
            logger.debug("heartbeat.stop() raised; ignoring.")
        if getattr(self, "platform", None) is not None:
            self.platform.stop()

        for part in (getattr(self, "_query_server", None), getattr(self, "_bridge", None), (getattr(getattr(self, "orchestrator", None), "_modules", None) or {}).get("soteria")):
            try:
                if part is not None:
                    part.stop()
            except Exception:
                logger.debug("%r.stop() raised; ignoring.", part)

        # Close the browsers (and the monitor worker thread) so no Chromium
        # process outlives Hestia.
        try:
            prometheus = getattr(self, "prometheus", None)
            if prometheus is not None and callable(getattr(prometheus, "close", None)):
                prometheus.close()
        except Exception:
            logger.debug("prometheus.close() raised; ignoring.")
        try:
            browser_agent = getattr(self, "browser_agent", None)
            if browser_agent is not None:
                browser_agent.close()
        except Exception:
            logger.debug("browser_agent.close() raised; ignoring.")

        try:
            stop_sched = getattr(self.chronos, "stop_scheduler", None)
            if callable(stop_sched):
                stop_sched()
        except Exception:
            logger.debug("chronos.stop_scheduler() raised; ignoring.")

        try:
            bus.shutdown()  # graceful executor shutdown
        except Exception:
            logger.debug("bus.shutdown() raised; ignoring.")

        try:
            bus.clear()
        except Exception:
            logger.debug("bus.clear() raised; ignoring.")

        logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

def _load_config(path: Path) -> dict[str, Any]:
    """Load and return the YAML configuration file.

    Args:
        path (Path): Filesystem path to work on.

    Returns:
        dict[str, Any]: What was collected, with ``str`` keys.

    Raises:
        ValueError: If ``not isinstance(cfg, dict)``.
        FileNotFoundError: If ``not path.exists()``.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. "
            "Copy config/laptop_config.example.yaml and edit it."
        )
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration file {path} must be a YAML mapping.")

    # Fail fast with every problem named at once. Without
    # this, a wrong type or a missing required key surfaced much later,
    # deep inside whichever module happened to read it first, in a form
    # that never mentioned the config key responsible. Warnings (unknown
    # top-level sections — usually typos) are logged, not fatal.
    report = validate_or_raise(cfg, source=str(path))
    for warning in report.warnings:
        logger.warning("Config: %s", warning)
    return cfg


def _not_started(who: str, exc: Exception) -> str:
    """Why a module isn't there, for the reply to a request it would have answered.

    Args:
        who (str): The module and what it does.
        exc (Exception): What went wrong while it started.

    Returns:
        str: The sentence.
    """
    how = "In Hestia's folder, with its environment active, run: pip install -r requirements.txt. Then restart me." \
        if isinstance(exc, ImportError) else "The log of the start has the details."
    return f"{who}, didn't start, so I can't answer that ({type(exc).__name__}: {str(exc)[:160]}). {how}"


def _clean_input(text: str) -> str:
    """Sanitise raw user input.

    - Strip surrounding whitespace.
    - Lower-case.
    - Remove common speech fillers (uh, um, you know).
    - Remove courtesies ("hey Hestia, could you please"), see core/politeness.py.

    Args:
        text (str): The text to work on.

    Returns:
        str: The cleaned input.
    """
    stripped = text.strip()
    remember_typed(stripped)                                # some modules need the capitals (core/request_origin.py)
    if not stripped:
        return ""
    if stripped.isascii() or len(stripped) < 300:
        from core.hinglish import english
        said = english(bare(stripped))
        if said != bare(stripped):
            remember_typed(said)
            stripped = said
    lowered = stripped.lower()
    return bare(_FILLER_RE.sub("", lowered))


def _postprocess(response: str) -> str:
    """Unwrap a JSON-encoded response string if the LLM leaked a dict.

    Returns the original string unchanged when it is not valid JSON or
    when the parsed object does not contain a ``response`` key.

    Args:
        response (str): Returns the original string unchanged when it is not valid JSON or when the parsed
            object does not contain a ``response`` key.

    Returns:
        str: The original string unchanged when it is not valid JSON or when the parsed object does
            not contain a ``response`` key.
    """
    if not response:
        return "Done."

    stripped = response.strip()
    if not stripped.startswith("{"):
        return stripped

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and "response" in parsed:
            return str(parsed["response"])
    except (json.JSONDecodeError, ValueError):
        pass

    return stripped


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments.

    Takes `argv` so the parser itself is unit-testable without
    monkeypatching sys.argv (tests/test_main_cli.py).

    Args:
        argv (list[str] | None): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        argparse.Namespace: The parsed args.
    """
    parser = argparse.ArgumentParser(
        description="Hestia personal AI assistant",
        epilog=(
            "Examples:\n"
            "  python main.py                              # interactive CLI\n"
            "  python main.py --voice                      # wake word + STT\n"
            '  python main.py --dry-run "log my sleep"     # show routing, run nothing\n'
            "  python main.py --check-config               # validate config and exit\n"
            "  python main.py --calibrate-mic              # tune barge-in / VAD for this mic\n"
            "  python main.py --headed                     # watch the browser automation work\n"
            "  python main.py --try prompts.txt            # ask every request in a file\n"
            "  python main.py --quiet                      # warnings only\n"
            "  python main.py --verbose                    # full debug trace\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=str(_DEFAULT_CONFIG),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Run in voice mode (wake word + STT).",
    )
    # Nargs="+" so the query needn't be quoted, though quoting
    # is still clearer for anything containing shell metacharacters.
    parser.add_argument(
        "--dry-run",
        nargs="+",
        metavar="QUERY",
        help=(
            "Classify and route QUERY, print the resolved routing decision, "
            "and exit without executing the handler (no side effects)."
        ),
    )
    # Useful in CI and after editing the YAML by hand.
    parser.add_argument(
        "--check-config",
        action="store_true",
        help=(
            "Validate the configuration file and exit. Exit code 0 if valid, "
            "1 if not. Does not start any subsystem."
        ),
    )
    parser.add_argument(
        "--enroll-voice",
        metavar="NAME",
        help="Record a few phrases and store a voiceprint for NAME (numbers only, no "
             "audio), then exit. See speaker_id: in the config.",
    )
    parser.add_argument(
        "--forget-voice",
        metavar="NAME",
        help="Delete the stored voiceprint for NAME, then exit.",
    )
    parser.add_argument(
        "--calibrate-mic",
        action="store_true",
        help=(
            "Measure this microphone/speaker pair (quiet room, your voice, "
            "Hestia's own echo) and save recommended barge-in / VAD / "
            "wake-word settings to data/mic_calibration.json, then exit."
        ),
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help=(
            "Show the browser window (and slow it slightly) so you can watch "
            "what browser automation is doing. Page monitors stay headless."
        ),
    )
    # Process roles.
    parser.add_argument(
        "--headless",
        action="store_true",
        help=(
            "Run everything without the terminal and without listening for the wake word, for a "
            "computer that serves your other devices (scripts/always_on.py starts it like this)."
        ),
    )
    parser.add_argument(
        "--role",
        choices=["all", "core", "voice", "jobs", "supervisor"],
        default="all",
        help=(
            "Which process to run. 'all' (default) is the original single "
            "process. 'supervisor' starts and restarts core + jobs + voice; "
            "the others run one part on its own (see core/process_split.py)."
        ),
    )
    # The trained intent classifier.
    parser.add_argument(
        "--train-classifier",
        action="store_true",
        help=(
            "Train the intent classifier from the prompt examples, aliases, "
            "your labels and confident log lines, score it on the held-out "
            "golden prompts, save it, and exit."
        ),
    )
    parser.add_argument(
        "--label",
        nargs=2,
        metavar=("QUERY", "INTENT"),
        help="Record that QUERY should be classified as INTENT (used by --train-classifier), then exit.",
    )
    # Shadow mode.
    parser.add_argument(
        "--shadow-report",
        action="store_true",
        help="Print how each shadow-mode candidate handler compares with the current one, then exit.",
    )
    parser.add_argument(
        "--try",
        dest="try_file",
        metavar="FILE",
        help=(
            "Ask every request in FILE (one a line), write the answers to hestia_answers.txt, and exit. "
            "A run that was stopped goes on where it was."
        ),
    )
    parser.add_argument(
        "--again",
        action="store_true",
        help="With --try: start from the beginning.",
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Debug-level logging, including Hecate's routing traces.",
    )
    verbosity.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Warnings and errors only — the sane default for daily use.",
    )
    return parser.parse_args(argv)


def _verbosity_from_args(args: argparse.Namespace) -> str:
    """Map the mutually exclusive --verbose/--quiet flags onto a level name.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        str: The text.
    """
    if getattr(args, "verbose", False):
        return "verbose"
    if getattr(args, "quiet", False):
        return "quiet"
    return "normal"


def _run_check_config(path: str) -> int:
    """Implement --check-config: validate and report, without booting Hestia.

    Deliberately does NOT use validate_or_raise: the point here is to show
    the user every problem at once in a readable form, not to raise on the
    first one.

    Args:
        path (str): Filesystem path to work on.

    Returns:
        int: The exit code: 0 when all went well.
    """
    config_path = Path(path)
    if not config_path.exists():
        print(f"Config file not found: {config_path}", file=sys.stderr)
        return 1
    try:
        with config_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        print(f"{config_path} is not valid YAML:\n{exc}", file=sys.stderr)
        return 1

    report = validate_config(cfg)
    print(f"{config_path}:")
    print(report.format())
    registry = registry_info()
    print(
        f"Intent registry v{registry['version']} "
        f"({registry['intent_count']} intents across "
        f"{registry['module_count']} modules, "
        f"fingerprint {registry['fingerprint']})."
    )
    return 0 if report.ok else 1


def _run_enroll_voice(path: str, name: str) -> int:
    """``--enroll-voice``: record a few phrases and store a voiceprint.

    Args:
        path (str): Filesystem path to work on.
        name (str): Name to use.

    Returns:
        int: The exit code: 0 when all went well.
    """
    cfg = {}
    config_path = Path(path)
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            cfg = (yaml.safe_load(fh) or {}).get("speaker_id") or {}
    store = speaker_id_mod.ProfileStore(cfg.get("profiles_path", speaker_id_mod.DEFAULT_PATH))
    try:
        profile = speaker_id_mod.enroll_interactive(store, name)
    except (KeyboardInterrupt, EOFError):
        print("\nEnrolment cancelled; nothing was saved.")
        return 1
    except Exception as exc:
        print(f"Enrolment failed: {exc}", file=sys.stderr)
        return 1
    return 0 if profile else 1


def _run_forget_voice(path: str, name: str) -> int:
    """``--forget-voice``: delete a stored voiceprint.

    Args:
        path (str): Filesystem path to work on.
        name (str): Name to use.

    Returns:
        int: The exit code: 0 when all went well.
    """
    cfg = {}
    config_path = Path(path)
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            cfg = (yaml.safe_load(fh) or {}).get("speaker_id") or {}
    store = speaker_id_mod.ProfileStore(cfg.get("profiles_path", speaker_id_mod.DEFAULT_PATH))
    if store.remove(name):
        print(f"Deleted the voiceprint for '{name}'.")
        return 0
    print(f"No voiceprint named '{name}'.")
    return 1


def _run_calibrate_mic(path: str) -> int:
    """Implement --calibrate-mic. Does not boot Hestia: it needs only the
    microphone and, if one can be started, the configured TTS engine (for the
    echo measurement).

    Args:
        path (str): Filesystem path to work on.

    Returns:
        int: The exit code: 0 when all went well.
    """
    tts = None
    config_path = Path(path)
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            tts_cfg = cfg.get("tts") or {}
            tts = HestiaTTS(
                engine=tts_cfg.get("engine", "pyttsx3"),
                rate=tts_cfg.get("rate", 175),
                volume=tts_cfg.get("volume", 1.0),
                piper_model_path=tts_cfg.get("piper_model_path"),
            )
        except Exception as exc:
            print(f"(Echo test skipped — TTS unavailable: {exc})", file=sys.stderr)
            tts = None
    try:
        result = run_calibration(tts=tts)
    except (KeyboardInterrupt, EOFError):
        print("\nCalibration cancelled.")
        return 1
    except Exception as exc:
        print(f"Calibration failed: {exc}", file=sys.stderr)
        return 1
    print()
    print(format_report(result))
    saved = save_calibration(result)
    print(f"\nSaved to {saved}. Hestia uses it automatically for any setting "
          "your config doesn't pin.")
    return 0


def _run_train_classifier(path: str) -> int:
    """``--train-classifier``: train, score on the held-out golden prompts, save.

    Args:
        path (str): Filesystem path to work on.

    Returns:
        int: The exit code: 0 when all went well.
    """
    from core.classifier_data import evaluate_on_golden
    from modules.hecate.intent_registry import ALL_INTENTS
    try:
        cfg = _load_config(Path(path))
    except Exception as exc:
        print(f"Could not read config: {exc}", file=sys.stderr)
        return 1
    ccfg = cfg.get("classifier") or {}
    kwargs = HestiaBuilder._classifier_kwargs(ccfg, "assist")
    if kwargs["backend"] == "transformer":
        print("classifier.backend is 'transformer': that model is made by "
              "scripts/finetune_classifier.py, not by --train-classifier.", file=sys.stderr)
        return 1
    svc = ClassifierService(valid_intents=ALL_INTENTS, **kwargs)
    print(f"Backend: {kwargs['backend']}"
          f"{' + augmentation' if ccfg.get('augment') else ''}")
    result = svc.train()
    if not result.get("ok"):
        print(f"Training failed: {result.get('error')}", file=sys.stderr)
        return 1
    st = result["stats"]
    print(f"Trained on {st.examples} examples across {st.classes} intents "
          f"in {st.seconds:.1f}s; sources: {dict(st.sources)}")
    if st.calibration:
        c = st.calibration
        print(f"Calibrated on cross-validation: answer when probability >= {c.get('min_prob')} and "
              f"margin >= {c.get('min_margin')} (target precision {c.get('target_precision'):.0%}, "
              f"{'met' if c.get('met_target') else 'NOT met'})")
    print(f"Saved to {svc.model_path}")
    ev = evaluate_on_golden(svc)
    print(f"Held-out golden prompts: answered {ev['answered']}/{ev['cases']} "
          f"({ev['coverage']:.0%}), right {ev['right']}/{ev['answered']} "
          f"({ev['precision']:.0%} of the ones it answered)")
    for w in ev["wrong"][:10]:
        print(f"  wrong: {w['prompt']!r} expected {w['expected']!r}, got {w['got']!r}")
    print("It declines the rest, which then follow the normal routing tiers.")
    return 0


def _run_label(query: str, intent: str) -> int:
    """Record the right intent for a sentence, from the command line.

    Args:
        query (str): The user's query.
        intent (str): Intent name.

    Returns:
        int: The exit code: 0 when all went well.
    """
    from core.classifier_data import add_label
    if add_label(query, intent):
        print(f"Recorded: {query!r} -> {intent}. Run --train-classifier to use it.")
        return 0
    print(f"{intent!r} is not a registered intent (or the query is empty); nothing recorded.",
          file=sys.stderr)
    return 1


def _run_shadow_report(path: str) -> int:
    """Print how the compared answers did.

    Args:
        path (str): Filesystem path to work on.

    Returns:
        int: The exit code: 0 when all went well.
    """
    try:
        cfg = _load_config(Path(path))
    except Exception as exc:
        print(f"Could not read config: {exc}", file=sys.stderr)
        return 1
    rules = ShadowRules.from_config(cfg.get("shadow"))
    print(ShadowRecorder(rules).summary())
    return 0


def _run_voice_role(path: str) -> int:
    """``--role voice``: just the microphone/speaker side (core/process_split.py).

    Args:
        path (str): Filesystem path to work on.

    Returns:
        int: The exit code: 0 when all went well.
    """
    try:
        cfg = _load_config(Path(path))
    except Exception as exc:
        print(f"Could not read config: {exc}", file=sys.stderr)
        return 1
    builder = HestiaBuilder(cfg)
    stt, tts, wake, barge = builder.build_io()
    queue = EventQueue(queue_path(cfg), origin="voice")
    frontend = VoiceFrontend(stt, tts, wake, barge, queue)

    def _term(signum, _frame):
        """End the voice process.

        Args:
            signum: The number of the signal.
            _frame: The interrupted code; not used.

        Raises:
            SystemExit: With the message "0".
        """
        frontend.stop()
        raise SystemExit(0)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _term)
        except (ValueError, OSError, AttributeError):
            pass
    try:
        frontend.run()
    except RuntimeError as exc:
        print(f"Voice process cannot run: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_supervisor(args: argparse.Namespace) -> int:
    """Start voice and thinking as separate processes and look after both.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        int: The exit code: 0 when all went well.
    """
    try:
        cfg = _load_config(Path(args.config))
    except Exception as exc:
        print(f"Could not read config: {exc}", file=sys.stderr)
        return 1
    roles = (cfg.get("processes") or {}).get("roles") or ["core", "jobs", "voice"]
    base = [sys.executable, str(Path(__file__).resolve()), "--config", args.config]
    if getattr(args, "verbose", False):
        base.append("--verbose")
    elif getattr(args, "quiet", False):
        base.append("--quiet")
    sup = Supervisor(roles=roles, base_command=base)
    logger.info("Supervisor starting roles: %s", ", ".join(roles))
    return sup.run_forever()


def main(argv: list[str] | None = None) -> int:
    """Start Hestia as the command line asks.

    Args:
        argv (list[str] | None): Command-line arguments (defaults to ``sys.argv``).

    Returns:
        int: The exit code: 0 when all went well.
    """
    for stream in (sys.stdout, sys.stderr):                 # on Windows, output sent to a file can't hold every character
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = _parse_args(argv)

    global logger
    logger = _configure_logging(_verbosity_from_args(args))

    # --check-config must not construct Hestia — it's the thing you run
    # precisely when Hestia won't start.
    if args.check_config:
        return _run_check_config(args.config)

    # Likewise: calibration only needs the mic, not a booted assistant.
    if args.calibrate_mic:
        return _run_calibrate_mic(args.config)

    # Voiceprint management also needs no booted assistant.
    if args.enroll_voice:
        return _run_enroll_voice(args.config, args.enroll_voice)
    if args.forget_voice:
        return _run_forget_voice(args.config, args.forget_voice)

    if args.label:
        return _run_label(*args.label)
    if args.train_classifier:
        return _run_train_classifier(args.config)
    if args.shadow_report:
        return _run_shadow_report(args.config)
    if args.role == "supervisor":
        return _run_supervisor(args)
    if args.role == "voice":
        return _run_voice_role(args.config)

    try:
        hestia = Hestia(config_path=args.config, headed=args.headed, role=args.role, headless=args.headless)
    except ConfigError as exc:
        # Already fully formatted by the validator; a traceback here would
        # bury the one thing the user needs to read.
        print(str(exc), file=sys.stderr)
        return 1

    hestia.install_signal_handlers()

    if args.dry_run:
        query = " ".join(args.dry_run)
        print(hestia.format_dry_run(hestia.resolve_only(query)))
        hestia._shutdown()
        return 0

    if args.try_file:
        from core.try_prompts import run as try_prompts
        source = Path(args.try_file)
        if not source.exists():
            print(f"There is no file {source}.", file=sys.stderr)
            hestia._shutdown()
            return 1
        hestia.tts = NullTTS()                          # hundreds of answers read aloud would take hours
        result = try_prompts(hestia, source, Path("hestia_answers.txt"), again=args.again)
        hestia._shutdown()
        return 130 if result["stopped"] else 0

    if args.headless and (hestia.config.get("devices") or {}).get("keep_awake", False):
        from core.awake import keep_awake
        hestia.awake = keep_awake()
    if args.headless or args.role in ("core", "jobs"):
        hestia.run_headless()
    elif args.voice:
        hestia.run_voice_loop()
    else:
        hestia.run_cli_loop()
    return 0


def _go_home(argv: list[str]) -> list[str]:
    """Work in Hestia's own folder, wherever she is started from, so that all data lies in one place.

    Args:
        argv (list[str]): The arguments.

    Returns:
        list[str]: The same, with files named from the old folder in full.
    """
    here = Path.cwd()
    out = []
    for a in argv:
        flag, eq, value = a.partition("=") if a.startswith("--") else ("", "", a)
        out.append(f"{flag}{eq}{(here / value).resolve()}" if value and not Path(value).is_absolute() and (here / value).is_file() else a)
    os.chdir(Path(__file__).resolve().parent)
    return out


if __name__ == "__main__":
    raise SystemExit(main(_go_home(sys.argv[1:])))
