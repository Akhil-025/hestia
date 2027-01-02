"""
modules/hephaestus/engine.py

HephaestusEngine: engineering and technology. Design calculations, FEM, CAD, CFD, manufacturing and 3D printing (mech/),
simulation, control, vibration, circuits and drones (skills.py and the files beside it), your code, your programs and
the state of the machine Hestia runs on. The web is Prometheus's.
"""
from __future__ import annotations

from core.answers import OK, UNAVAILABLE, UNKNOWN, answer, inside_data
import logging
import os
import platform
import re
import subprocess
from typing import Any, Callable, Optional

from core.replies import bounded_int as _bounded_int, clarify as _clarify, err as _err, extract as _extract, ok as _ok, truthy as _truthy
from core.request_origin import as_typed
from modules.base import BaseModule
from modules.hephaestus import techkit
from modules.hephaestus.repo_summary import build_review_prompt, format_summary, summarize_repo

logger = logging.getLogger(__name__)

_ENG_HANDLERS: dict[str, tuple[str, Optional[str]]] = {
    "eng_calc": ("calc", "mech"), "fluids_calc": ("calc", "fluids"), "mfg_calc": ("calc", "mfg"),
    "unit_convert": ("convert", None), "material_info": ("material", None), "fem_solve": ("fem", None),
    "cad_inspect": ("cad_inspect", None), "cad_generate": ("cad_generate", None), "mesh_part": ("mesh", None),
    "cfd_check": ("cfd_check", None), "print_part": ("print_part", None), "gcode_check": ("gcode", None),
    "eng_tools": ("tools", None),
    # Design versions (mech/designs.py): every generated part is a numbered version of a named design.
    "design_history": ("design_history", None), "design_compare": ("design_compare", None),
    "design_revert": ("design_revert", None),
}
_TECH_HANDLERS: dict[str, str] = {
    "system_status": "_system_status", "machine_status": "_system_status", "port_check": "_port_check",
    "repo_health": "_repo_health", "large_files": "_large_files", "dev_tool": "_dev_tool",
    "explain_error": "_explain_error",
}
_DEFAULT_REVIEW_CHARS = 6000    # most text sent to the model for a code review
_DEFAULT_REVIEW_FILES = 4       # most files excerpted for a code review
_REVIEW_REPLY_CAP = 1500        # chars of the model's review spoken back
_DEFAULT_APP_MAP: dict[str, str] = {
    "chrome": "chrome.exe",
    "google chrome": "chrome.exe",
    "edge": "msedge.exe",
    "microsoft edge": "msedge.exe",
    "firefox": "firefox.exe",
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "spotify": "spotify.exe",
}


class HephaestusEngine(BaseModule):
    """Engineering and technology. Its own intents are in ``_INTENTS``; the deeper abilities are skills (skills.py).
    """

    SKILLS = "modules.hephaestus.skills"

    name = "hephaestus"
    QUERIES = {"calculation_review": "query_calculation_review"}

    _INTENTS: frozenset[str] = frozenset({
        "open_app", "summarize_repo", "system_status", "machine_status", "port_check", "repo_health", "large_files",
        "dev_tool", "explain_error", "eng_calc", "fluids_calc", "mfg_calc", "unit_convert", "material_info",
        "fem_solve", "cad_inspect", "cad_generate", "mesh_part", "cfd_check", "print_part", "gcode_check",
        "eng_tools", "design_history", "design_compare", "design_revert", "analyse_object",
    })

    def __init__(
        self,
        app_map: Optional[dict[str, str]] = None,
        *,
        llm: Any = None,
        repo_review: Optional[dict] = None,
        repo_roots: Optional[list[str]] = None,
        engineering: Optional[dict] = None,
        open_site: Optional[Callable[[str], dict]] = None,
    ) -> None:
        """Initialise the ``HephaestusEngine``.

        Args:
            app_map (Optional[dict[str, str]]): Optional override/extension of the built-in desktop-app name →
                executable map used by ``open_app``. Merged over the defaults so a deployment only needs to
                specify the apps it wants to add or change (e.g. a user-specific Spotify install path).
            llm (Any): Object with ``generate(prompt, options=None) -> str`` (``HestiaLLM``) used only for the
                optional code review.
            repo_review (Optional[dict]): ``{"enabled": bool, "max_chars": int, "max_files": int}``. Off by
                default: a review sends short excerpts of flagged files to the configured model, which the
                plain scan never does.
            repo_roots (Optional[list[str]]): Optional allow-list of folders ``summarize_repo`` may scan.
                Empty means any folder.
            engineering (Optional[dict]): Options of the workshop (mech/): folders, tools, costs. Optional.
            open_site (Optional[Callable[[str], dict]]): Opens a web address, for "open google.com" when it arrives as
                a program to start; main.py hands in Prometheus. Optional.
        """
        self._open_site = open_site
        self._llm = llm
        review_cfg = repo_review if isinstance(repo_review, dict) else {}
        self._review_enabled = bool(review_cfg.get("enabled", False))
        self._review_chars = _bounded_int(review_cfg.get("max_chars"), _DEFAULT_REVIEW_CHARS, 1000, 20000)
        self._review_files = _bounded_int(review_cfg.get("max_files"), _DEFAULT_REVIEW_FILES, 1, 10)
        self._repo_roots = [os.path.realpath(os.path.expanduser(r)) for r in (repo_roots or [])]
        self._engineering_cfg = dict(engineering or {})
        self._workshop = None
        # Normalise all keys to lowercase at merge time. Lookups in
        # _open_app() always match on app_name.strip().lower(), so a
        # deployment-supplied override keyed with natural capitalisation
        # (e.g. {"Spotify": "D:/Spotify/Spotify.exe"} in config) would
        # otherwise silently fail to override the default "spotify" entry
        # — it'd just sit in the map as an unreachable extra key while
        # "open spotify" kept resolving to the built-in "spotify.exe".
        self._app_map: dict[str, str] = {
            **_DEFAULT_APP_MAP,
            **{k.strip().lower(): v for k, v in (app_map or {}).items()},
        }
        logger.info("HephaestusEngine ready (%d app(s) mapped).", len(self._app_map))

    def can_handle(self, intent: str) -> bool:
        """Return whether this module handles *intent*.

        Args:
            intent (str): Intent name.

        Returns:
            bool: True if this module handles *intent*, otherwise False.
        """
        return intent in self._INTENTS

    def query_calculation_review(self, params: dict) -> dict:
        """Separates values that meet their tolerance from those that don't.

        Args:
            params (dict): What to ask about.

        Returns:
            dict: A state, the time and the values.
        """
        approved, failed = [], []
        for row in params.get("values") or []:
            try:
                value, expected, tolerance = float(row["value"]), float(row["expected"]), float(row["tolerance"])
                good = bool(row.get("unit")) and tolerance >= 0 and abs(value - expected) <= tolerance
            except (KeyError, TypeError, ValueError):
                good = False
            (approved if good else failed).append(dict(row))
        if not approved and not failed:
            return answer(UNKNOWN, "No values were given")
        return answer(approved=approved, failed=failed, assumptions=list(params.get("assumptions") or []))

    def handle(self, intent: str, entities: dict, context: dict) -> dict:
        """Dispatch an intent to its handler. Never raises.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.
            context (dict): Conversation context (recent turns, user details and similar).

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        try:
            return self._dispatch(intent, entities)
        except Exception:
            logger.exception("HephaestusEngine.handle() raised for intent=%s.", intent)
            return _err("Something went wrong in the workshop.")

    def inbox_items(self) -> list[dict]:
        """A nearly full disk. Read-only.

        Returns:
            list[dict]: A nearly full disk.
        """
        items: list[dict] = []
        try:
            import shutil as _sh
            du = _sh.disk_usage(os.path.expanduser("~"))
            pct = du.used / du.total * 100 if du.total else 0
            if pct >= 90:
                items.append({"key": f"disk:{int(pct)}", "kind": "system", "priority": 2 if pct >= 97 else 1,
                              "title": f"Disk {pct:.0f}% full ({techkit.human_bytes(du.free)} free). "
                                       "Ask \"what's using my disk\"."})
        except OSError:
            pass
        return items

    def get_context(self) -> dict:
        """What other parts may know about this module.

        Returns:
            dict: A dictionary with ``hephaestus_available``.
        """
        return {"hephaestus_available": True}

    def _dispatch(self, intent: str, entities: dict) -> dict:
        """Route a validated intent to its handler.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if intent in _TECH_HANDLERS:
            return getattr(self, _TECH_HANDLERS[intent])(entities)
        if intent in _ENG_HANDLERS:
            return self._engineering(intent, entities)
        if intent in ("open_app", "summarize_repo", "analyse_object"):
            return getattr(self, f"_{intent}")(entities)
        return _err("I'm not sure what to do in the workshop.")

    def _engineering(self, intent: str, entities: dict) -> dict:
        """The engineering workshop (modules/hephaestus/mech). Built on first use: it imports numpy.

        Args:
            intent (str): Intent name.
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if self._workshop is None:
            from modules.hephaestus.mech.workshop import Workshop
            self._workshop = Workshop(self._engineering_cfg, self._repo_roots)
        method, domain = _ENG_HANDLERS[intent]
        # Units are told apart by their capitals: MPa and mPa, M10, 5 kN.
        raw = as_typed(str(entities.get("raw_query") or ""))
        entities = {k: as_typed(v) if isinstance(v, str) else v for k, v in entities.items()}
        fn = getattr(self._workshop, method)
        res = fn(entities, raw, domain) if method == "calc" else fn(entities, raw)
        if res.get("data", {}).get("needs_clarification"):
            return {"response": res["response"], "data": res["data"], "confidence": res.get("confidence", 0.5)}
        return _ok(res["response"], data=res.get("data"), confidence=res.get("confidence", 0.9))

    def _analyse_object(self, entities: dict) -> dict:
        """Everything about the object in the last photo Iris identified; corrections in the request are applied
        first ("it's 6 mm thick and 7075").

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from modules.hephaestus.mech import objects as ob
        if self._workshop is None:
            from modules.hephaestus.mech.workshop import Workshop
            self._workshop = Workshop(self._engineering_cfg, self._repo_roots)
        ob.configure(self._workshop.output_dir / "objects", self._workshop.print_base,
                     (self._engineering_cfg or {}).get("object_costs"))
        obs = entities.get("part_observation")
        if isinstance(obs, dict):
            from core.part_observation import PartObservation
            spec = ob.spec_from_identification(PartObservation.from_dict(obs).to_identification())
            ob.remember(spec)
        else:
            spec = ob.last()
        if spec is None:
            return _clarify("Show me the object first: attach a photo with the 📎 button in chat, or say "
                            "\"identify <path to the photo>\". Then I'll work out everything about it.")
        changed = ob.apply_text(spec, str(entities.get("raw_query") or ""))
        res = ob.run(spec)
        head = ("Updated: " + ", ".join(changed) + ".\n") if changed else ""
        return _ok(head + res["text"], data={**res["data"], "files": res["files"], "missing": res["missing"]},
                   confidence=0.9)

    def _system_status(self, entities: dict) -> dict:
        """Say how the computer is doing.

        Say, for example: "how is my computer doing".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        info = techkit.system_status()
        self._last_system_warnings = info.get("warnings") or []
        return _ok(techkit.format_status(info), data=info, confidence=0.9)

    def _port_check(self, entities: dict) -> dict:
        """Say whether a port is open and what uses it.

        Say, for example: "is port 5432 open".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = str(entities.get("raw_query") or "")
        port = _extract(entities, "port")
        if not port:
            m = re.search(r"\bport\s*(\d{1,5})\b|:(\d{1,5})\b|\b(\d{2,5})\b", raw, re.I)
            port = next((g for g in (m.groups() if m else ()) if g), "")
        if not str(port).isdigit() or not 0 < int(port) < 65536:
            return _clarify("Which port? (1-65535)")
        host = _extract(entities, "host", "server", "domain") or ""
        if not host:
            m = re.search(r"\b(?:on|at)\s+((?:[a-z0-9-]+\.)+[a-z]{2,}|\d{1,3}(?:\.\d{1,3}){3}|localhost)\b", raw, re.I)
            host = m.group(1) if m else "localhost"
        r = techkit.port_check(host, int(port))
        return _ok(techkit.format_port(r), data=r, confidence=0.9)

    def _repo_health(self, entities: dict) -> dict:
        """Say how a repository is.

        Say, for example: "how is my repo ~/code/hestia doing".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = _extract(entities, "path", "repo", "folder", "directory", "project")
        if not raw and len(self._repo_roots) == 1:
            raw = self._repo_roots[0]
        path, err = self._allowed_path(raw)
        if err:
            return err
        r = techkit.repo_health(path)
        return _ok(techkit.format_repo(r), data=r, confidence=0.9)

    def _large_files(self, entities: dict) -> dict:
        """Say which files take the most space.

        Say, for example: "what's using space in ~/Downloads" or "what's using space in my
        downloads".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = _extract(entities, "path", "folder", "directory", "repo", "project")
        if not raw:
            raw = self._repo_roots[0] if len(self._repo_roots) == 1 else "~"
        path, err = self._allowed_path(raw)
        if err:
            return err
        r = techkit.large_files(path)
        return _ok(techkit.format_large(r), data=r, confidence=0.85)

    def _dev_tool(self, entities: dict) -> dict:
        """Do a small job for programmers, such as hashing or formatting.

        Say, for example: "base64 decode aGVsbG8=" or "base64 encode hello world".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        from core.request_origin import as_typed
        text = as_typed(_extract(entities, "text", "input", "value") or str(entities.get("raw_query") or ""))          # base64 and hashes mind capitals
        op = _extract(entities, "tool", "operation", "op") or None
        try:
            r = techkit.dev_tool(text) if not op else techkit.dev_tool(text, op=op, value=_extract(entities, "value", "input") or None)
        except LookupError:
            return _clarify(techkit.DEV_TOOL_HELP + " What should I do?")
        except (ValueError, OverflowError) as exc:
            return _ok(f"Can't do that: {exc}.", data={"error": str(exc)}, confidence=0.8)
        return _ok(r["text"], data={"op": r["op"], "result": r["result"]}, confidence=0.9)

    def _explain_error(self, entities: dict) -> dict:
        """Answer requests such as "what does this error mean: ModuleNotFoundError: No module named
        'yaml'".

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        text = _extract(entities, "error", "traceback", "text", "message") or str(entities.get("raw_query") or "")
        text = re.sub(r"^\s*(?:what does this error mean|explain (?:this )?(?:error|traceback)|why (?:does|did) "
                      r"(?:this|it) (?:fail|crash)|help with this error)[:?\s]*", "", text, flags=re.I)
        if not text.strip():
            return _clarify("Paste the error or traceback and I'll explain it.")
        r = techkit.explain_error(text)
        return _ok(techkit.format_error(r), data=r, confidence=0.85 if r["recognised"] else 0.5)

    def _allowed_path(self, raw: str) -> tuple[Optional[str], Optional[dict]]:
        """Resolve a folder the user named; (path, None) or (None, error reply). Same rule as summarize_repo:
        inside repo_roots when those are configured.

        Args:
            raw (str): The path as you said it.

        Returns:
            tuple[Optional[str], Optional[dict]]: A folder the user named.
        """
        if not raw:
            return None, _clarify("Which folder? Give me its path.")
        path = os.path.realpath(os.path.expanduser(raw.strip().strip("\"'")))
        if not os.path.isdir(path):
            return None, _err(f"I couldn't find a folder at {raw!r}.")
        if self._repo_roots and not any(
            path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in self._repo_roots
        ):
            return None, _err("That folder is outside the places I'm allowed to scan.")
        return path, None

    def _open_app(self, entities: dict) -> dict:
        """Launch a native desktop application by name (not browser automation).

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        app_name = _extract(entities, "app", "app_name", "application", "name")
        if not app_name:
            # Last-resort fallback: NLU sometimes omits the app entity
            # entirely. Strip a leading "open"/"launch"/"start" so at least
            # "open chrome" (with no entities at all) resolves to "chrome"
            # instead of failing an app-map lookup on the whole sentence.
            raw = (entities.get("raw_query") or "").strip().lower()
            app_name = re.sub(r'^(open|launch|start)\s+', '', raw).strip()
        if not app_name:
            return _clarify("Which application should I open?")

        # The NLU sometimes classifies "open <url>" (e.g. "open google.com")
        # as open_app instead of browser_action, handing us a domain string
        # that will never be in _app_map — it's not a desktop app at all.
        # Rather than reporting "Unknown application: google.com", detect
        # the URL shape here and redirect to the browser instead, same as
        # if browser_action had been picked correctly in the first place.
        if app_name.strip().lower() not in self._app_map and not _looks_like_url(app_name):
            # The NLU often trims "google.com" down to "google". Recover the
            # real domain from the user's own words, or from a known-site name.
            raw_q = (entities.get("raw_query") or "").lower()
            dom = re.search(r"\b((?:[a-z0-9-]+\.)+(?:com|org|net|in|io|co|edu|gov|ai|app|dev))\b", raw_q)
            known = {"google": "google.com", "youtube": "youtube.com", "gmail": "mail.google.com",
                     "github": "github.com", "wikipedia": "wikipedia.org", "linkedin": "linkedin.com",
                     "chatgpt": "chatgpt.com", "reddit": "reddit.com", "ieee": "ieee.org"}
            site = dom.group(1) if dom else known.get(app_name.strip().lower())
            if site:
                app_name = site

        if app_name.strip().lower() not in self._app_map and _looks_like_url(app_name):
            logger.info(
                "_open_app: %r looks like a URL, not an app; redirecting to browser_action.",
                app_name,
            )
            if self._open_site is None:
                return _err("Opening websites is not available right now.")
            url = app_name.strip()
            if not url.lower().startswith(("http://", "https://")):
                url = f"https://{url}"
            return self._open_site(url)

        target = self._app_map.get(app_name.strip().lower())
        if not target and not re.search(r"\b(?:and|then)\b", app_name):
            from core import start_menu                             # anything that is installed, also from the Store
            if begun := start_menu.start(re.sub(r"^(?:the|my)\s+|\s+(?:app|application|program)$", "", app_name.strip(" .!?'\"`"), flags=re.I)):
                return _ok(f"Opening {begun}.", data={"app": begun}, confidence=0.9)
        if not target:
            logger.warning("_open_app: unknown application %r.", app_name)
            return _err(
                f"Unknown application: {app_name}. "
                f"I can open: {', '.join(sorted(set(self._app_map)))}."
            )

        try:
            _launch_app(target)
        except FileNotFoundError:
            logger.warning("_open_app: executable not found for %r (%r).", app_name, target)
            return _err(
                f"I couldn't find {app_name} on this system "
                f"(looked for {target!r}). Is it installed?"
            )
        except Exception:
            logger.exception("_open_app: launch failed for %r (%r).", app_name, target)
            return _err(f"I couldn't open {app_name}.")

        logger.info("_open_app: launched %r (%r).", app_name, target)
        return _ok(f"Opening {app_name}.", data={"app": app_name}, confidence=0.9)

    def _summarize_repo(self, entities: dict) -> dict:
        """Read a code project and sum up its languages, size and structure.

        Args:
            entities (dict): Entities the NLU extracted for this request.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        raw = _extract(entities, "path", "repo", "folder", "directory", "project")
        if not raw:
            return _clarify("Which folder should I look at? Give me its path.")
        path = os.path.realpath(os.path.expanduser(raw.strip().strip("\"'")))
        if not os.path.isdir(path):
            return _err(f"I couldn't find a folder at {raw!r}.")
        if self._repo_roots and not any(
            path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in self._repo_roots
        ):
            return _err("That folder is outside the places I'm allowed to scan.")
        try:
            summary = summarize_repo(path)
        except Exception:
            logger.exception("summarize_repo() raised for %r.", path)
            return _err(f"I couldn't scan {raw!r}.")
        text = format_summary(summary)
        if not _truthy(entities.get("review")):
            return _ok(text, data={"summary": summary}, confidence=0.85)
        return self._review_repo(path, summary, text)

    def _review_repo(self, path: str, summary: dict, text: str) -> dict:
        """Add a local-model review to the scan. Opt-in twice: the
        ``repo_review.enabled`` setting and ``review`` in the request. Any
        reason it can't run is said out loud and the scan is still returned.

        Args:
            path (str): Filesystem path to work on.
            summary (dict): What was found out about the project.
            text (str): The text to work on.

        Returns:
            dict: Response dict with the reply text under ``response``.
        """
        if not self._review_enabled:
            return _ok(text + " I can also review the code with the model, but that is turned "
                       "off; set hephaestus.repo_review.enabled to true to allow it.",
                       data={"summary": summary, "review": None}, confidence=0.85)
        if self._llm is None or not hasattr(self._llm, "generate"):
            return _ok(text + " The model isn't available, so I skipped the review.",
                       data={"summary": summary, "review": None}, confidence=0.8)
        if not summary.get("code_files"):
            return _ok(text, data={"summary": summary, "review": None}, confidence=0.85)
        try:
            prompt = build_review_prompt(summary, self._review_chars, self._review_files)
            review = str(self._llm.generate(prompt, options={"temperature": 0.2}) or "").strip()
        except Exception:
            logger.exception("Repo review failed for %r.", path)
            return _ok(text + " I couldn't get a review from the model.",
                       data={"summary": summary, "review": None}, confidence=0.8)
        if not review:
            return _ok(text + " The model gave no review.",
                       data={"summary": summary, "review": None}, confidence=0.8)
        spoken = review if len(review) <= _REVIEW_REPLY_CAP else review[:_REVIEW_REPLY_CAP].rstrip() + "…"
        return _ok(f"{text}\n\nModel review (a suggestion, not a measurement): {spoken}",
                   data={"summary": summary, "review": review}, confidence=0.8)


def _launch_app(target: str) -> None:
    """Launch a native application by executable name or path.

    Windows: relies on PATH resolution (``os.startfile`` / bare exe name
    via Popen) so a name like ``"chrome.exe"`` works without a hardcoded
    absolute path as long as it's on PATH; a full path works too.
    macOS/Linux: falls back to ``open``/``xdg-open`` respectively, since
    the default app map is Windows-oriented (this repo runs on Windows —
    see main.py — but the fallback keeps this module importable/testable
    elsewhere).

    Args:
        target (str): The target to act on.

    Raises:
        FileNotFoundError: If the executable cannot be found.
    """
    system = platform.system()
    if system == "Windows":
        os.startfile(target)  # noqa: S606 - intentional, user-directed launch
        return
    if system == "Darwin":
        subprocess.Popen(["open", target])
        return
    subprocess.Popen(["xdg-open", target])


def _looks_like_url(value: str) -> bool:
    """Return True if *value* plausibly represents a URL.

    Accepts:
    - Strings starting with ``http://`` or ``https://``
    - Strings starting with ``www.``
    - Strings containing a dot followed by a known TLD token
      (lightweight heuristic, not RFC-compliant)

    Args:
        value (str): The value.

    Returns:
        bool: True if *value* plausibly represents a URL, otherwise False.
    """
    lower = value.lower()
    if lower.startswith(("http://", "https://", "www.")):
        return True
    # Minimal heuristic: at least one dot with something on both sides
    parts = lower.split(".")
    return len(parts) >= 2 and all(p for p in parts)
