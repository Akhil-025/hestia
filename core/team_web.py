"""
core/team_web.py

The team page (``/team``): give Hecate a goal, watch which module works on what and what they hand to each other, and follow a lesson.
It does what the spoken commands do, through the same code (``modules/hecate/conductor.py``). Files are given out only when a task made them.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from flask import jsonify, render_template, request, send_file

from core.device_web import origin
from core.request_origin import request_from

logger = logging.getLogger(__name__)
_SAFE = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:"


def register(ui: Any) -> None:
    """Add the page.

    Args:
        ui (Any): The web UI; ``ui.team`` is Hecate's conductor and ``ui.teacher`` the lessons, set by main.
    """
    app = ui.app

    @app.route("/team")
    def team_page() -> Any:
        """Serve the team page.

        Returns:
            Any: The page.
        """
        return render_template("team.html")

    @app.route("/api/team", methods=["GET", "POST"])
    def team_state() -> Any:
        """The work and the lesson, and one button.

        Returns:
            Any: The state; ``said`` holds the answer to a button.
        """
        if ui.team is None:
            return jsonify({"error": "The team is switched off (team.enabled in the config)"}), 404
        said = ""
        if request.method == "POST":
            b = request.get_json(silent=True)
            if not isinstance(b, dict):
                return jsonify({"error": "Send JSON"}), 415
            try:
                with request_from(origin(ui)):
                    said = _do(ui, b)
            except (ValueError, TypeError, KeyError) as exc:
                return jsonify({"error": str(exc) if isinstance(exc, ValueError) else "Something in the form isn't right"}), 400
        return jsonify({**_state(ui), "said": said})

    @app.route("/api/team/<int:number>/<task>/<int:which>")
    def team_file(number: int, task: str, which: int) -> Any:
        """A file that a task made.

        Args:
            number (int): The run.
            task (str): The task's id.
            which (int): Which of its files.

        Returns:
            Any: Its content.
        """
        run = _run(ui, number) or {}
        files = next((t["files"] for t in run.get("tasks") or [] if t["id"] == task), [])
        p = Path(files[which]) if which < len(files) else None
        if p is None or not p.is_file():
            return jsonify({"error": "There is no such file"}), 404
        got = send_file(p.resolve(), conditional=True, as_attachment="save" in request.args, download_name=p.name)
        if p.suffix.lower() in (".html", ".svg", ".xml"):                   # a page from a model runs shut away from Hestia's own pages
            got.headers["Content-Security-Policy"] = _SAFE
        return got


def _run(ui: Any, number: int) -> Optional[dict]:
    """A run that was written down.

    Args:
        ui (Any): The web UI.
        number (int): Its number.

    Returns:
        Optional[dict]: The record.
    """
    return next((r for r in ui.team.book.all("team_run") if r["id"] == number), None) if ui.team is not None else None


def _shown(r: dict, number: int) -> dict:
    """A run for the page: names of files instead of paths.

    Args:
        r (dict): The run.
        number (int): Its number.

    Returns:
        dict: The run.
    """
    return {**{k: r.get(k) for k in ("goal", "sort", "state", "answer", "planner", "clashes", "started", "seconds", "score")}, "number": number,
            "tasks": [{**{k: v for k, v in t.items() if k != "files"}, "files": [Path(f).name for f in t.get("files") or []]} for t in r.get("tasks") or []]}


def _state(ui: Any) -> dict:
    """What the page shows.

    Args:
        ui (Any): The web UI.

    Returns:
        dict: ``run`` (the current or last one), ``past`` and ``lesson``.
    """
    c, last = ui.team, ui.team.last
    rows = c.book.all("team_run")[-12:][::-1]
    now = _shown(last.shown(), last.number) if last is not None else _shown(rows[0], rows[0]["id"]) if rows else None
    want = request.args.get("run", type=int)
    if want and (r := _run(ui, want)) is not None and (last is None or last.number != want):
        now = _shown(r, want)
    lesson = ui.teacher.now() if ui.teacher is not None else None
    step = lesson["concepts"][lesson["at"]] if lesson else {}
    return {"run": now, "working": bool(last is not None and last.state == "working"), "past": [{"number": r["id"], "goal": r["goal"], "state": r["state"], "started": r["started"]} for r in rows],
            "lesson": {"title": lesson["title"], "step": lesson["at"] + 1, "of": len(lesson["concepts"]), **{k: step.get(k) for k in ("name", "idea", "example", "trap", "ask", "options")}} if lesson else None}


def _do(ui: Any, b: dict) -> str:
    """Do what a button says.

    Args:
        ui (Any): The web UI.
        b (dict): ``do`` and its details.

    Returns:
        str: What came of it.

    Raises:
        ValueError: When it can't be done.
    """
    what, words = str(b.get("do") or ""), " ".join(str(b.get("text") or "").split())[:2000]
    if what == "goal":
        if len(words.split()) < 2:
            raise ValueError("Tell the team what you want in a sentence")
        from core.skills import load
        s = load("hestia")
        hit = s.match(words) if s else None
        if hit and hit[0].intent == "team_teach":
            ui.teacher.teach(hit[1].get("t") or words, hit[1].get("lv") or "", wait=0.2)
        else:
            ui.team.start(words, wait=0.2)
        return "The team is on it."
    if what == "stop":
        return "Stopped." if ui.team.stop() else "Nothing was running."
    if what == "rate":
        ui.team.rate(bool(b.get("good")))
        return "Noted."
    if what in ("answer", "next", "again", "leave") and ui.teacher is not None:
        if what == "leave":
            return str(ui.teacher.stop())
        return str((ui.teacher.answer(words) if what == "answer" else ui.teacher.next() if what == "next" else ui.teacher.again())[0])
    raise ValueError("I don't know that button")
