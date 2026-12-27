"""
core/studio_web.py

The studio page (``/studio``): say what should be made, watch how far it is, listen, watch and download. It does what the spoken
commands do, through the same code (``modules/orpheus/studio.py``). Files are given out only when they belong to a work.
"""
from __future__ import annotations

import logging
from typing import Any

from flask import jsonify, render_template, request, send_file

from core.device_web import origin
from core.request_origin import request_from

logger = logging.getLogger(__name__)


def register(ui: Any) -> None:
    """Add the page.

    Args:
        ui (Any): The web UI; ``ui.orpheus`` is the module.
    """
    app = ui.app

    @app.route("/studio")
    def studio_page() -> Any:
        """Serve the studio page.

        Returns:
            Any: The page.
        """
        return render_template("studio.html")

    @app.route("/api/studio", methods=["GET", "POST"])
    def studio_state() -> Any:
        """The works, and one button.

        Returns:
            Any: The works, and one button.
        """
        o = ui.orpheus
        if o is None:
            return jsonify({"error": "Orpheus is switched off"}), 404
        if request.method == "POST":
            b = request.get_json(silent=True)
            if not isinstance(b, dict):
                return jsonify({"error": "Send JSON"}), 415
            try:
                with request_from(origin(ui)):
                    _do(o.studio, b)
            except (ValueError, TypeError) as exc:
                return jsonify({"error": str(exc) if isinstance(exc, ValueError) else "Something in the form isn't right"}), 400
        return jsonify(_state(o.studio))

    @app.route("/api/studio/<int:number>/<name>")
    def studio_file(number: int, name: str) -> Any:
        """A file of a work.

        Args:
            number (int): The work.
            name (str): The file.

        Returns:
            Any: Its content, in parts when a player asks so.
        """
        o = ui.orpheus
        try:
            w = o.studio.work(number) if o is not None else {}
        except ValueError:
            w = {}
        if name not in (w.get("files") or []):
            return jsonify({"error": "There is no such file"}), 404
        p = (o.studio.folder(number) / name).resolve()
        if not p.is_file():
            return jsonify({"error": "The file is gone"}), 404
        good = "".join(c for c in str(w["name"]) if c.isalnum() or c in " -_").strip()[:60] or "work"
        got = send_file(p, conditional=True, as_attachment="save" in request.args, download_name=f"{good}{p.suffix}" if w["what"] != "file" else p.name)
        if p.suffix.lower() in (".html", ".svg", ".xml", ".musicxml", ".kml", ".gpx"):       # a page from a model runs shut away from Hestia's own pages
            got.headers["Content-Security-Policy"] = "sandbox allow-scripts allow-modals allow-popups; default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:; media-src data: blob:"
        return got


def _state(s: Any) -> dict:
    """What the page shows.

    Args:
        s (Any): The studio.

    Returns:
        dict: The works, newest first, and what can be chosen.
    """
    keep = ("id", "name", "what", "wish", "state", "done", "step", "files", "by", "note", "seconds", "lyrics", "made")
    out = {"works": [{k: w.get(k) for k in keep} for w in reversed(s.works()[-60:])]}
    if request.args.get("choices"):
        from modules.orpheus import compose, forge, pictures, studio, voices
        out |= {"files": [[k[0], k[5]] for k in forge.KINDS], "kinds": studio.KINDS, "voices": {k: a.says for k, a in voices.ACTORS.items()}, "singers": studio.SINGERS, "languages": list(voices.LANGUAGES), "styles": list(compose.STYLES), "looks": pictures.LOOKS, "shapes": list(pictures.SHAPES)}
    return out


def _do(s: Any, b: dict) -> None:
    """Carry out a button.

    Args:
        s (Any): The studio.
        b (dict): ``do`` and its details.

    Raises:
        ValueError: When it can't be done.
    """
    from modules.orpheus import compose, pictures, studio, voices
    what = b.get("do")
    if what == "make":
        kind, wish = str(b.get("kind") or ""), " ".join(str(b.get("wish") or "").split())
        if kind not in studio.KINDS:
            raise ValueError("Choose what I should make")
        if len(wish) < 3:
            raise ValueError("Say what it should be about")
        usual, most = {"song": (90, 240), "music": (60, 240), "clip": (75, 180), "film": (60, 300), "book": (150, 600)}.get(kind, (0, 0))
        one = lambda name, among, other="": str(b.get(name)) if b.get(name) in among else other     # noqa: E731
        d: dict = {"lang": one("lang", voices.LANGUAGES), "seconds": max(10.0, min(float(most), float(b.get("seconds") or usual))) if most else 0, "shape": one("shape", pictures.SHAPES, "wide"), "look": one("look", pictures.LOOKS, "comic" if kind == "comic" else "cinematic"),
                   "singer": one("singer", studio.SINGERS), "style": one("style", compose.STYLES), "voice": one("voice", voices.ACTORS, "narrator")}
        words = str(b.get("words") or "").strip()[:20000]
        if words and kind in ("song", "clip"):
            d["lyrics"] = words[:4000]
        elif words and kind == "book":
            d["text"] = words
        if kind == "file":                                       # line breaks count here, and nothing about singers and looks does
            from modules.orpheus.forge import kind_of
            sort = kind_of(wish) or ""
            d = {"sort": sort, "title": wish[:60], **({"text": words, "own": True} if words else {})}
        s.begin(kind, wish, **d)
    elif what == "clip":
        w = s.work(int(b.get("work") or 0))
        if w["what"] not in ("song", "music") or w["state"] != "ready":
            raise ValueError("Only a finished song can become a video")
        s.begin("clip", w["wish"], song=w["id"], title=w["name"], shape="wide", look="cinematic", seconds=w.get("seconds") or 60, lang=w.get("lang") or "")
    elif what in ("stop", "delete"):
        n = int(b.get("work") or 0)
        s.work(n)
        s.stop(n) if what == "stop" else s.remove(n)
    else:
        raise ValueError("I don't know that button")
