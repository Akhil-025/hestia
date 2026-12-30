"""
core/platform_web.py

The pages and addresses for what runs underneath: background jobs and workflows (``/work``), a list that also works offline
(``/board``), live captions and the camera (``/live``), the emergency stop, measurements for a monitoring program, files that
arrive in pieces, and the shared clipboard.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from flask import Response, jsonify, render_template, request

from core.crdt import Board, read
from core.device_web import who

logger = logging.getLogger(__name__)
_LANGUAGES = {"en": "English", "hi": "Hindi", "mr": "Marathi", "ta": "Tamil", "te": "Telugu", "bn": "Bengali", "gu": "Gujarati", "kn": "Kannada", "de": "German", "fr": "French", "es": "Spanish"}


class Shelf:
    """The hub's copy of the shared list, in one file."""

    def __init__(self, path: Path) -> None:
        """Open it.

        Args:
            path (Path): The file.
        """
        self._path, self._lock = path, threading.Lock()
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rows = []
        self.board = Board("hub", rows)

    def sync(self, rows: list, seen: dict) -> dict:
        """Take in a device's changes and give it the others.

        Args:
            rows (list): Its changes.
            seen (dict): Its version vector.

        Returns:
            dict: ``rows`` it lacks and ``seen``, the hub's version vector.

        Raises:
            ValueError: For something that isn't a change.
        """
        good, most = [], int((time.time() + 86400) * 1000)
        for r in rows[:5000]:
            if not isinstance(r, dict) or not re.fullmatch(r"\d{1,15}-\d{1,9}-[\w.:-]{1,64}", str(r.get("stamp"))) or len(str(r.get("item"))) > 80 or r.get("field") not in ("text", "done", "gone", "made", "list", "order") or len(json.dumps(r.get("value"))) > 20_000:
                raise ValueError("That isn't a change to the list")
            if r.get("on") and not re.fullmatch(r"\d{1,15}-\d{1,9}-[\w.:-]{1,64}", str(r["on"])):
                raise ValueError("That isn't a change to the list")
            if read(r["stamp"])[0] > most:                             # a clock that is a day ahead would win every time
                raise ValueError("This device's clock is wrong, so its changes can't be ordered. Set the time to automatic")
            good.append({k: r.get(k) for k in ("item", "field", "value", "stamp", "on", "other") if r.get(k) is not None or k == "value"})
        with self._lock:
            if len(self.board.fields) > 50_000:
                raise ValueError("The list is full")
            if self.board.merge(good):
                self._path.parent.mkdir(parents=True, exist_ok=True)
                part = self._path.with_suffix(".part")
                part.write_text(json.dumps(list(self.board.fields.values()), ensure_ascii=False), encoding="utf-8")
                part.replace(self._path)
            back = self.board.since({str(k): str(v) for k, v in seen.items() if re.fullmatch(r"\d{1,15}-\d{1,9}-[\w.:-]{1,64}", str(v))})
            return {"rows": back, "seen": self.board.seen()}


class Pieces:
    """Large files that arrive in pieces."""

    def __init__(self, folder: Path) -> None:
        """Remember where.

        Args:
            folder (Path): The folder for unfinished files.
        """
        self.folder = folder
        self._lock = threading.Lock()

    def path(self, device: str, name: str, size: int, mark: str) -> Path:
        """Where one unfinished file is kept.

        Args:
            device (str): The sending device.
            name (str): The file's name.
            size (int): Its whole size.
            mark (str): Its version.

        Returns:
            Path: The place.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        for p in self.folder.glob("*.piece"):
            if time.time() - p.stat().st_mtime > 3 * 86400:
                p.unlink(missing_ok=True)
        return self.folder / (hashlib.sha256(f"{device}|{name}|{size}|{mark}".encode()).hexdigest()[:32] + ".piece")

    def add(self, p: Path, at: int, data: bytes, size: int) -> int:
        """Put in a piece.

        Args:
            p (Path): The unfinished file.
            at (int): Where the piece belongs.
            data (bytes): The piece.
            size (int): The whole size.

        Returns:
            int: How much is there now.
        """
        with self._lock:
            have = p.stat().st_size if p.exists() else 0
            if at != have or have + len(data) > size:                       # a repeat or a gap: say what is missing
                return have
            with p.open("ab") as f:
                f.write(data)
            return have + len(data)


def register(ui: Any) -> None:
    """Add the pages.

    Args:
        ui (Any): The web UI. ``ui.platform`` and ``ui.iris`` may be set later.
    """
    app, hub = ui.app, ui.devices
    home = Path(hub.folder) if hub is not None else Path("data/devices")
    shelf, pieces = Shelf(home / "board.json"), Pieces(home / "pieces")
    clip: dict[str, Any] = {"text": "", "from": "", "at": 0.0}
    talks: dict[str, dict] = {}

    def plat() -> Any:
        """The platform.

        Returns:
            Any: It.

        Raises:
            ValueError: When it isn't running.
        """
        p = getattr(ui, "platform", None)
        if p is None:
            raise ValueError("Background work isn't available. The log says why")
        return p

    def answer(fn: Any, code: int = 400) -> Any:
        """Run something and turn a refusal into an answer.

        Args:
            fn (Any): The work.
            code (int): The status for a refusal. Defaults to ``400``.

        Returns:
            Any: The response.
        """
        try:
            return jsonify(fn())
        except ValueError as exc:
            return jsonify({"error": str(exc)}), code
        except Exception:
            logger.exception("A page's request failed.")
            return jsonify({"error": "Something went wrong; the log has the details"}), 500

    @app.route("/work")
    def work_page() -> Any:
        """Jobs and workflows.

        Returns:
            Any: Jobs and workflows.
        """
        return render_template("work.html")

    @app.route("/board")
    def board_page() -> Any:
        """The list that also works offline.

        Returns:
            Any: The list that also works offline.
        """
        return render_template("board.html")

    @app.route("/screen")
    def screen_page() -> Any:
        """The big screen: who is at work, in moving ASCII, with your day around it.

        Returns:
            Any: The page.
        """
        return render_template("screen.html")

    @app.route("/live")
    def live_page() -> Any:
        """Live captions and the camera.

        Returns:
            Any: The value of ``render_template('live.html', languages=_LANGUAGES)``.
        """
        return render_template("live.html", languages=_LANGUAGES)

    @app.route("/api/board", methods=["POST"])
    def board_sync() -> Any:
        """Exchange changes to the list.

        Returns:
            Any: What the device lacks.
        """
        b = request.get_json(silent=True) or {}
        return answer(lambda: shelf.sync(b.get("rows") if isinstance(b.get("rows"), list) else [], b.get("seen") if isinstance(b.get("seen"), dict) else {}))

    # -- background work ---------------------------------------------------------------------
    @app.route("/api/work")
    def work_all() -> Any:
        """Everything the page shows.

        Returns:
            Any: Jobs, workflows, what is watched, the last lines of the log and the state of this computer.
        """
        def go() -> dict:
            """Collect it.

            Returns:
                dict: The parts.
            """
            p = plat()
            flows = {n: {k: w.get(k) for k in ("doc", "mark", "problems", "approved", "last", "off", "file")} | {"changes": p.workflows.effects(w["doc"]) if not w["problems"] else []} for n, w in p.workflows.all().items()}
            jobs = [{k: j.get(k) for k in ("id", "kind", "title", "state", "tries", "made", "due", "error")} | {"result": str(j.get("result") or "")[:4000]} for j in p.jobs.list(most=25)]
            watched = [{"id": r["id"], "name": r["name"], "kind": k} for k in ("objective", "watch") for r in p.book.all(k)]
            return {"stopped": p.policy.stopped, "waiting": p._ready(), "jobs": jobs, "workflows": flows, "watched": watched, "log": p.ledger.lines(25), "log_ok": p.ledger.check(), "computer": p.resources.now()}
        return answer(go)

    @app.route("/api/work/jobs/<int:number>", methods=["POST"])
    def work_job(number: int) -> Any:
        """Cancel or repeat a job.

        Args:
            number (int): The job.

        Returns:
            Any: Whether it worked.
        """
        do = str((request.get_json(silent=True) or {}).get("do"))
        return answer(lambda: {"ok": bool(plat().jobs.again(number) if do == "again" else plat().jobs.cancel(number))})

    @app.route("/api/work/stop", methods=["POST"])
    def work_stop() -> Any:
        """The emergency stop, and going on again.

        Returns:
            Any: Whether everything is stopped.
        """
        go_on = bool((request.get_json(silent=True) or {}).get("resume"))

        def go() -> dict:
            """Stop all work, or let it go on.

            Returns:
                dict: The state.
            """
            p = plat()
            p.policy.resume() if go_on else p.policy.stop("web page")
            p.ledger.write("safety_resume" if go_on else "safety_stop", who=getattr(who(ui), "name", "") or "this computer", outcome="done")
            return {"stopped": p.policy.stopped}
        return answer(go)

    @app.route("/api/work/flows", methods=["POST"])
    def work_flow_save() -> Any:
        """Save, check, approve, run, switch or delete a workflow.

        Returns:
            Any: What came of it.
        """
        b = request.get_json(silent=True) or {}
        do, name = str(b.get("do")), str(b.get("name") or "")

        def go() -> dict:
            """Check, save or delete a workflow.

            Returns:
                dict: The outcome.

            Raises:
                ValueError: For an unknown action.
            """
            f = plat().workflows
            if do == "check":
                from core.workflows import problems
                bad = problems(b.get("doc"))
                return {"problems": bad, "changes": [] if bad else f.effects(b["doc"])}
            if do == "save":
                return {"name": f.write(b.get("doc") or {})}
            if do == "approve":
                full, row = f.find(name)
                if b.get("mark") and b["mark"] != row["mark"]:
                    raise ValueError("The file has changed since you looked at it. Read it again")
                return {"name": f.approve(full)}
            if do == "run":
                return {"job": plat().run_workflow(name)}
            if do in ("on", "off"):
                return {"name": f.switch(name, do == "on")}
            if do == "delete":
                return {"name": f.drop(name)}
            raise ValueError("Unknown action")
        return answer(go)

    @app.route("/api/work/watched/<int:number>", methods=["DELETE"])
    def work_unwatch(number: int) -> Any:
        """Stop watching something.

        Args:
            number (int): The record.

        Returns:
            Any: Whether it existed.
        """
        return answer(lambda: {"ok": plat().book.drop(number)})

    @app.route("/api/metrics")
    def work_metrics() -> Any:
        """Measurements in the format that Prometheus reads.

        Returns:
            Any: Plain text.
        """
        from core import telemetry
        from core.metrics import METRICS
        p, facts = getattr(ui, "platform", None), {}
        if p is not None:
            now = p.resources.now()
            facts = {"jobs_waiting": len(p.jobs.list("waiting", 500)), "jobs_running": len(p.jobs.list("running", 500)), "stopped": int(p.policy.stopped), **{f"computer_{k}": v for k, v in now.items() if isinstance(v, (int, float))}}
        if hub is not None:
            facts["devices_online"] = sum(d.online(time.time()) for d in hub.devices())
        return Response(telemetry.prometheus(METRICS.snapshot().get("modules", {}), facts), mimetype="text/plain; version=0.0.4")

    # -- captions and the camera -----------------------------------------------------------------
    @app.route("/api/captions", methods=["POST"])
    def captions() -> Any:
        """Speech as it is spoken: the recording of the sentence so far, again and again.

        Returns:
            Any: ``sure``, the words that won't change, and ``maybe``.
        """
        from core.live_voice import decode_audio
        from core.stream_stt import Stream
        if ui.stt is None:
            return jsonify({"error": "Hestia's computer has no speech recognition. Install faster-whisper there."}), 503
        if not ui._check_rate_limit("captions:" + (getattr(who(ui), "id", "") or request.remote_addr or ""), 240):
            return jsonify({"error": "Rate limit exceeded"}), 429
        if (request.content_length or 0) > 4_000_000:
            return jsonify({"error": "Audio too large"}), 413
        key, lang = str(request.args.get("id") or "")[:40], str(request.args.get("lang") or "")
        for k in [k for k, t in talks.items() if time.time() - t["at"] > 120]:
            talks.pop(k, None)
        if key not in talks:
            def words(audio: Any) -> str:
                """Read the recording so far.

                Args:
                    audio (Any): The sound.

                Returns:
                    str: The recording so far.
                """
                many = getattr(ui.stt, "transcribe_in", None)
                return many(audio, lang) if lang in _LANGUAGES and callable(many) else ui.stt.transcribe_audio(audio)
            talks[key] = {"stream": Stream(words), "at": 0.0, "lock": threading.Lock()}
        t = talks[key]
        t["at"] = time.time()
        if not t["lock"].acquire(blocking=False):                          # still busy with the last one
            return jsonify({"busy": True})
        try:
            sure, maybe = t["stream"].feed(decode_audio(request.get_data()))
        except ValueError as exc:
            talks.pop(key, None)
            return jsonify({"error": str(exc)}), 400
        except Exception:
            logger.warning("Audio for captions couldn't be read.", exc_info=True)
            return jsonify({"error": "Could not understand that audio"}), 400
        finally:
            t["lock"].release()
        if request.args.get("end"):
            talks.pop(key, None)
        return jsonify({"sure": sure, "maybe": maybe})

    @app.route("/api/see", methods=["POST"])
    def see() -> Any:
        """A question about one picture from the camera. The picture isn't kept.

        Returns:
            Any: The answer.
        """
        ask = getattr(getattr(getattr(ui, "iris", None), "analyser", None), "vision_prompt", None)
        f = request.files.get("picture")
        if f is None or (request.content_length or 0) > 12_000_000:
            return jsonify({"error": "Send a picture of at most 12 MB"}), 400
        if not ui._check_rate_limit("see:" + (getattr(who(ui), "id", "") or request.remote_addr or ""), 30):
            return jsonify({"error": "Rate limit exceeded"}), 429
        q = str(request.form.get("question") or "What do you see? Name the main things and any text, in at most three sentences.")[:500]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "seen.jpg"
            f.save(p)
            said = str(ask(str(p), q) or "").strip() if ask else ""
            if not said:
                try:
                    from modules.iris.ocr import read_text
                    words = read_text(str(p))[0].strip()
                except Exception:
                    words = ""
                if words:
                    return jsonify({"answer": "It reads: " + words[:900], "only_text": True})
                return jsonify({"error": "The vision model isn't running, and I can read no text in the picture."}), 503
        return jsonify({"answer": said})

    if hub is None:
        return

    # -- between computers -------------------------------------------------------------------------
    @app.route("/api/device/part", methods=["GET", "POST"])
    def device_part() -> Any:
        """A piece of a large file; asked without a piece, how much has arrived.

        Returns:
            Any: ``have``, and the kept item once it is complete.
        """
        d = who(ui)
        if d is None:
            return jsonify({"error": "A device's key is needed"}), 401
        try:
            size, at = int(request.args.get("size") or 0), int(request.args.get("at") or 0)
        except ValueError:
            return jsonify({"error": "size and at are numbers"}), 400
        most = int(float(hub.config.get("max_file_mb", 500)) * 1e6)
        if not 0 < size <= most:
            return jsonify({"error": f"That file is larger than {most / 1e6:.0f} MB (devices.max_file_mb)"}), 413
        name = str(request.args.get("name") or "file")
        p = pieces.path(d.id, name, size, str(request.args.get("mark") or ""))
        if request.method == "GET":
            return jsonify({"have": p.stat().st_size if p.exists() else 0})
        if (request.content_length or 0) > 16_000_000:
            return jsonify({"error": "Send pieces of at most 16 MB"}), 413
        have = pieces.add(p, at, request.get_data(), size)
        if have < size:
            return jsonify({"have": have})
        with p.open("rb") as f:
            made = hub.drop(d.id, stream=f, name=name)
        p.unlink(missing_ok=True)
        return jsonify({"have": size, **{k: v for k, v in made.items() if k != "file"}})

    @app.route("/api/device/clip", methods=["POST"])
    def device_clip() -> Any:
        """The clipboard that computers share when both sides allow it. Only the last text is kept, in memory.

        Returns:
            Any: The newest text of another computer, if there is one.
        """
        d = who(ui)
        if d is None:
            return jsonify({"error": "A device's key is needed"}), 401
        if "clipboard_sync" not in (d.info.get("actions") or []):
            return jsonify({"error": "Allow it on that computer first: python hestia_companion.py allow clipboard_sync"}), 403
        text = (request.get_json(silent=True) or {}).get("text")
        if isinstance(text, str) and 0 < len(text) <= 15000:
            clip.update(text=text, at=time.time(), **{"from": d.id})
            return jsonify({})
        fresh = clip["text"] and clip["from"] != d.id and time.time() - clip["at"] < 600 and clip.get("given", {}).get(d.id) != clip["at"]
        if not fresh:
            return jsonify({})
        clip.setdefault("given", {})[d.id] = clip["at"]
        return jsonify({"text": clip["text"]})


def helpers(hub: Any, wanted: Optional[list]) -> list[tuple[str, int]]:
    """Your other computers that may lend their language models. Nobody is asked unless you name them in ``devices.compute``.

    Args:
        hub (Any): The device hub.
        wanted (Optional[list]): Names of devices.

    Returns:
        list[tuple[str, int]]: Address and port of each one that is on and has models.
    """
    names = {str(n).lower() for n in wanted or []}
    return [(str(d.info["ip"]), 11434) for d in (hub.devices() if hub is not None and names else []) if d.name.lower() in names and d.companion and d.online(time.time()) and d.info.get("models") and d.info.get("ip")]


def registry(hub: Any, here: dict) -> list[dict]:
    """What each of your computers and phones can do.

    Args:
        hub (Any): The device hub.
        here (dict): What this computer measures of itself.

    Returns:
        list[dict]: ``name``, ``kind``, ``online`` and what is known: ``cores``, ``ram_gb``, ``gpu``, ``models``, ``temperature``,
        ``latency_ms``, ``network``, ``disk_free_gb``, ``actions``.
    """
    out = [{"name": "this computer", "kind": "hub", "online": True, **here}]
    for d in hub.devices() if hub is not None else []:
        out.append({"name": d.name, "kind": d.kind, "online": d.online(time.time()), **{k: d.info[k] for k in ("cores", "ram_gb", "cpu_load", "gpu", "gpu_gb", "models", "temperature", "latency_ms", "network", "disk_free_gb", "battery", "actions") if k in d.info}})
    return out
