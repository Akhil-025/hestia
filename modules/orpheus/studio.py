"""
modules/orpheus/studio.py

Where songs, films, music videos, audiobooks, comics and pictures are made. Each work is a job in the background: every finished part
is kept, so that a restart goes on where it was. The heavy part, writing, singing, painting and moving, is done by free services;
what they can't do today is done more simply here, and the work says who made what.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

from core import api_hub as hub
from core import creative, spaces
from core.book import book
from core.jobs import GiveUp, Halted, Jobs, Step
from core.skills import listed, plural
from modules.orpheus import compose, film, forge, pictures, voices
from modules.orpheus.voices import ACTORS, length, run

logger = logging.getLogger(__name__)
KINDS = {"song": "song", "music": "piece of music", "clip": "music video", "film": "film", "book": "audiobook", "comic": "comic", "picture": "picture", "file": "file"}
SINGERS = {"soprano": "female soprano, high clear voice", "mezzo": "female mezzo-soprano, warm voice", "alto": "female alto, low rich voice", "tenor": "male tenor, high male voice", "baritone": "male baritone", "bass": "deep male bass voice", "falsetto": "male falsetto", "opera": "operatic voice, vibrato", "raspy": "raspy, rough voice", "whisper": "whispered, breathy, intimate vocals",
           "child": "children's choir", "choir": "large choir, harmonies", "duet": "duet, female and male voices taking turns", "rap": "rap, rhythmic spoken flow", "autotune": "autotuned vocals", "crooner": "smooth jazz crooner", "growl": "growled metal vocals", "folk": "natural folk voice", "robot": "vocoder, robotic voice", "female": "female vocals", "male": "male vocals"}
_SINGER_WORDS = (("duet", r"\bduet|male and female|two singers"), ("child", r"child|kids?\b"), ("choir", r"choir|chorus of|gospel group"), ("mezzo", r"mezzo"), ("soprano", r"soprano|high female"), ("alto", r"\balto|contralto|low female|deep female"), ("falsetto", r"falsetto"), ("baritone", r"baritone"), ("tenor", r"\btenor|high male"), ("bass", r"bass voice|\bbasso|deep (?:male|voice)|low male"), ("opera", r"opera"), ("raspy", r"rasp|husky|rough voice"), ("whisper", r"whisper|breathy"), ("rap", r"\brap"), ("autotune", r"auto ?-?tune"), ("crooner", r"crooner"), ("growl", r"growl|scream"), ("robot", r"robot|vocoder"), ("female", r"female|wom[ae]n|girl|lady"), ("male", r"\bmale|\bman\b|\bmen\b|\bboy"))
_NUM = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "half a": 0.5}


def singer_of(words: str) -> str:
    """The singer that some words ask for.

    Args:
        words (str): The wish.

    Returns:
        str: Of ``SINGERS``, or "".
    """
    return next((k for k, rx in _SINGER_WORDS if re.search(rx, words or "", re.I)), "")


def seconds_of(words: str, default: float, most: float) -> float:
    """The length that some words ask for.

    Args:
        words (str): The wish.
        default (float): When none is named.
        most (float): The longest.

    Returns:
        float: The length that some words ask for.
    """
    m = re.search(r"\b(\d+(?:\.\d+)?|half a|an?|one|two|three|four|five)[ -]?(sec(?:ond)?s?|min(?:ute)?s?|hours?|h)\b", words or "", re.I)
    if not m:
        return default
    n = _NUM.get(m[1].lower()) or (1 if m[1].lower() == "an" else float(m[1]))
    return max(10.0, min(most, n * (1 if m[2][0] in "sS" else 3600 if m[2][0] in "hH" else 60)))


def subject(words: str) -> str:
    """What a wish is about, without its technical parts.

    Args:
        words (str): The wish.

    Returns:
        str: What a wish is about, without its technical parts.
    """
    w = re.sub(r"\b(?:for|of|about)? ?(?:\d+(?:\.\d+)?|half a|an?|one|two|three|four|five)[ -]?(?:sec(?:ond)?s?|min(?:ute)?s?)(?: long)?\b", " ", words, flags=re.I)
    return re.sub(r"^(?:about|of|on|for|where|that) ", "", " ".join(w.split()).strip(" ,.;"), flags=re.I) or words.strip()


class Studio:
    """Takes wishes, queues them and makes them."""

    def __init__(self, home: str = "data/orpheus/works") -> None:
        """Open the studio.

        Args:
            home (str): Where works are kept. Defaults to ``'data/orpheus/works'``.
        """
        self.home, self.jobs = Path(home), None
        self.script: Callable[[str], Optional[dict]] = lambda name: None      # Metis's scripts, set by the engine
        self._makers = {"song": self._song, "music": self._music, "clip": self._clip, "film": self._film, "book": self._book, "comic": self._comic, "picture": self._picture, "file": self._file}
        self._files: Optional[Jobs] = None                                    # files have a queue of their own, so that none waits for a film
        self._hush = threading.local()                                         # whether the work of this thread was waited for
        self._watched: set[int] = set()                                       # works that somebody is waiting for in the chat

    def attach(self, jobs: Jobs) -> None:
        """Use a queue.

        Args:
            jobs (Jobs): Hestia's queue for the background.
        """
        self.jobs = jobs
        jobs.kind("studio", self._work)

    def queue(self) -> Jobs:
        """The queue; one of its own when Hestia's isn't running.

        Returns:
            Jobs: It.
        """
        if self.jobs is None:
            self.attach(Jobs("data/orpheus/jobs.db", workers=1))
            assert self.jobs is not None
            self.jobs.start()
        return self.jobs

    def files(self) -> Jobs:
        """The queue for files; it stands still when Hestia's does.

        Returns:
            Jobs: It.
        """
        if self._files is None:
            main = self.queue()
            self._files = Jobs("data/orpheus/files.db", workers=2, ready=main._ready)
            self._files.kind("studio", self._work)
            self._files.tell = lambda said: None if getattr(self._hush, "on", False) else main.tell(said)
            self._files.start()
        return self._files

    def wait(self, number: int, seconds: float) -> dict:
        """Wait for a work.

        Args:
            number (int): Its number.
            seconds (float): How long at most.

        Returns:
            dict: Its record, finished or not.
        """
        self._watched.add(number)
        try:
            end = time.monotonic() + seconds
            while (w := self.work(number))["state"] in ("waiting", "making") and time.monotonic() < end:
                time.sleep(0.15)
            return w
        finally:
            self._watched.discard(number)

    def works(self) -> list[dict]:
        """All works, oldest first.

        Returns:
            list[dict]: Their records.
        """
        return book("orpheus").all("work")

    def begin(self, kind: str, wish: str, **data: Any) -> dict:
        """Queue a work.

        Args:
            kind (str): Of ``KINDS``.
            wish (str): What it should be.
            **data (Any): Its details.

        Returns:
            dict: Its record.

        Raises:
            ValueError: When it isn't something I make, or too much is waiting.
        """
        creative.decent(f"{wish} {data.get('lyrics') or ''} {data.get('text') or ''}")
        if kind == "file":
            forge.order(wish, self.home, str(data.get("text") or ""), str(data.get("sort") or ""))       # says at once what can't be made
        else:
            voices.run(["-version"])                              # says at once when ffmpeg is missing
        b = book("orpheus")
        if sum(w["state"] in ("waiting", "making") for w in b.all("work")) >= 6:
            raise ValueError("Six works are waiting already. Let me finish some, or say \"stop making the film\"")
        n = b.add("work", (data.get("title") or subject(wish))[:1].upper() + (data.get("title") or subject(wish))[1:80], what=kind, wish=wish[:2000], state="waiting", done=0, step="waiting", files=[], by=[], note="", job=0, **{k: v for k, v in data.items() if k not in ("title", "text")})
        if data.get("text"):
            p = self.folder(n)
            (p / "text.txt").write_text(data["text"], encoding="utf-8")
        job = (self.files() if kind == "file" else self.queue()).add("studio", f"{KINDS[kind]}: {subject(wish)[:60]}", tries=2, once=f"studio {n}", work=n)
        b.change(n, job=job)
        return self.work(n)

    def work(self, number: int) -> dict:
        """Read one work.

        Args:
            number (int): Its number.

        Returns:
            dict: Its record.

        Raises:
            ValueError: When there is none.
        """
        w = next((w for w in self.works() if w["id"] == number), None)
        if w is None:
            raise ValueError("I don't have that work")
        return w

    def folder(self, number: int) -> Path:
        """Where a work is kept.

        Args:
            number (int): Its number.

        Returns:
            Path: The folder; made when it isn't there.
        """
        p = self.home / f"{number:04d}"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def stop(self, number: int) -> None:
        """Stop a work.

        Args:
            number (int): Its number.
        """
        w = self.work(number)
        line = self._files if w["what"] == "file" else self.jobs
        if w["job"] and line is not None:
            line.cancel(w["job"])
        if w["state"] in ("waiting", "making"):
            book("orpheus").change(number, state="stopped", step="stopped")

    def remove(self, number: int) -> None:
        """Delete a work and its files.

        Args:
            number (int): Its number.
        """
        self.stop(number)
        shutil.rmtree(self.home / f"{number:04d}", ignore_errors=True)
        book("orpheus").drop(number)

    # -- the work itself ---------------------------------------------------------------------------------------------------

    def _work(self, step: Step) -> dict:
        """Do a job of the queue.

        Args:
            step (Step): The job.

        Returns:
            dict: ``say`` for the announcement.

        Raises:
            GiveUp: When trying again wouldn't help.
        """
        n, b = int(step.data["work"]), book("orpheus")
        try:
            w = self.work(n)
        except ValueError as exc:
            raise GiveUp(str(exc)) from exc
        if w["state"] == "stopped":
            raise GiveUp("It was stopped")
        b.change(n, state="making")
        try:
            out = self._makers[w["what"]](step, w)
            self._hush.on = n in self._watched
        except ValueError as exc:
            self._hush.on = n in self._watched
            b.change(n, state="failed", step="failed", note=str(exc))
            raise GiveUp(str(exc)) from exc
        except Halted:
            b.change(n, state="stopped", step="stopped")
            raise
        except Exception as exc:
            logger.exception("The work %s failed.", n)
            b.change(n, state="failed", step="failed", note="Something went wrong in the studio; the log has the details")
            raise GiveUp("something went wrong in the studio; the log has the details") from exc
        by = list(dict.fromkeys(out["by"]))
        b.change(n, name=(out.get("title") or w["name"])[:80], state="ready", done=100, step="ready", files=out["files"], by=by, note=out.get("note", ""), lyrics=out.get("lyrics") or w.get("lyrics") or "", seconds=out.get("seconds", 0))
        for p in self.folder(n).glob("part*.mp4"):
            p.unlink(missing_ok=True)
        return {"say": f"Your {KINDS[w['what']]} \"{out.get('title') or w['name']}\" is ready. {out.get('note', '')} Open /studio, or say \"show my works\".".replace("  ", " "), "work": n}

    def _file(self, step: Step, w: dict) -> dict:
        """Any other file (``forge``).

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.
        """
        at, own = self.folder(w["id"]), ""
        if (at / "text.txt").is_file():
            own = (at / "text.txt").read_text(encoding="utf-8")
        o = forge.order(w["wish"], at, own, str(w.get("sort") or ""), Path(w["picture"]) if w.get("picture") else None, w["id"], bool(w.get("own")))
        o.tell = lambda done, what: self._tell(step, w, done, what)
        files = forge.make(o)
        return {"title": o.title or w["name"], "files": [p.name for p in files], "by": [x for x in o.by if x], "note": " ".join(o.note)}

    def _tell(self, step: Step, w: dict, done: int, what: str) -> None:
        """Say how far a work is, and stop here when it was cancelled.

        Args:
            step (Step): The job.
            w (dict): The work.
            done (int): Per cent.
            what (str): What is being done.
        """
        step.alive()
        book("orpheus").change(w["id"], done=done, step=what)

    def _words(self, w: dict) -> dict:
        """The words of a song.

        Args:
            w (dict): The work.

        Returns:
            dict: ``title``, ``lyrics`` and ``by``.
        """
        if w.get("lyrics"):
            return {"title": w["name"], "lyrics": w["lyrics"], "by": ""}
        lines = max(6, min(36, int(w["seconds"] / 4.2)))
        lang = w.get("lang") or "english"
        d, by = creative.write_json(
            f"Write an original song. Wish: {w['wish']}\nLanguage: {lang}{' (in Latin letters is fine for Hinglish only; otherwise use its own script)' if lang != 'english' else ''}. Kind of music: {w.get('style') or 'whatever fits'}. About {lines} short sung lines in all.\n"
            "Give it one strong picture that runs through it, concrete details instead of worn-out phrases, natural rhymes, and a chorus one can sing at once. Don't quote or imitate an existing song.\n"
            'Form: {"title": "...", "lyrics": "[Verse 1]\\n...\\n\\n[Chorus]\\n...\\n\\n[Verse 2]\\n...\\n\\n[Chorus]\\n..."}', lambda x: len(str(x["lyrics"]).split()) > 12 and bool(x["title"]))
        return {"title": str(d["title"])[:80], "lyrics": str(d["lyrics"]).strip(), "by": by}

    def _sing(self, tags: str, lyrics: str, seconds: float, out: Path) -> str:
        """Let ACE-Step sing or play.

        Args:
            tags (str): The kind of music, the singer and the mood.
            lyrics (str): The words; ``[instrumental]`` for none.
            seconds (float): How long.
            out (Path): The file to write.

        Returns:
            str: Who made it.

        Raises:
            ValueError: When it can't today.
        """
        hub.need("hfspaces")
        space = str((creative.setting("spaces") or {}).get("song") or "victor/ace-step-jam")
        got = spaces.call(space, "generate", prompt=tags, lyrics=lyrics, audio_duration=float(seconds), timeout=900)
        said = got[0] if got else ""
        if isinstance(said, str) and said.lstrip().startswith("{"):
            said = json.loads(said).get("audio") or ""
        data = base64.b64decode(said.split(",", 1)[1]) if isinstance(said, str) and said.startswith("data:") else spaces.file_of(space, said)
        if not data or len(data) < 20_000:
            raise ValueError("The Space for songs gave no sound")
        out.write_bytes(data)
        if length(out) < 4:
            raise ValueError("The Space for songs gave no sound that can be played")
        return "ACE-Step 1.5 on Hugging Face"

    def _record(self, step: Step, w: dict, sung: dict) -> dict:
        """Sing a song, or speak its words over the own band when no singer is free.

        Args:
            step (Step): The job.
            w (dict): The work.
            sung (dict): Its title and words.

        Returns:
            dict: ``file``, ``by``, ``note`` and ``times`` of the lines, when they are known.
        """
        at = self.folder(w["id"])
        singer = SINGERS.get(w.get("singer") or "", "expressive vocals")
        tags = ", ".join(x for x in (w.get("style") or compose.style_of(w["wish"]), singer, w.get("mood") or "", w.get("lang") or "english") if x)

        def go() -> dict:
            """Make it.

            Returns:
                dict: A dictionary with ``file``, ``by``, ``note`` and ``times``.
            """
            raw = at / "song.wav"
            try:
                by = self._sing(tags, sung["lyrics"], w["seconds"], raw)
                return {"file": str(raw), "by": [by], "note": "", "times": []}
            except (ValueError, KeyError, TypeError) as exc:
                logger.info("No singer: %s", exc)
                why = str(exc).rstrip(".") if isinstance(exc, ValueError) else "The Space for songs answered in a form I don't know"
            band = at / "band.wav"
            lines = [x.strip() for x in sung["lyrics"].splitlines() if x.strip() and not x.strip().startswith("[")]
            made = compose.play(f"{w.get('style') or ''} {w['wish']}", max(w["seconds"], 20), band, w["id"])
            bar, t, rows, args, f = 240 / made["bpm"], 240 / made["bpm"] * 2, [], [], []
            who = "young woman" if (w.get("singer") or "") in ("female", "soprano", "mezzo", "alto") else "young man" if w.get("singer") in ("male", "tenor", "rap") else "deep" if w.get("singer") in ("bass", "baritone") else "young woman"
            by = [f"my own band ({made['style']}, {made['bpm']} bpm)"]
            for i, line in enumerate(lines):
                p = at / f"line{i}.mp3"
                try:
                    said = voices.speak(line, p, who, w.get("lang") or "english")
                except ValueError as exc:
                    return {"file": str(band), "by": by, "note": f"No singer and no voice was free ({why}; {exc}), so this is the music alone. The words are saved beside it.", "times": []}
                by.append(said)
                d = length(p)
                if t + d > w["seconds"] - 1:
                    break
                rows.append((t, t + d, line))
                args += ["-i", str(p)]
                f.append(f"[{i + 1}:a]aresample=44100,aformat=channel_layouts=stereo,aecho=0.8:0.5:{int(15000 / made['bpm'])}:0.22,adelay={int(t * 1000)}:all=1[v{i}]")
                t += max(1, -(-(d + 0.15) // (bar / 2))) * bar / 2                 # the next line begins on the beat
            run(["-i", str(band), *args, "-filter_complex", ";".join([*f, "[0:a]volume=0.55[b]", "[b]" + "".join(f"[v{i}]" for i in range(len(rows))) + f"amix=inputs={len(rows) + 1}:normalize=0:duration=first,alimiter=limit=0.95[a]"]), "-map", "[a]", str(raw)])
            return {"file": str(raw), "by": by, "note": f"No singer was free ({why}), so the words are spoken on the beat over my own band. Say \"make that song again\" to try once more.", "times": rows}
        return step.once("sing", go)

    def _finish_sound(self, raw: Path, out: Path, title: str, cover: Optional[Path] = None) -> None:
        """Make an mp3 with a title and a cover.

        Args:
            raw (Path): The sound.
            out (Path): The mp3.
            title (str): Its title.
            cover (Optional[Path]): A picture. Optional.
        """
        name = re.sub(r"[\r\n]+", " ", title)
        pic = ["-i", str(cover), "-map", "0:a", "-map", "1:v", "-c:v", "mjpeg", "-disposition:v", "attached_pic", "-id3v2_version", "3"] if cover else []
        run(["-i", str(raw), *pic, "-af", "loudnorm=I=-14:TP=-1.0", "-ar", "44100", "-b:a", "192k", "-metadata", f"title={name}", "-metadata", "artist=Hestia (Orpheus)", "-metadata", "comment=Made with AI", str(out)])

    def _song(self, step: Step, w: dict) -> dict:
        """A song with a singer.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: ``title``, ``files``, ``by``, ``note``, ``lyrics`` and ``seconds``.
        """
        at = self.folder(w["id"])
        self._tell(step, w, 5, "writing the words")
        sung = step.once("words", lambda: self._words(w))
        self._tell(step, w, 25, "singing; that can take a few minutes")
        rec = self._record(step, w, sung)
        self._tell(step, w, 80, "painting the cover")
        cover = at / "cover.jpg"
        painter = step.once("cover", lambda: pictures.picture(f"Album cover without letters: {sung['title']}. {subject(w['wish'])}", cover, look=pictures.look_of(w["wish"], "minimal"), shape="square"))
        self._finish_sound(Path(rec["file"]), at / "song.mp3", sung["title"], cover)
        (at / "words.txt").write_text(f"{sung['title']}\n\n{sung['lyrics']}\n", encoding="utf-8")
        return {"title": sung["title"], "files": ["song.mp3", "cover.jpg", "words.txt"], "by": [x for x in (sung["by"], *rec["by"], painter) if x], "note": rec["note"], "lyrics": sung["lyrics"], "seconds": length(at / "song.mp3"), "times": rec["times"], "raw": rec["file"]}

    def _music(self, step: Step, w: dict) -> dict:
        """Music without words.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.
        """
        at = self.folder(w["id"])
        self._tell(step, w, 10, "playing")

        def go() -> list:
            """Make it.

            Returns:
                list: Who made it, and a note.
            """
            try:
                return [self._sing(f"{w['wish']}, {w.get('style') or ''}, instrumental, no vocals", "[instrumental]", w["seconds"], at / "music.wav"), ""]
            except (ValueError, KeyError, TypeError) as exc:
                why = str(exc).rstrip(".") if isinstance(exc, ValueError) else "the Space for music has changed"
                m = compose.play(f"{w.get('style') or ''} {w['wish']}", w["seconds"], at / "music.wav", w["id"])
                return [f"my own band ({m['style']}, {m['bpm']} bpm, {m['key']} {m['scale']})", f"My own band played it, because: {why}."]
        by, note = step.once("play", go)
        self._finish_sound(at / "music.wav", at / "music.mp3", w["name"])
        return {"title": w["name"], "files": ["music.mp3"], "by": [by], "note": note, "seconds": length(at / "music.mp3")}

    def _picture(self, step: Step, w: dict) -> dict:
        """Paint the wanted pictures.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.
        """
        at = self.folder(w["id"])
        self._tell(step, w, 20, "painting")
        n = max(1, min(4, int(w.get("many") or 1)))
        by = [step.once(f"pic{i}", lambda i=i: pictures.picture(w["wish"], at / f"picture{i + 1}.jpg", look=w.get("look") or "cinematic", shape=w.get("shape") or "wide")) for i in range(n)]
        mine = "my own brush" in by
        return {"title": w["name"], "files": [f"picture{i + 1}.jpg" for i in range(n)], "by": by, "note": "No picture service answered, so I painted a simple landscape in its colours." if mine else ""}

    # -- films ---------------------------------------------------------------------------------------------------------------

    def _move(self, still: Path, what: str, seconds: float, size: tuple[int, int], out: Path) -> str:
        """Let a picture move, on Hugging Face.

        Args:
            still (Path): The picture; one that was made here.
            what (str): What happens.
            seconds (float): How long, at most five.
            size (tuple[int, int]): Width and height of the film.
            out (Path): The mp4 to write.

        Returns:
            str: Who made it.

        Raises:
            ValueError: When it can't today.
        """
        hub.need("hfspaces")
        mine, why = creative.setting("spaces") or {}, "No Space for moving pictures answered"
        d, k = min(5.0, max(2.0, seconds)), 704 / max(size)
        for space, end, name in ((str(mine.get("video") or "Lightricks/ltx-video-distilled"), "image_to_video", "LTX-Video on Hugging Face"), (str(mine.get("video2") or "zerogpu-aoti/wan2-2-fp8da-aoti-faster"), "generate_video", "Wan 2.2 on Hugging Face")):
            try:
                pic = spaces.upload(space, still)
                got = spaces.call(space, end, prompt=what, input_image_filepath=pic, input_image=pic, mode="image-to-video", duration_ui=d, duration_seconds=d, width_ui=int(size[0] * k) // 32 * 32, height_ui=int(size[1] * k) // 32 * 32, timeout=600)
                data = spaces.file_of(space, got[0])
                if data and len(data) > 10_000:
                    out.write_bytes(data)
                    if length(out) > 0.5:
                        return name
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                why = str(exc) if isinstance(exc, ValueError) else why
                logger.info("No clip from %s: %s", space, why)
                if "used up" in why:
                    break
        raise ValueError(why)

    def _shots(self, step: Step, w: dict, shows: list[str], look: str, size: tuple[int, int], shape: str, moves: Optional[list[float]] = None) -> tuple[list[Path], list[str]]:
        """Pictures for the scenes, and clips for as many as the free computing time allows.

        Args:
            step (Step): The job.
            w (dict): The work.
            shows (list[str]): What each scene shows.
            look (str): Of ``pictures.LOOKS``.
            size (tuple[int, int]): Width and height.
            shape (str): Of ``pictures.SHAPES``.
            moves (Optional[list[float]]): How long each scene is. Optional.

        Returns:
            tuple[list[Path], list[str]]: A picture or clip for each, and who made them.
        """
        at, out, by = self.folder(w["id"]), [], []
        for i, show in enumerate(shows):
            self._tell(step, w, 25 + int(45 * i / len(shows)), f"painting picture {i + 1} of {len(shows)}")
            p = at / f"scene{i + 1}.jpg"
            by.append(step.once(f"pic{i}", lambda p=p, show=show: pictures.picture(show, p, look=look, shape=shape)))
            out.append(p)
        clips = int(creative.setting("clips", 2)) if creative.setting("cloud", True) and hub.ready("hfspaces") else 0
        order = [0, len(shows) // 2, len(shows) - 1, 1, 2][:max(0, clips)]
        for i in dict.fromkeys(o for o in order if o < len(shows)):
            self._tell(step, w, 72, "letting a picture move; that can take minutes")
            c = at / f"clip{i + 1}.mp4"

            def go(i: int = i, c: Path = c) -> str:
                """Make one clip.

                Args:
                    i (int): The scene.
                    c (Path): The file.

                Returns:
                    str: Who made it, or "-" when nobody could.
                """
                try:
                    return self._move(at / f"scene{i + 1}.jpg", shows[i], moves[i] if moves else 5, size, c)
                except ValueError as exc:
                    return f"- {exc}"
            who = step.once(f"clip{i}", go)
            if who.startswith("-"):
                break
            by.append(who)
            out[i] = c
        return out, by

    def _plan(self, w: dict) -> dict:
        """The plan of a film: from one of Metis's scripts, or newly written.

        Args:
            w (dict): The work.

        Returns:
            dict: ``title``, ``music``, ``cast`` (name to look and voice), ``scenes`` with ``show`` and ``say``, and ``by``.
        """
        if w.get("script"):
            s = self.script(w["script"])
            if s:
                return {**s, "by": s.get("by") or ""}
        many = max(4, min(14, round(w["seconds"] / 9)))
        d, by = creative.write_json(
            f"You write short films that are told with pictures and a few spoken lines. Wish: {w['wish']}\nSpoken language: {w.get('lang') or 'english'}. {many} scenes, each about 9 seconds: at most 22 spoken words in a scene.\n"
            "Give it a beginning that makes curious, a turn, and an ending with a surprise that follows from what was seen. Show, don't explain. Original figures only.\n"
            "\"show\" is in English and describes one picture completely: place, light, who is there and how they look, what they do. \"who\" is \"narrator\" or a name from the cast.\n"
            'Form: {"title": "...", "music": "mood and instruments", "cast": {"Mira": {"look": "small girl, yellow raincoat, short black hair", "voice": "girl"}}, "scenes": [{"show": "...", "say": [{"who": "narrator", "words": "..."}]}]}\n'
            f"\"voice\" is one of: {', '.join(ACTORS)}.", good_plan)
        return {**d, "by": by}

    def _film(self, step: Step, w: dict) -> dict:
        """A short film with voices, music and subtitles.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.
        """
        at, shape, lang = self.folder(w["id"]), w.get("shape") or "wide", w.get("lang") or "english"
        size, look = pictures.SHAPES[shape], w.get("look") or "cinematic"
        self._tell(step, w, 4, "writing the story")
        plan = step.once("plan", lambda: self._plan(w))
        title, cast = str(plan["title"])[:80], {str(k).lower(): v for k, v in (plan.get("cast") or {}).items() if isinstance(v, dict)}
        by, spoken, notes = [plan["by"]], [], []
        self._tell(step, w, 12, "speaking the parts")
        for i, s in enumerate(plan["scenes"]):
            row = []
            for j, line in enumerate(says(s)):
                who = str(line.get("who") or "narrator").lower()
                p = at / f"voice{i + 1}-{j + 1}.mp3"
                a = voices.actor(str(cast.get(who, {}).get("voice") or who))

                def go(p: Path = p, a: str = a, line: dict = line) -> list:
                    """Speak one line.

                    Args:
                        p (Path): The file.
                        a (str): The actor.
                        line (dict): The words.

                    Returns:
                        list: Who spoke, and for how long; nobody and a reading time without a voice.
                    """
                    try:
                        said = voices.speak(str(line["words"]), p, a, lang)
                        return [said, length(p)]
                    except ValueError as exc:
                        logger.info("No voice: %s", exc)
                        return ["", max(2.0, len(str(line["words"]).split()) * 0.42)]
                said, d = step.once(f"voice{i}-{j}", go)
                by.append(said)
                row.append((p if said else None, d, str(line["words"])))
            spoken.append(row)
        if any(x[0] is None for r in spoken for x in r):
            notes.append("No voice was free, so the words are only written.")
        long = [max(3.5, sum(d + 0.35 for _, d, _ in r) + 0.9) for r in spoken]
        shows = [f"{s['show']} {looks(s['show'], cast)}".strip() for s in plan["scenes"]]
        shots, who = self._shots(step, w, shows, look, size, shape, long)
        by += who
        self._tell(step, w, 80, "playing the music")
        total = sum(long) + 6.5

        def play() -> str:
            """Music for under the film.

            Returns:
                str: Who played it.
            """
            compose.play(f"cinematic film scene {plan.get('music') or ''}", min(total, 180), at / "music.wav", w["id"])
            return "music by my own band"
        by.append(step.once("music", play))
        self._tell(step, w, 85, "cutting the film")
        parts, sounds, subs, t = [at / "part000.mp4"], [], [], 3.5
        shown = film.scene(at / "scene1.jpg", 3.5, parts[0], size, title=title, small="A film by Hestia, made with AI", move=0)
        burn = w.get("captions", True)
        for i, (row, d, shot) in enumerate(zip(spoken, long, shots), 1):
            step.alive()
            q, caps = 0.45, []
            for p, s, words in row:
                if p:
                    sounds.append((t + q, p))
                caps.append((q, q + s + 0.25, words))
                subs.append((t + q, t + q + s + 0.25, words))
                q += s + 0.35
            parts.append(at / f"part{i:03d}.mp4")
            shown &= film.scene(shot, d, parts[-1], size, captions=caps if burn else (), move=i)
            t += d
        parts.append(at / "part999.mp4")
        shown &= film.scene(at / f"scene{len(shots)}.jpg", 3.0, parts[-1], size, title={"hindi": "समाप्त"}.get(lang, "The End"), move=1)
        film.join(parts, at / "film.mp4", voices=sounds, music=at / "music.wav", title=title)
        film.subtitles(subs, at / "film.srt")
        shutil.copyfile(at / "scene1.jpg", at / "cover.jpg")
        (at / "script.json").write_text(json.dumps({k: v for k, v in plan.items() if k != "by"}, ensure_ascii=False, indent=1), encoding="utf-8")
        if not shown:
            notes.append("This computer has no font for that script, so the words are in the subtitle file beside the film.")
        if any(x == "my own brush" for x in by):
            notes.append("Some pictures are simple ones of mine, because no picture service answered.")
        return {"title": title, "files": ["film.mp4", "cover.jpg", "film.srt", "script.json"], "by": [x for x in by if x], "note": " ".join(notes), "seconds": length(at / "film.mp4")}

    def _heard(self, song: Path) -> list[tuple[float, float, str]]:
        """When which words are sung, from Whisper at Groq.

        Args:
            song (Path): A song that was made here.

        Returns:
            list[tuple[float, float, str]]: Begin, end and words; empty without a key.
        """
        if not hub.ready("groq") or not creative.setting("cloud", True):
            return []
        try:
            with song.open("rb") as f:
                d = hub.get("groq", "https://api.groq.com/openai/v1/audio/transcriptions", files={"file": (song.name, f, "audio/mpeg")}, form={"model": "whisper-large-v3-turbo", "response_format": "verbose_json"}, ttl=0, timeout=90)
            return [(float(s["start"]), float(s["end"]), str(s["text"]).strip()) for s in d["segments"]]
        except (ValueError, KeyError, TypeError) as exc:
            logger.info("The song couldn't be listened to: %s", type(exc).__name__)
            return []

    def _clip(self, step: Step, w: dict) -> dict:
        """A music video: to a song that is there, or to a new one.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.

        Raises:
            ValueError: When the song is gone.
        """
        at, shape = self.folder(w["id"]), w.get("shape") or "wide"
        size, look, by, note = pictures.SHAPES[shape], w.get("look") or "cinematic", [], ""
        if w.get("song"):
            old = self.work(int(w["song"]))
            src = self.folder(old["id"]) / next((f for f in old["files"] if f.endswith(".mp3")), "song.mp3")
            if not src.exists():
                raise ValueError("The song's file is gone")
            title, lyrics, times = old["name"], old.get("lyrics") or "", []
            shutil.copyfile(src, at / "song.mp3")
        else:
            made = self._song(step, w)
            title, lyrics, times, by, note = made["title"], made["lyrics"], [tuple(x) for x in made["times"]], made["by"], made["note"]
        total = length(at / "song.mp3")
        lines = [x.strip() for x in lyrics.splitlines() if x.strip() and not x.strip().startswith("[")]
        guessed = False
        if lines and not times:
            times = [tuple(x) for x in step.once("heard", lambda: self._heard(at / "song.mp3"))]
        if lines and not times:
            gap, guessed = (total * 0.9) / len(lines), True
            times = [(total * 0.06 + i * gap, total * 0.06 + (i + 1) * gap - 0.1, x) for i, x in enumerate(lines)]
        many = max(4, min(12, round(total / 8)))
        self._tell(step, w, 22, "thinking up the pictures")

        def think() -> list:
            """What the pictures show.

            Returns:
                list: The pictures, and who thought them up.
            """
            try:
                d, who = creative.write_json(f"Think up a music video for this song, \"{title}\". {many} pictures that tell one small story in order, with the same main figure and place, following the words.\nWords:\n{lyrics[:1800] or w['wish']}\n"
                                             'Each picture is described completely in English: place, light, figure and how it looks, what happens. Form: {"pictures": ["...", "..."]}', lambda x: len(x["pictures"]) >= 3 and all(isinstance(p, str) for p in x["pictures"]))
                return [[str(p) for p in d["pictures"]][:many], who]
            except ValueError:
                return [[f"{w['wish']}: {x}" for x in (lines[::max(1, len(lines) // many)] or [title] * many)][:many], ""]
        shows, who = step.once("pictures", think)
        d = total / len(shows)
        shots, painters = self._shots(step, w, shows, look, size, shape, [d] * len(shows))
        by += [who, *painters]
        self._tell(step, w, 85, "cutting to the music")
        parts, fine = [], True
        for i, shot in enumerate(shots):
            step.alive()
            a = i * d
            caps = [(s - a, e - a, x) for s, e, x in times if s < a + d and e > a]
            parts.append(at / f"part{i:03d}.mp4")
            fine &= film.scene(shot, d, parts[-1], size, captions=caps, move=i, fade=0.4 if i in (0, len(shots) - 1) else 0.0)
        film.join(parts, at / "video.mp4", music=at / "song.mp3", title=title)
        film.subtitles(times, at / "video.srt")
        shutil.copyfile(at / "scene1.jpg", at / "cover.jpg")
        if guessed:
            note += " The words are spread evenly over the song; with a Groq key I listen to it and place them right."
        if not fine:
            note += " This computer has no font for that script, so the words are in the subtitle file."
        return {"title": title, "files": ["video.mp4", "cover.jpg", "song.mp3", "video.srt"], "by": [x for x in by if x], "note": note.strip(), "lyrics": lyrics, "seconds": length(at / "video.mp4")}

    # -- books and comics -------------------------------------------------------------------------------------------------------

    def _book(self, step: Step, w: dict) -> dict:
        """An audiobook, a radio play or a conversation: a text of yours, or a new one.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.
        """
        at, lang = self.folder(w["id"]), w.get("lang") or "english"
        own, by, title = at / "text.txt", [], w["name"]
        self._tell(step, w, 5, "writing")
        if own.exists():                                          # a text of yours is only read, by one voice; nobody else sees it but the voice
            rows = [{"who": "", "voice": w.get("voice") or "narrator", "words": p} for p in voices.pieces(own.read_text(encoding="utf-8"), 1500)]
        else:
            words = int(min(1500, w["seconds"] * 2.3))

            def go() -> dict:
                """Write it.

                Returns:
                    dict: Title, lines and who wrote them.
                """
                d, who = creative.write_json(f"Write {'a lively conversation between two hosts of a podcast' if w.get('talk') else 'a radio play with a narrator and a few figures'}. Wish: {w['wish']}\nLanguage: {lang}. About {words} words in all, in short spoken lines. Original figures only.\n"
                                             f"\"voice\" is one of: {', '.join(ACTORS)}; the same figure always has the same voice.\n"
                                             'Form: {"title": "...", "lines": [{"who": "Narrator", "voice": "narrator", "words": "..."}]}', lambda x: len(x["lines"]) >= 4 and all(str(r["words"]).strip() for r in x["lines"]))
                return {"title": str(d["title"]), "lines": d["lines"], "by": who}
            d = step.once("text", go)
            rows, title = d["lines"], d["title"][:80]
            by.append(d["by"])
        files = []
        for i, r in enumerate(rows):
            self._tell(step, w, 10 + int(80 * i / len(rows)), f"speaking part {i + 1} of {len(rows)}")
            p = at / f"line{i:04d}.mp3"
            by.append(step.once(f"line{i}", lambda p=p, r=r: voices.speak(str(r["words"]), p, voices.actor(str(r.get("voice") or r.get("who") or "")), voices.language(str(r["words"]), lang), play=bool(w.get("play")))))
            files.append(p)
        plan = at / "lines.txt"
        run(["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.4", "-b:a", "160k", str(at / "gap.mp3")])
        plan.write_text("".join(f"file '{p.name}'\nfile 'gap.mp3'\n" for p in files), encoding="utf-8")
        run(["-f", "concat", "-safe", "0", "-i", str(plan), "-ac", "2", str(at / "all.wav")])
        cover = at / "cover.jpg"
        if own.exists():
            pictures.paint(title, pictures.SHAPES["square"], w["id"]).save(cover, quality=90)
        else:
            by.append(step.once("cover", lambda: pictures.picture(f"Book cover without letters: {title}. {subject(w['wish'])}", cover, look="storybook", shape="square")))
            (at / "words.txt").write_text(title + "\n\n" + "\n".join(f"{r.get('who') or 'Narrator'}: {r['words']}" for r in rows) + "\n", encoding="utf-8")
        self._finish_sound(at / "all.wav", at / "audio.mp3", title, cover)
        for p in (*files, at / "all.wav", at / "gap.mp3", plan):
            p.unlink(missing_ok=True)
        return {"title": title, "files": ["audio.mp3", "cover.jpg"] + ([] if own.exists() else ["words.txt"]), "by": by, "note": "", "seconds": length(at / "audio.mp3")}

    def _comic(self, step: Step, w: dict) -> dict:
        """A comic page.

        Args:
            step (Step): The job.
            w (dict): The work.

        Returns:
            dict: As for a song.
        """
        from PIL import Image, ImageDraw
        at = self.folder(w["id"])
        many = max(3, min(6, int(w.get("many") or 4)))
        self._tell(step, w, 5, "writing the panels")

        def go() -> dict:
            """Write it.

            Returns:
                dict: The plan and who wrote it.
            """
            d, who = creative.write_json(f"Write a comic page with {many} panels and a punch line. Wish: {w['wish']}\nLanguage of the words: {w.get('lang') or 'english'}. Original figures only. \"show\" is in English and describes the panel completely, each time with how the figures look. \"words\" are at most 14 words: a line somebody says, or the narrator.\n"
                                         'Form: {"title": "...", "panels": [{"show": "...", "words": "..."}]}', lambda x: len(x["panels"]) >= 3 and all(p["show"] for p in x["panels"]))
            return {"title": str(d["title"])[:80], "panels": d["panels"][:many], "by": who}
        plan = step.once("plan", go)
        look = w.get("look") or "comic"
        by, n = [plan["by"]], len(plan["panels"])
        for i, p in enumerate(plan["panels"]):
            self._tell(step, w, 10 + int(80 * i / n), f"drawing panel {i + 1} of {n}")
            by.append(step.once(f"pic{i}", lambda i=i, p=p: pictures.picture(str(p["show"]), at / f"panel{i + 1}.jpg", look=look, shape="square")))
        side, gap, head, foot = 700, 24, 120, 110
        rows = -(-n // 2)
        page = Image.new("RGB", (2 * side + 3 * gap, head + rows * (side + foot + gap) + gap), (250, 246, 236))
        d = ImageDraw.Draw(page)
        f = film.font(64, plan["title"], True)
        if f:
            d.text((gap + 6, 24), plan["title"], font=f, fill=(24, 24, 28))
        for i, p in enumerate(plan["panels"]):
            wide = i == n - 1 and n % 2
            x, y, wd = gap + (i % 2) * (side + gap), head + (i // 2) * (side + foot + gap), 2 * side + gap if wide else side
            page.paste(pictures.fit((at / f"panel{i + 1}.jpg").read_bytes(), (wd, side)), (x, y))
            d.rectangle((x, y, x + wd, y + side + foot), outline=(24, 24, 28), width=4)
            words = str(p.get("words") or "")
            g = film.font(30, words)
            if g:
                for k, line in enumerate(film.wrap(d, words, g, wd - 36)[:3]):
                    d.text((x + 18, y + side + 6 + k * 34), line, font=g, fill=(24, 24, 28))
        page.save(at / "comic.png")
        for i in range(n):
            (at / f"panel{i + 1}.jpg").unlink(missing_ok=True)
        return {"title": plan["title"], "files": ["comic.png"], "by": by, "note": ""}


def says(scene: dict) -> list[dict]:
    """The spoken lines of a scene.

    Args:
        scene (dict): Of a plan.

    Returns:
        list[dict]: Each with ``who`` and ``words``; a plain sentence belongs to the narrator.
    """
    s = scene.get("say") or []
    rows = [{"who": "narrator", "words": s}] if isinstance(s, str) else [x if isinstance(x, dict) else {"who": "narrator", "words": str(x)} for x in s]
    return [r for r in rows if str(r.get("words") or "").strip()]


def good_plan(d: Any) -> bool:
    """Whether a plan can be filmed.

    Args:
        d (Any): The model's answer.

    Returns:
        bool: True if so.
    """
    return bool(d["title"]) and len(d["scenes"]) >= 3 and all(isinstance(s["show"], str) and s["show"].strip() for s in d["scenes"]) and any(says(s) for s in d["scenes"])


def looks(show: str, cast: dict) -> str:
    """How the figures of a scene look, so that they stay the same from picture to picture.

    Args:
        show (str): The scene.
        cast (dict): Names in small letters with ``look``.

    Returns:
        str: A sentence, or "".
    """
    rows = [f"{k.title()}: {v['look']}" for k, v in cast.items() if v.get("look") and re.search(rf"\b{re.escape(k)}\b", show, re.I)]
    return "; ".join(rows) + "." if rows else ""


def told(w: dict) -> str:
    """A work in a line.

    Args:
        w (dict): Its record.

    Returns:
        str: What it is and how far.
    """
    if w["state"] == "ready":
        t = f", {int(w['seconds'] // 60)}:{int(w['seconds'] % 60):02d}" if w.get("seconds") else ""
        return f"\"{w['name']}\" ({KINDS[w['what']]}{t}), by {listed(w['by']) or 'me'}"
    return f"\"{w['name']}\" ({KINDS[w['what']]}): {w['step']}" + (f", {w['done']} %" if w["state"] == "making" else "") + (f": {w['note']}" if w["state"] == "failed" else "")


def after(kind: str) -> str:
    """How long a kind of work takes, roughly.

    Args:
        kind (str): Of ``KINDS``.

    Returns:
        str: Words.
    """
    return {"file": "up to a minute or two", "picture": "about a minute", "music": "a few minutes", "song": "a few minutes", "book": "a few minutes", "comic": "a few minutes"}.get(kind, "ten minutes or more, because free pictures come one at a time")


def since(t: float) -> str:
    """How long ago something was.

    Args:
        t (float): Seconds since 1970.

    Returns:
        str: Words.
    """
    m = int((time.time() - t) / 60)
    return "just now" if m < 1 else plural(m, "minute") + " ago" if m < 60 else plural(m // 60, "hour") + " ago" if m < 1440 else plural(m // 1440, "day") + " ago"
