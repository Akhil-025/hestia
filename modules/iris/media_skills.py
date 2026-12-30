"""
modules/iris/media_skills.py

Understands longer media on this computer: writes down meetings with who said what, summarises videos, looks at the screen
when you ask, and reads tables, drawings and handwriting from pictures. Nothing is uploaded; a picture of the screen is
deleted as soon as it is read.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from core.book import book
from core.local_files import need, new
from core.skills import Skills, listed, plural

logger = logging.getLogger(__name__)
SKILLS = Skills("iris")
SOUND = (".mp3", ".wav", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma")
FILM = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v")
PICTURE = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic")
_model: dict[str, Any] = {}


def sound(path: Path) -> np.ndarray:
    """The sound of a recording or video.

    Args:
        path (Path): The file.

    Returns:
        np.ndarray: 16 kHz, one channel, -1 to 1.

    Raises:
        ValueError: When nothing here can decode it.
    """
    try:
        from faster_whisper.audio import decode_audio
        return decode_audio(str(path), sampling_rate=16000)
    except ImportError:
        pass
    if shutil.which("ffmpeg"):
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], capture_output=True, timeout=1800)
        if b"does not contain any stream" in r.stderr:
            raise ValueError("It has no sound")
        if r.returncode == 0 and r.stdout:
            return np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768
    if path.suffix.lower() == ".wav":
        with wave.open(str(path)) as w:
            if w.getsampwidth() == 2:
                x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32).reshape(-1, w.getnchannels()).mean(1) / 32768
                n = int(len(x) * 16000 / w.getframerate())
                return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    raise ValueError("I can't open that recording. Install ffmpeg, or the voice packages (requirements.txt)")


def hear(audio: np.ndarray, size: str = "small", lang: Optional[str] = None) -> list[dict]:
    """Speech to text on this computer.

    Args:
        audio (np.ndarray): The sound.
        size (str): The Whisper model. Defaults to ``'small'``.
        lang (Optional[str]): Language code; found out when omitted. Optional.

    Returns:
        list[dict]: ``start``, ``end`` and ``text``.

    Raises:
        ValueError: Without the voice packages.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise ValueError("Writing down speech needs the voice packages: pip install faster-whisper") from None
    if size not in _model:
        try:
            _model[size] = WhisperModel(size, device="auto", compute_type="int8")
        except Exception as exc:
            raise ValueError(f"I can't load the speech model {size}; it is downloaded once and needs the internet for that ({type(exc).__name__})") from exc
    segs, _ = _model[size].transcribe(audio, language=lang, vad_filter=True, word_timestamps=False)
    return [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()} for s in segs if s.text.strip()]


def who(audio: np.ndarray, segs: list[dict], known: Optional[Callable[[np.ndarray], str]] = None, most: int = 8) -> list[str]:
    """Which voice says each part, by grouping voices that sound alike.

    Args:
        audio (np.ndarray): The sound, 16 kHz.
        segs (list[dict]): From ``hear``.
        known (Optional[Callable[[np.ndarray], str]]): Names a voice you taught Hestia, or returns nothing. Optional.
        most (int): The most people. Defaults to ``8``.

    Returns:
        list[str]: One name for each part, such as "Speaker 1".
    """
    from core.speaker_id import voiceprint
    vec, at = [], []
    for i, s in enumerate(segs):
        if s["end"] - s["start"] >= 1.2:
            v = voiceprint(audio[int(s["start"] * 16000):int(s["end"] * 16000)])
            if v is not None and np.isfinite(v).all():
                vec.append(v)
                at.append(i)
    if len(vec) < 2:
        return ["Speaker 1"] * len(segs)
    x = np.array(vec)
    x = (x - x.mean(0)) / (x.std(0) + 1e-9)
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.metrics import silhouette_score
    tree, best, group = linkage(x, "ward"), 0.12, np.ones(len(x), int)              # one voice unless several fit clearly better
    for k in range(2, min(most, len(x) - 1) + 1):
        g = fcluster(tree, k, "maxclust")
        if len(set(g)) > 1 and (s := silhouette_score(x, g)) > best + 0.02:
            best, group = s, g
    name: dict[int, str] = {}
    for g in dict.fromkeys(group):
        own = ""
        if known:
            parts = [audio[int(segs[at[j]]["start"] * 16000):int(segs[at[j]]["end"] * 16000)] for j in np.where(group == g)[0][:12]]
            own = known(np.concatenate(parts)) or ""
        name[int(g)] = own if own and own not in name.values() else f"Speaker {len(name) + 1}"
    out: list[str] = [""] * len(segs)
    for j, i in enumerate(at):
        out[i] = name[int(group[j])]
    for i in range(len(segs)):                                                    # short remarks belong to the nearest known part
        if not out[i]:
            near = min(at, key=lambda k: min(abs(segs[k]["start"] - segs[i]["end"]), abs(segs[i]["start"] - segs[k]["end"])))
            out[i] = out[near] if near in at else "Speaker 1"
    return out


def clock(s: float) -> str:
    """Seconds as a time.

    Args:
        s (float): Seconds.

    Returns:
        str: Such as "1:02:07".
    """
    h, r = divmod(int(s), 3600)
    return f"{h}:{r // 60:02d}:{r % 60:02d}" if h else f"{r // 60}:{r % 60:02d}"


def turns(segs: list[dict], names: list[str]) -> list[dict]:
    """Join what one person says in a row.

    Args:
        segs (list[dict]): From ``hear``.
        names (list[str]): From ``who``.

    Returns:
        list[dict]: ``who``, ``start``, ``end`` and ``text``.
    """
    out: list[dict] = []
    for s, n in zip(segs, names):
        if out and out[-1]["who"] == n and s["start"] - out[-1]["end"] < 8 and len(out[-1]["text"]) < 900:
            out[-1]["text"] += " " + s["text"]
            out[-1]["end"] = s["end"]
        else:
            out.append({"who": n, **s})
    return out


def _voice() -> Optional[Callable[[np.ndarray], str]]:
    """Names voices that you taught Hestia.

    Returns:
        Optional[Callable[[np.ndarray], str]]: The function, or None when no voice is known.
    """
    try:
        from core.speaker_id import ProfileStore, SpeakerID
        ids = SpeakerID(ProfileStore())
        if not ids.enrolled:
            return None

        def name(x: np.ndarray) -> str:
            """The name of a voice.

            Args:
                x (np.ndarray): The sound.

            Returns:
                str: The name, or nothing.
            """
            return str(getattr(ids.identify(x), "name", "") or "")
        return name
    except Exception:
        return None


_TODO = re.compile(r"\b(?:I'?ll|I will|we will|we'?ll|you (?:should|need to|have to)|can you|could you|let'?s|action item|to-?do|must|deadline|by (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|next week))\b", re.I)


def _digest(ir: Any, body: str, what: str) -> str:
    """A summary by the local language model.

    Args:
        ir (Any): Iris.
        body (str): The text.
        what (str): What it is.

    Returns:
        str: The summary, or nothing without a model.
    """
    llm = getattr(ir, "hestia_llm", None)
    if llm is None:
        return ""
    try:
        return str(llm.generate(f"Summarise this {what} in at most eight short points: what it is about, decisions, open questions, and who does what by when. Use only what is said. Text:\n{body[:14000]}") or "").strip()
    except Exception:
        return ""


@SKILLS.add("iris_transcribe", r"(?:transcribe|write down|take minutes of|make minutes (?:of|from)|minutes of) (?:the |my |this )?(?:meeting|recording|lecture|interview|audio|video|call|voice (?:note|memo))?\s*(?P<f>.*)")
def transcribe(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """Write down a recording with who said what, and point out tasks.

    Say, for example: "transcribe the meeting monday.mp3".

    Args:
        ir (Any): Iris.
        text (str): The request with the file's name, or "latest".
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The file with the minutes.

    Raises:
        ValueError: When nobody speaks in it.
    """
    p = need(text, SOUND + FILM, "recording")
    cfg = getattr(ir, "config", None)
    lang = next((c for w, c in (("hindi", "hi"), ("marathi", "mr"), ("english", "en"), ("german", "de")) if re.search(rf"\b{w}\b", text, re.I)), None)
    audio = sound(p)
    segs = hear(audio, str(getattr(cfg, "transcribe_model", None) or "small"), lang)
    if not segs:
        raise ValueError("I hear no speech in that recording")
    rows = turns(segs, who(audio, segs, _voice()))
    people = Counter()
    for r in rows:
        people[r["who"]] += r["end"] - r["start"]
    todo = [f"{r['who']} ({clock(r['start'])}): {s.strip()}" for r in rows for s in re.split(r"(?<=[.!?])\s+", r["text"]) if _TODO.search(s) and 15 < len(s) < 220][:12]
    body = "\n".join(f"[{clock(r['start'])}] {r['who']}: {r['text']}" for r in rows)
    short = _digest(ir, body, "conversation")
    out = new("iris", f"{p.stem} minutes.txt")
    out.write_text(f"{p.name}, {clock(len(audio) / 16000)} long, written down {time.strftime('%d %B %Y')}\n" + (f"\nSUMMARY\n{short}\n" if short else "") + ("\nPOSSIBLE TASKS\n" + "\n".join(f"- {t}" for t in todo) + "\n" if todo else "") + f"\nTRANSCRIPT\n{body}\n", encoding="utf-8")
    book("iris").put("transcript", str(p), text=body, file=str(out), length=len(audio) / 16000)
    share = listed([f"{n} {t / sum(people.values()):.0%}" for n, t in people.most_common(6)])
    return f"The minutes of {p.name} are in {out}." + (f"\n{short}" if short else "") + (f"\nSpeaking time: {share}." if len(people) > 1 else "") + ("\nPossible tasks:\n" + "\n".join(f"- {t}" for t in todo[:6]) if todo else "") + "\nNames and rare words may be misheard, and voices that sound alike can be mixed up.", {"file": str(out), "speakers": list(people), "tasks": todo}


def scenes(path: Path, folder: Path, most: int = 12) -> list[tuple[float, Path]]:
    """Pictures from a video where the view changes.

    Args:
        path (Path): The video.
        folder (Path): Where to put the pictures.
        most (int): The most pictures. Defaults to ``12``.

    Returns:
        list[tuple[float, Path]]: Second and picture.

    Raises:
        ValueError: When the video can't be read.
    """
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:
            raise ValueError("I can't read that video")
        step, last, rows, small = max(1, int(max(fps, n / 600))), None, [], {}
        for i in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                continue
            h = cv2.calcHist([cv2.cvtColor(cv2.resize(fr, (160, 90)), cv2.COLOR_BGR2HSV)], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256])
            h = cv2.normalize(h, h).flatten()
            rows.append((1.0 if last is None else float(cv2.compareHist(last, h, cv2.HISTCMP_BHATTACHARYYA)), i))
            small[i] = fr
            last = h
            if len(small) > 400:                                              # keep the memory in bounds
                for _, k in sorted(rows)[:200]:
                    small.pop(k, None)
        cut = [i for d, i in sorted(rows, reverse=True) if d > 0.35][:most]
        for i in np.linspace(0, len(rows) - 1, min(4, len(rows))).astype(int):       # and some spread over the whole length
            cut.append(rows[i][1])
        out = []
        for i in sorted(set(cut))[:most]:
            if i in small:
                f = folder / f"{i:08d}.jpg"
                fr = small[i]
                k = min(1.0, 1024 / max(fr.shape[:2]))
                cv2.imwrite(str(f), cv2.resize(fr, None, fx=k, fy=k))
                out.append((i / fps, f))
        return out
    finally:
        cap.release()


def _see(ir: Any) -> Optional[Callable[[str, str], str]]:
    """The local vision model.

    Args:
        ir (Any): Iris.

    Returns:
        Optional[Callable[[str, str], str]]: Takes a picture and a question.
    """
    return getattr(getattr(ir, "analyser", None), "vision_prompt", None)


@SKILLS.add("iris_watch_video", r"(?:watch|summari[sz]e|describe|what happens in|what is in) (?:the |this |my )?(?:video )?(?P<f>.*\.(?:mp4|mkv|mov|avi|webm|m4v))\b.*", r"(?:watch|summari[sz]e|describe) (?:the |my )?(?:latest|last|newest) video(?P<l>)")
def watch_video(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """What a video on this computer shows and what is said in it.

    Say, for example: "summarise demo.mp4".

    Args:
        ir (Any): Iris.
        text (str): The request with the file's name.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: A course of events with times.

    Raises:
        ValueError: When neither picture nor sound can be understood.
    """
    from modules.iris import ocr
    p, see, seen, said = need(text, FILM, "video"), _see(ir), [], ""
    with tempfile.TemporaryDirectory() as d:
        shots = scenes(p, Path(d))
        for t, f in shots:
            line = ""
            if see:
                try:
                    line = " ".join(str(see(str(f), "Describe in one sentence what this video frame shows: people, objects, place, action, and any title or text on it.") or "").split())[:260]
                except Exception:
                    see = None
            if not line:
                words = " ".join(ocr.read_text(str(f))[0].split())[:160]
                line = f"text on screen: {words}" if len(words) > 3 else ""
            if line and (not seen or line != seen[-1][1]):
                seen.append((t, line))
    try:
        segs = hear(sound(p), "base")
        said = " ".join(s["text"] for s in segs)
        book("iris").put("transcript", str(p), text="\n".join(f"[{clock(s['start'])}] {s['text']}" for s in segs), file=str(p), length=segs[-1]["end"] if segs else 0)
    except ValueError as exc:
        said, note = "", str(exc)
    else:
        note = ""
    if not seen and not said:
        raise ValueError(f"I found {plural(len(shots), 'scene')} but can't describe them: the vision model isn't running, there is no text on screen, and " + (note[:1].lower() + note[1:] if note else "nobody speaks"))
    short = _digest(ir, "\n".join(f"[{clock(t)}] {s}" for t, s in seen) + "\nSpoken: " + said, "video")
    return (short + "\n" if short else "") + (f"What it shows ({plural(len(shots), 'scene')}):\n" + "\n".join(f"- {clock(t)}: {s}" for t, s in seen) if seen else "") + (f"\nWhat is said: {said[:900]}{'...' if len(said) > 900 else ''}" if said and not short else "") + (f"\n{note}." if note and seen else ""), {"scenes": seen, "speech": said}


@SKILLS.add("iris_screen", r"(?:what(?:'s| is) (?:this )?on my screen|look at my screen|read my screen|describe my screen)(?:(?: and|,|:)? ?(?P<q>.+))?", r"(?:what does (?:this|the) (?:error|message|window|dialog) (?:on my screen )?(?:mean|say)|help me with (?:this|what(?:'s| is) on my screen))(?P<e>)")
def screen(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """Look at the screen once, answer, and delete the picture.

    Say, for example: "what is on my screen".

    Args:
        ir (Any): Iris.
        text (str): The request.
        m (dict): ``q``, a question about it.

    Returns:
        tuple[str, dict]: What is there.

    Raises:
        ValueError: From another device, or when no picture can be taken.
    """
    from core.request_origin import remote_origin
    from modules.iris import ocr
    if remote_origin():
        raise ValueError("I only look at the screen when you ask at the computer itself. \"Show my screen\" on a paired device asks for permission first")
    try:
        from PIL import ImageGrab
        im = ImageGrab.grab()
    except Exception as exc:
        raise ValueError("I can't take a picture of the screen here") from exc
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "screen.png"
        im.save(f)
        words = ocr.read_text(str(f))[0]
        q, see, said = (m.get("q") or "").strip(), _see(ir), ""
        if re.search(r"\b(?:password|cvv|otp|card number|net ?banking)\b", words, re.I):
            return "There is something on the screen about passwords or payments, so I didn't look closer.", {}
        if see:
            try:
                said = str(see(str(f), (q or "Describe what is on this screen: which program, what it shows, and any error message with what to do about it.") + " Answer in at most five sentences.") or "").strip()
            except Exception:
                said = ""
    if said:
        return said, {"text": words[:4000]}
    err = [ln.strip() for ln in words.splitlines() if re.search(r"error|failed|denied|not found|cannot|can't|exception|invalid", ln, re.I)]
    if not words.strip():
        raise ValueError("I can't read anything there. The vision model isn't running, and Tesseract finds no text")
    return ("It says: " + "; ".join(err[:4]) if err else "I can read this:\n" + "\n".join(ln for ln in words.splitlines() if len(ln.strip()) > 3)[:900]) + "\nFor more than the text, start the vision model.", {"text": words[:4000]}


@SKILLS.add("iris_look", r"(?:look at (?:this|me|what i(?:'m| am) (?:holding|showing you))|take a look)(?: (?:through|with) (?:the |my )?(?:camera|webcam))?(?:(?: and|,|:) (?P<q>.+))?", r"(?P<q2>what (?:am i|i'm|i am) (?:holding|showing you|wearing)(?: .+)?)", r"what (?:do|can) you see(?: (?:through|with|in|on) (?:the |my )?(?:camera|webcam))?", r"(?:look|use) (?:through |with )?(?:the |my )?(?:camera|webcam)(?: (?:and|to))? (?P<q3>.+)")
def look(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """Take one picture with this computer's camera, answer a question about it, and delete it.

    Say, for example: "what am I holding".

    Args:
        ir (Any): Iris.
        text (str): The request.
        m (dict): ``q``, a question about what you show.

    Returns:
        tuple[str, dict]: What the camera sees.

    Raises:
        ValueError: From another device, or without a camera or a vision model.
    """
    from core.request_origin import remote_origin
    if remote_origin():
        raise ValueError("I only use this computer's camera when you ask at the computer itself. On your phone, open Live and choose Camera")
    see = _see(ir)
    if see is None:
        raise ValueError("I need the vision model for that, and it isn't running")
    q = (m.get("q") or m.get("q2") or m.get("q3") or "What do you see? Name the main things and any text.").strip()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "seen.jpg"
        snap(f)
        said = str(see(str(f), q + " The picture is from my webcam. Answer in at most four sentences, and say so if you aren't sure.") or "").strip()
    if not said:
        raise ValueError("The vision model gave no answer")
    return said, {"camera": True}


def snap(to: Path, camera: int = 0) -> None:
    """One picture from the camera.

    Args:
        to (Path): Where it goes.
        camera (int): Which camera. Defaults to ``0``.

    Raises:
        ValueError: When there is none, or another program has it.
    """
    import sys

    import cv2
    cam = cv2.VideoCapture(camera, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(camera)
    try:
        ok, im = False, None
        for _ in range(12):                                                       # the first pictures are dark until the camera has adjusted
            ok, im = cam.read()
            if not ok:
                break
        if not ok or im is None:
            raise ValueError("I can't use the camera. Another program may have it, or it is covered or switched off")
        cv2.imwrite(str(to), im)
    finally:
        cam.release()


def grid(path: str) -> list[list[str]]:
    """The cells of a table with lines, read one by one.

    Args:
        path (str): The picture.

    Returns:
        list[list[str]]: Rows of text; empty when there is no lined table.
    """
    import cv2
    from core.tesseract import reader
    pytesseract = reader()
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        return []
    if im.shape[1] < 1400:
        im = cv2.resize(im, None, fx=1400 / im.shape[1], fy=1400 / im.shape[1], interpolation=cv2.INTER_CUBIC)
    bw = cv2.adaptiveThreshold(cv2.bitwise_not(im), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, -8)
    h, w = bw.shape
    flat = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 25), 1)))
    up = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 40))))

    def lines(mask: np.ndarray, axis: int) -> list[int]:
        """The places of the lines.

        Args:
            mask (np.ndarray): Only the lines of one direction.
            axis (int): 1 for rows, 0 for columns.

        Returns:
            list[int]: Their middles.
        """
        s = (mask > 0).sum(axis)
        on = np.where(s > 0.25 * s.max())[0] if s.max() > 0.2 * (w if axis else h) else np.array([], int)
        return [int(g.mean()) for g in np.split(on, np.where(np.diff(on) > 8)[0] + 1) if len(g)]
    ys, xs = lines(flat, 1), lines(up, 0)
    if len(ys) < 3 or len(xs) < 3 or len(ys) * len(xs) > 1500:
        return []
    out = []
    for a, b in zip(ys, ys[1:]):
        row = []
        for c, d in zip(xs, xs[1:]):
            cell = im[a + 5:b - 4, c + 5:d - 4]
            row.append(" ".join(pytesseract.image_to_string(cv2.copyMakeBorder(cell, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255), config="--psm 6").split()) if min(cell.shape) > 8 and cell.std() > 8 else "")
        out.append(row)
    return out


@SKILLS.add("iris_read_table", r"(?:read|get|extract|turn|convert) (?:the )?table (?:in|from|on|of) (?P<f>.+?)(?: (?:in)?to (?:excel|a spreadsheet|csv))?")
def read_table(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """A table from a photo or scan as a spreadsheet.

    Say, for example: "read the table in scan.png".

    Args:
        ir (Any): Iris.
        text (str): The request with the picture's name.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The file.

    Raises:
        ValueError: When no table is found.
    """
    import openpyxl
    p = need(text, PICTURE, "picture")
    try:
        rows = grid(str(p))
    except Exception:
        rows = []
    how = "read cell by cell"
    if not rows and (see := _see(ir)):
        got = str(see(str(p), "Transcribe the table in this image. One line per row, cells separated by |. Only the table, exactly as written.") or "")
        rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in got.splitlines() if ln.count("|") >= 1 and not re.fullmatch(r"[\s|:-]+", ln)]
        how = "read by the vision model"
    if not rows:
        raise ValueError("I found no table with lines there" + ("" if _see(ir) else "; for one without lines the vision model must be running"))
    wb = openpyxl.Workbook()
    blank = 0
    for row in rows:
        out = []
        for c in row:
            n = re.fullmatch(r"-?\d{1,3}(?:,\d{2,3})*(?:\.\d+)?|-?\d+(?:\.\d+)?", c)
            out.append(float(c.replace(",", "")) if n else c)
            blank += not c
        wb.active.append(out)
    f = new("iris", f"{p.stem} table.xlsx")
    wb.save(f)
    return f"{len(rows)} rows and {max(map(len, rows))} columns, {how}: {f}." + (f" {plural(blank, 'cell')} {'is' if blank == 1 else 'are'} empty or unreadable." if blank else "") + " Compare the numbers with the picture before you use them.", {"file": str(f), "rows": rows}


_DIM = re.compile(r"(?:[Ø⌀∅]|\bR|\bM|\bC)?\s?\d+(?:[.,]\d+)?(?:\s?[x×]\s?\d+(?:[.,]\d+)?)?\s?(?:±\s?\d+(?:[.,]\d+)?|\b[A-HJ-Za-hj-z]{1,2}\d{1,2}\b|°|mm\b|TYP\b|THRU\b)?")


@SKILLS.add("iris_read_drawing", r"(?:read|check|look at|explain) (?:the |this |my )?(?:engineering |technical |shop )?drawing\s*(?P<f>.+)")
def read_drawing(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """Sizes, tolerances, material and notes from an engineering drawing, and what seems to be missing.

    Say, for example: "read the drawing shaft.pdf".

    Args:
        ir (Any): Iris.
        text (str): The request with a picture or PDF.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: What it says.

    Raises:
        ValueError: When nothing can be read.
    """
    from modules.iris import ocr
    p = need(text, (*PICTURE, ".pdf"), "drawing")
    with tempfile.TemporaryDirectory() as d:
        f, body = p, ""
        if p.suffix.lower() == ".pdf":
            import fitz
            with fitz.open(p) as doc:
                body = doc[0].get_text()
                f = Path(d) / "page.png"
                doc[0].get_pixmap(dpi=250).save(f)
        if len(body) < 30:
            body = ocr.read_text(str(f))[0]
        see, look = _see(ir), ""
        if see:
            try:
                look = str(see(str(f), "This is an engineering drawing. Name the part, its main features, the views shown, the material, and any note. If something can't be read, say so. At most six sentences.") or "").strip()
            except Exception:
                look = ""
    if not body.strip() and not look:
        raise ValueError("I can't read anything in that drawing")
    dims = Counter(x for x in (" ".join(z.split()) for ln in body.splitlines() if not re.search(r"material|scale|toleranc|title|rev|date|drawn|sheet|dwg", ln, re.I) for z in _DIM.findall(ln)) if re.search(r"[Ø⌀∅±°]|^[RMC]\s?\d|mm|[x×]|^\d+(?:[.,]\d+)?$|[A-Za-z]\d", x) and not re.fullmatch(r"0\d*|(?:19|20)\d\d|\d{6,}", x))

    def note(rx: str) -> str:
        """A field of the title block.

        Args:
            rx (str): What it looks like.

        Returns:
            str: Its value.
        """
        x = re.search(rx, body, re.I)
        return " ".join(x[1].split())[:60] if x else ""
    info = {"material": note(r"(?:material|matl?\.?)\s*[:\-]?\s*([^\n]{2,60})") or note(r"\b((?:EN ?\d+|AISI ?\d+|SS ?3\d\d\w?|Al ?6061\S*|6061-T6|Mild steel|MS|S\d{3}\w*|IS ?2062\S*))\b"), "scale": note(r"scale\s*[:\-]?\s*(\d+\s*:\s*\d+)"), "tolerance": note(r"((?:general )?tolerances?[^\n]{3,60})") or note(r"(ISO ?2768\S*)"), "finish": note(r"((?:surface finish|roughness|Ra)\s*[:\-]?\s*\d[^\n]{0,20})"), "part": note(r"(?:title|part name|part)\s*[:\-]\s*([^\n]{2,60})"), "revision": note(r"rev(?:ision)?\.?\s*[:\-]?\s*(\w{1,3})\b")}
    lack = [w for w, k in (("a material", "material"), ("a general tolerance", "tolerance"), ("a surface finish", "finish"), ("a scale", "scale")) if not info[k]]
    return (look + "\n" if look else "") + "\n".join(f"- {k.capitalize()}: {v}" for k, v in info.items() if v) + (f"\n- Sizes I can read: {', '.join(k for k, _ in dims.most_common(30))}" if dims else "") + (f"\nI don't see {listed(lack)}. They may be missing, or too small to read." if lack else "") + "\nText recognition often misreads the ⌀ sign and small numbers, so check every size against the drawing itself before you make anything.", {**info, "sizes": list(dims), "missing": lack}


@SKILLS.add("iris_read_handwriting", r"(?:read|transcribe|type out|type up) (?:my |the |this )?(?:hand-?writing|handwritten (?:notes?|page|text|letter)|notebook page)(?: (?:in|on|from|of))?\s*(?P<f>.*)")
def read_handwriting(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """Type out a handwritten page.

    Say, for example: "type up my handwritten notes in page1.jpg".

    Args:
        ir (Any): Iris.
        text (str): The request with the picture's name.
        m (dict): Unused.

    Returns:
        tuple[str, dict]: The text.

    Raises:
        ValueError: Without the vision model; Tesseract can't read handwriting.
    """
    p, see = need(text, PICTURE, "picture"), _see(ir)
    if see is None:
        raise ValueError("Reading handwriting needs the vision model; Tesseract only reads print")
    a = str(see(str(p), "Transcribe the handwriting in this image exactly, line by line. Write [?] for a word you can't read. Nothing else.") or "").strip()
    if len(a) < 3:
        raise ValueError("I can't read that. A sharper photo from straight above, in good light, helps")
    b = str(see(str(p), "Read this handwritten page and write down its text, line by line. Mark unreadable words with [?].") or "").strip()       # a second reading shows where it is unsure
    wa, wb = a.split(), {re.sub(r"\W", "", w).lower() for w in b.split()}
    odd = [w for w in wa if len(re.sub(r"\W", "", w)) > 3 and re.sub(r"\W", "", w).lower() not in wb][:12]
    return a + (f"\n\nI read these words differently the second time, so check them: {listed(odd)}." if odd else ""), {"text": a, "unsure": odd}


@SKILLS.add("iris_media_search", r"(?:find|search(?: for)?|where is) (?:the |a )?(?:moment|part|place|recording|video|meeting|lecture)s? (?:where|when|in which|that mentions?|about) (?P<q>.+)", r"(?:when|where) did (?:someone|anyone|we|they|he|she) (?:say|talk about|mention|discuss) (?P<q2>.+?)(?: in (?:the |my )?(?:recordings?|videos?|meetings?|lectures?))")
def media_search(ir: Any, text: str, m: dict) -> tuple[str, dict]:
    """Search recordings, videos and photos together.

    Say, for example: "find the part where we talk about the coolant".

    Args:
        ir (Any): Iris.
        text (str): The request.
        m (dict): ``q``.

    Returns:
        tuple[str, dict]: Matches with the time in the recording.

    Raises:
        ValueError: When nothing was written down yet, or nothing fits.
    """
    from core.text_rank import stem, terms
    q = re.sub(r"^(?:we|they|he|she|i|someone) (?:talks?|speaks?|say|says|mentions?|discuss(?:es)?) (?:about |of )?", "", m.get("q") or m.get("q2") or "", flags=re.I)
    want, hits = {stem(w) for w in terms(q)}, []
    rows = book("iris").all("transcript")
    for r in rows:
        ls = r["text"].splitlines()
        for i, ln in enumerate(ls):
            have = {stem(w) for w in terms(" ".join(ls[i:i + 2]))}
            if want & {stem(w) for w in terms(ln)}:
                hits.append((len(want & have) / max(1, len(want)), Path(r["name"]).name, ln[:200]))
    hits.sort(key=lambda x: -x[0])
    pics = []
    try:
        pics = ir.db.search_files_by_caption(q, 4) + ir.db.search_files_by_text(q, 3)
    except Exception:
        logger.debug("photos couldn't be searched", exc_info=True)
    if not hits and not pics:
        raise ValueError(f"I found nothing about {q}" + ("" if rows else ". I can only search recordings that I've written down; say \"transcribe\" and the file's name"))
    best = [h for h in hits if h[0] >= max(0.34, hits[0][0] * 0.7)][:6]
    return "\n".join(f"- {n} {ln}" for _, n, ln in best) + ("\nPhotos: " + listed(sorted({Path(str(x.get('file_path'))).name for x in pics})[:6]) if pics else ""), {"hits": [{"file": n, "line": ln} for _, n, ln in best]}
