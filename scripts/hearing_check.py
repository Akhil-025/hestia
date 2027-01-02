#!/usr/bin/env python3
"""
scripts/hearing_check.py

Finds the speech model that understands YOUR voice best on this computer. You read twelve sentences aloud once; each model then listens to
the same recordings, and the table shows how many words it got right and how long it took. The recordings stay in data/hearing_check.

    python scripts/hearing_check.py                 record (the first time), then compare
    python scripts/hearing_check.py --apply         also change stt.model_size when another model is clearly better
    python scripts/hearing_check.py --mend          read only those sentences again that weren't recorded well
    python scripts/hearing_check.py --again         record anew
    python scripts/hearing_check.py --undo          put the earlier model back
    python scripts/hearing_check.py --delete        delete the recordings
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import wave
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from core import hearing  # noqa: E402

CONFIG = ROOT / "config" / "laptop_config.yaml"
FOLDER = ROOT / "data" / "hearing_check"
RATE = 16000
SENTENCES = (
    ("en", "Open WhatsApp"), ("en", "Hestia, set a timer for fifteen minutes"), ("en", "What is on my calendar tomorrow"),
    ("en", "Remind me to submit the report at half past nine"), ("en", "Turn off the bedroom light"), ("en", "How much did I spend on food this month"),
    ("en", "Play some music on YouTube"), ("en", "Close the browser and open Notepad"), ("en", "What is the tensile strength of mild steel"),
    ("hi", "kal subah saat baje mujhe jaga dena"), ("hi", "aaj mausam kaisa hai"), ("hi", "bedroom ki light band karo"),
)
MODELS = ("small", "large-v3-turbo")
#: A larger model must save this many words, and answer within this many seconds.
SAVES, PATIENCE = 2, 1.5
_COUNT = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())} | {"fifteen": "15", "saat": "7", "saath": "7"}


def words(text: str) -> list[str]:
    """The words by their sound, so that "subah" and "subha" count as the same.

    Args:
        text (str): A sentence.

    Returns:
        list[str]: One key for each word.
    """
    from core.hearing import sound
    t = re.sub(r"\bhalf past (?:nine|9)\b|\b9[:.]30\b", "930", text.lower()).replace("hestia", "")
    found = re.findall(r"[a-z]+|\d+", t)
    return [x if x.isdigit() else _COUNT.get(x) or sound(x) for x in found]


def wrong(meant: str, heard: str) -> int:
    """How many words are missing, extra or different.

    Args:
        meant (str): What was to be read.
        heard (str): What was understood.

    Returns:
        int: The number.
    """
    a, b = words(meant), words(heard)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def best(rows: list[dict], now: str) -> tuple[str, str]:
    """Which model to use.

    Args:
        rows (list[dict]): The measurements.
        now (str): The present model.

    Returns:
        tuple[str, str]: The model and the reason.
    """
    have = next((r for r in rows if r["model"] == now), None)
    quick = [r for r in rows if r["seconds"] <= PATIENCE and r["model"] != now]
    if have is None or not quick:
        return now, "no other model answered quickly enough here"
    top = min(quick, key=lambda r: (r["wrong"], r["seconds"]))
    if have["wrong"] - top["wrong"] >= SAVES:
        return top["model"], f"it got {have['wrong'] - top['wrong']} more words right"
    return now, "no quick enough model was clearly better"


def _save(path: Path, audio: np.ndarray) -> None:
    """Write a recording.

    Args:
        path (Path): Where to.
        audio (np.ndarray): The samples.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def _load(path: Path) -> np.ndarray:
    """Read a recording.

    Args:
        path (Path): The file.

    Returns:
        np.ndarray: The samples.
    """
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def _ear(cfg: dict, model: str) -> Any:
    """Hestia's own speech recognition with one model.

    Args:
        cfg (dict): The ``stt`` settings.
        model (str): The model.

    Returns:
        Any: The ``HestiaSTT``.
    """
    from core.stt import HestiaSTT
    return HestiaSTT(model_size=model, device=cfg.get("device", "auto"), compute_type=cfg.get("compute_type", "int8"), noise_filter=cfg.get("noise_filter", True),
                     vad_aggressiveness=cfg.get("vad_aggressiveness", 2), language=str(cfg.get("language", "en")), languages=cfg.get("languages"), lazy=True)


def record(cfg: dict, which: list[int]) -> bool:
    """Let you read the sentences.

    Args:
        cfg (dict): The ``stt`` settings.
        which (list[int]): The numbers of the sentences.

    Returns:
        bool: False when the microphone gives nothing.
    """
    ear = _ear(cfg, "tiny")                                  # only its microphone is used; no model is loaded
    print("Read each sentence the way you normally talk to Hestia, from where you normally sit.\n")
    for n, i in enumerate(which, 1):
        for _ in range(3):
            input(f"{n}/{len(which)}   {SENTENCES[i][1]}\n      Press Enter, then read it. ")
            audio = ear._record_until_silence(10)
            if len(audio) > RATE * 0.4 and not hearing.faint(audio):
                _save(FOLDER / f"{i:02d}.wav", audio)
                break
            print("      I heard no voice. Speak after you have pressed Enter, a little louder.")
        else:
            print("The microphone gives no speech. Check which one Windows uses under Settings, System, Sound, Input.")
            return False
    return True


def measure(cfg: dict, model: str, which: list[int]) -> Optional[dict]:
    """Let one model listen to every recording.

    Args:
        cfg (dict): The ``stt`` settings.
        model (str): The model.
        which (list[int]): The numbers of the sentences.

    Returns:
        Optional[dict]: Wrong words, seconds for the middle sentence, and what it heard; None when it can't run.
    """
    try:
        ear = _ear(cfg, model)
        ear.transcribe_audio(_load(FOLDER / f"{which[0]:02d}.wav"))                               # the first one is slower
        took, heard = [], []
        for i in which:
            t = time.perf_counter()
            heard.append(ear.transcribe_audio(_load(FOLDER / f"{i:02d}.wav")))
            took.append(time.perf_counter() - t)
    except Exception as exc:
        print(f"{model} can't run here: {exc}")
        return None
    if not any(heard):
        print(f"{model} understood nothing at all, so I leave it out.")
        return None
    return {"model": model, "wrong": sum(wrong(SENTENCES[i][1], h) for i, h in zip(which, heard)), "seconds": round(sorted(took)[len(took) // 2], 2), "heard": heard}


def unusable(rows: list[dict], which: list[int]) -> list[int]:
    """The recordings that don't hold their sentence: no model got even a third of its words.

    Args:
        rows (list[dict]): The measurements.
        which (list[int]): The numbers of the sentences.

    Returns:
        list[int]: Their numbers.
    """
    return [i for n, i in enumerate(which) if all(wrong(SENTENCES[i][1], r["heard"][n]) * 3 > 2 * len(words(SENTENCES[i][1])) for r in rows)]


def _set(path: Path, model: str) -> None:
    """Write the model into the settings.

    Args:
        path (Path): The settings file.
        model (str): The model.
    """
    from scripts.fast_mode import changed
    with path.open(encoding="utf-8", newline="") as f:
        new = changed(f.read(), {"stt.model_size": model})
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(new)


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): The arguments. Optional.

    Returns:
        int: 0 when it worked.
    """
    import yaml
    ap = argparse.ArgumentParser(description="Find the speech model that understands your voice best.")
    ap.add_argument("--apply", action="store_true", help="change the setting when another model is clearly better")
    ap.add_argument("--mend", action="store_true", help="read only the badly recorded sentences again")
    ap.add_argument("--again", action="store_true", help="record anew")
    ap.add_argument("--undo", action="store_true", help="put the earlier model back")
    ap.add_argument("--delete", action="store_true", help="delete the recordings")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="which models to compare with the present one")
    ap.add_argument("--config", default=str(CONFIG))
    a = ap.parse_args(argv)
    path, note = Path(a.config), FOLDER.with_name("hearing_check.json")
    if a.delete:
        shutil.rmtree(FOLDER, ignore_errors=True)
        print("The recordings are deleted.")
        return 0
    if not path.is_file():
        print(f"I can't find {path}.")
        return 1
    if a.undo:
        try:
            was = json.loads(note.read_text(encoding="utf-8"))["was"]
        except (OSError, ValueError, KeyError):
            print("There is nothing to put back.")
            return 1
        _set(path, was)
        note.unlink()
        print(f"stt.model_size is {was} again. Restart Hestia.")
        return 0
    cfg = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("stt") or {}
    now = str(cfg.get("model_size", "base.en"))
    mine = [str(x) for x in cfg.get("languages") or []] if str(cfg.get("language", "en")) == "auto" else [str(cfg.get("language", "en"))]
    mine = ["en"] if now.endswith(".en") or not mine else mine
    which = [i for i, (lang, _) in enumerate(SENTENCES) if lang in mine]
    if not which:
        print("I only have sentences in English and Hindi.")
        return 1
    bad_note = FOLDER / "bad.json"
    if a.mend:
        try:
            for i in json.loads(bad_note.read_text(encoding="utf-8")):
                (FOLDER / f"{int(i):02d}.wav").unlink(missing_ok=True)
            bad_note.unlink()
        except (OSError, ValueError, TypeError):
            print("I haven't looked for bad recordings yet, so I do that first.")
    todo = [i for i in which if a.again or not (FOLDER / f"{i:02d}.wav").is_file()]
    if todo and not record(cfg, todo):
        return 1
    print("\nNow the models listen. A new one is downloaded first (small about 480 MB, large-v3-turbo about 1.6 GB).\n")
    rows = [r for r in (measure(cfg, m, which) for m in dict.fromkeys([now, *a.models])) if r]
    if not rows:
        return 1
    bad = unusable(rows, which)
    if bad:
        bad_note.write_text(json.dumps(bad), encoding="utf-8")
        print(f"\n{len(bad)} of {len(which)} recordings don't seem to hold their sentence, because no model understood them:")
        for i in bad:
            print(f"  \"{SENTENCES[i][1]}\"")
        print("They aren't counted. Read them again with: python scripts/hearing_check.py --mend")
        keep = [n for n, i in enumerate(which) if i not in bad]
        rows = [{**r, "heard": [r["heard"][n] for n in keep], "wrong": sum(wrong(SENTENCES[which[n]][1], r["heard"][n]) for n in keep)} for r in rows]
        which = [which[n] for n in keep]
        if len(which) < 3:
            print("Too few are left to compare models, so nothing was changed.")
            return 1
    else:
        bad_note.unlink(missing_ok=True)
    total = sum(len(words(SENTENCES[i][1])) for i in which)
    print(f"\n{'model':<18}{'wrong words':>14}{'seconds':>10}")
    for r in rows:
        print(f"{r['model']:<18}{str(r['wrong']) + ' of ' + str(total):>14}{r['seconds']:>10}")
    for r in rows:
        for i, h in zip(which, r["heard"]):
            if wrong(SENTENCES[i][1], h):
                print(f"  {r['model']}: \"{SENTENCES[i][1]}\" was heard as \"{h}\"")
    pick, why = best(rows, now)
    print(f"\nBest here: {pick}, because {why}.")
    if pick != now and a.apply:
        _set(path, pick)
        note.write_text(json.dumps({"was": now}), encoding="utf-8")
        print("I changed stt.model_size. Restart Hestia. To go back: python scripts/hearing_check.py --undo")
    elif pick != now:
        print("Nothing was changed. Run it again with --apply to use it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
