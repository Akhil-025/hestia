#!/usr/bin/env python3
"""
scripts/fast_mode.py

Makes Hestia answer faster on a laptop, and proves it: it measures, changes, measures again, and keeps only what helped.

    python scripts/fast_mode.py            only measure what you have now
    python scripts/fast_mode.py --apply    get the faster parts, compare, and change the settings where it helps
    python scripts/fast_mode.py --undo     put your settings back as they were

What it may change: the language model (``qwen3.5:4b`` fits completely on a 6 GB card), how long the model stays in memory, the voice
(Kokoro) and the speech model (Hindi and English). A smaller model is kept only when it is faster **and** understands as many of
twelve freely worded requests as the old one, or nearly. Your settings are saved first as ``config/laptop_config.yaml.before-fast``.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "qwen3.5:4b"
CONFIG = ROOT / "config" / "laptop_config.yaml"
RESULTS = ROOT / "data" / "fast_mode.json"
#: Worded unlike Hestia's own examples, so that only the language model can place them.
ASKED = (("could you jot down that the gasket arrives on monday", {"take_note"}), ("i'd love to hear something funny", {"dionysus_joke", "chat"}),
         ("nudge me about the dentist at half past four", {"set_reminder"}), ("i blew 340 on snacks today", {"pluto_log_expense"}),
         ("got around six and a half hours of shut-eye", {"apollo_track_sleep"}), ("how's the sky looking for tomorrow", {"get_weather"}),
         ("my scale showed 71 this morning", {"apollo_log_weight"}), ("i want to begin reading ten pages every night", {"add_habit", "add_goal"}),
         ("what have i got lined up", {"list_reminders", "get_agenda", "daily_agenda", "briefing", "calendar_overview", "get_events", "list_events", "weekly_focus"}),
         ("where did all my money go lately", {"pluto_spending_report", "pluto_get_budget_summary"}), ("downed two glasses of water", {"apollo_log_water"}),
         ("who are you", {"chat", "agent_abilities", "what_can_you_do", "about_hestia"}))


#: What applies when a setting is missing.
_USUAL = {"stt.language": "en", "stt.model_size": "base.en", "tts.engine": "pyttsx3", "ollama.model": "mistral"}


def understands(model: str, host: str, port: int) -> int:
    """How many of the twelve requests a model places.

    Args:
        model (str): The model.
        host (str): Where Ollama runs.
        port (int): Its port.

    Returns:
        int: From 0 to 12.
    """
    from core.nlu import HestiaNLU
    with contextlib.redirect_stdout(io.StringIO()):                        # its running commentary would hide the result
        nlu = HestiaNLU(model=model, host=host, port=port, cache_ttl_seconds=0, prompt_mode="retrieval", candidate_k=30, use_known=False, include_response=False, max_attempts=1, time_budget_s=60)
        return sum(str(nlu.understand(t, []).get("intent")) in right for t, right in ASKED)


def first_words(model: str, host: str, port: int) -> Optional[float]:
    """How long the first words of an answer take when the model is in memory.

    Args:
        model (str): The model.
        host (str): Where Ollama runs.
        port (int): Its port.

    Returns:
        Optional[float]: Seconds; None when nothing came.
    """
    from core.ollama_client import generate_stream
    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        for _piece in generate_stream("Say good evening in one short sentence.", model=model, host=host, port=port, options={"num_predict": 30}):
            took = time.perf_counter() - t0
            best = took if best is None else min(best, took)
            break
    return round(best, 2) if best is not None else None


def measure(model: str, host: str, port: int, say: Callable[[str], None] = print) -> dict:
    """Everything about one model.

    Args:
        model (str): The model.
        host (str): Where Ollama runs.
        port (int): Its port.
        say (Callable[[str], None]): Gets the progress. Defaults to ``print``.

    Returns:
        dict: ``model``, ``words`` a second, ``first`` words in seconds, ``on_card`` in percent and ``right`` of 12.
    """
    from core import gpu
    say(f"Measuring {model} ...")
    rate = gpu.speed(model, host, port)
    if rate is None:
        return {"model": model, "words": None, "first": None, "on_card": None, "right": None}
    here = next((m for m in gpu.loaded(host, port) or [] if m["name"].split(":latest")[0] == model.split(":latest")[0]), None)
    return {"model": model, "words": rate, "first": first_words(model, host, port), "on_card": here["on_card"] if here else None, "right": understands(model, host, port)}


def better(old: dict, new: dict) -> tuple[bool, str]:
    """Whether to change the model.

    Args:
        old (dict): What ``measure`` gave for the present one.
        new (dict): And for the other.

    Returns:
        tuple[bool, str]: The decision and the reason.
    """
    if not new.get("words"):
        return False, f"{new['model']} didn't run here"
    if not old.get("words"):
        return True, f"{old['model']} doesn't run here"
    if (new.get("right") or 0) < (old.get("right") or 0) - 1:
        return False, f"{new['model']} understood only {new['right']} of 12 requests, {old['model']} {old['right']}"
    if new["words"] < old["words"] * 1.15:
        return False, f"{new['model']} isn't clearly faster here ({new['words']} against {old['words']} word pieces a second)"
    return True, f"{new['words'] / old['words']:.1f} times as fast, and it understood {new['right']} of 12 requests ({old['model']}: {old['right']})"


def changed(text: str, changes: dict[str, Any]) -> str:
    """The settings file with some values changed; comments and everything else stay.

    Args:
        text (str): The file.
        changes (dict[str, Any]): Places such as ``tts.engine`` with their values.

    Returns:
        str: The new file.

    Raises:
        RuntimeError: When anything else would have changed.
    """
    import yaml
    from core.web_settings import _lookup, _without, set_value_text
    out = text
    for key, value in changes.items():
        out = set_value_text(out, key, json.dumps(value, ensure_ascii=False))
    a, b = yaml.safe_load(text) or {}, yaml.safe_load(out) or {}
    for key, value in changes.items():
        if _lookup(b, key) != (True, value):
            raise RuntimeError(f"{key} couldn't be written safely, so I changed nothing")
        a, b = _without(a, key), _without(b, key)
    if a != b:
        raise RuntimeError("Other settings would have changed, so I changed nothing")
    return out


def pull(model: str, host: str, port: int, say: Callable[[str], None] = print) -> bool:
    """Let Ollama download a model.

    Args:
        model (str): The model.
        host (str): Where Ollama runs.
        port (int): Its port.
        say (Callable[[str], None]): Gets the progress. Defaults to ``print``.

    Returns:
        bool: Whether it is there now.
    """
    import requests
    say(f"Getting {model} with Ollama. This is a few GB and happens once ...")
    try:
        last = -1
        with requests.post(f"http://{host}:{port}/api/pull", json={"model": model}, stream=True, timeout=600) as r:
            for line in r.iter_lines():
                d = json.loads(line) if line else {}
                if d.get("error"):
                    say(f"Ollama says: {d['error']}")
                    return False
                part = int(100 * d.get("completed", 0) / d["total"]) if d.get("total") else -1
                if part >= last + 10 or part >= 0 and part < last:
                    last = part
                    say(f"  {part}%")
        return r.ok
    except (requests.RequestException, ValueError) as exc:
        say(f"That didn't work: {exc}")
        return False


def undo(path: Path, kept: Path) -> int:
    """Put back what this script changed. What you changed yourself since then stays.

    Args:
        path (Path): The settings.
        kept (Path): The settings as they were before.

    Returns:
        int: 0 when it worked.
    """
    import yaml
    from core.web_settings import _lookup
    with path.open(encoding="utf-8", newline="") as f:
        text = f.read()
    with kept.open(encoding="utf-8", newline="") as f:
        old = f.read()
    try:
        did = json.loads(RESULTS.read_text(encoding="utf-8")).get("changed") or {}
        after = changed(old, did)
    except Exception:
        did, after = {}, None
    if text == after:
        shutil.move(str(kept), str(path))
        print("Your settings are back as they were. Restart Hestia.")
        return 0
    before, back, stays = yaml.safe_load(old) or {}, {}, []
    for key in did:
        there, value = _lookup(before, key)
        if there:
            back[key] = value
        elif key in _USUAL:
            back[key] = _USUAL[key]
        else:
            stays.append(key)
    try:
        if not back:
            raise RuntimeError("I don't know any more what I changed")
        new = changed(text, back)
    except Exception as exc:
        print(f"{exc}. Your settings from before are in {kept}.")
        return 1
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(new)
    kept.unlink()
    print("Put back: " + ", ".join(f"{k} = {v}" for k, v in back.items()) + ". What you changed yourself since then stays. Restart Hestia.")
    if stays:
        print("Still there, and harmless: " + ", ".join(stays) + ".")
    return 0


def table(rows: list[dict]) -> str:
    """The measurements side by side.

    Args:
        rows (list[dict]): What ``measure`` gave.

    Returns:
        str: Lines of text.
    """
    def show(v: Any, unit: str) -> str:
        """One value.

        Args:
            v (Any): The value.
            unit (str): Its unit.

        Returns:
            str: The value or a dash.
        """
        return "-" if v is None else f"{v}{unit}"
    out = [f"{'model':<22}{'words a second':<17}{'first words':<14}{'on the card':<14}understood"]
    return "\n".join(out + [f"{r['model']:<22}{show(r['words'], ''):<17}{show(r['first'], ' s'):<14}{show(r['on_card'], '%'):<14}{show(r['right'], ' of 12')}" for r in rows])


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): The arguments. Optional.

    Returns:
        int: 0 when it worked.
    """
    import yaml
    ap = argparse.ArgumentParser(description="Make Hestia faster, and measure it.")
    ap.add_argument("--apply", action="store_true", help="get the faster parts and change the settings where they help")
    ap.add_argument("--undo", action="store_true", help="put the settings back")
    ap.add_argument("--model", default=MODEL, help=f"the smaller model (default {MODEL})")
    ap.add_argument("--config", default=str(CONFIG))
    a = ap.parse_args(argv)
    path = Path(a.config)
    kept = path.with_name(path.name + ".before-fast")
    if a.undo:
        if not kept.is_file():
            print("There is nothing to put back.")
            return 1
        return undo(path, kept)
    if not path.is_file():
        print(f"I can't find {path}. Copy config/laptop_config.example.yaml to that name first.")
        return 1
    with path.open(encoding="utf-8", newline="") as f:
        text = f.read()
    cfg = yaml.safe_load(text) or {}
    o = cfg.get("ollama") or {}
    host, port, now = str(o.get("host") or "127.0.0.1"), int(o.get("port") or 11434), str(o.get("model") or "mistral")
    host = "127.0.0.1" if host == "localhost" else host
    from core import gpu, kokoro_voice, ollama_client
    ollama_client.KEEP_ALIVE = "30m"
    changes: dict[str, Any] = {}
    rows: list[dict] = []
    if gpu.loaded(host, port) is None:
        print("Ollama doesn't answer, so I can't measure the language model. Start it and run this again.")
        if not a.apply:
            return 1
    else:
        rows.append(measure(now, host, port))
        if a.apply:
            changes["ollama.keep_alive"] = "24h"
            if a.model != now and pull(a.model, host, port):
                gpu.free(host, port)
                rows.append(measure(a.model, host, port))
                yes, why = better(*rows)
                print(("I'll use " + a.model if yes else "I stay with " + now) + f": {why}.")
                if yes:
                    changes["ollama.model"] = a.model
                    if (cfg.get("nlu") or {}).get("model") in (now, None) and "model" in (cfg.get("nlu") or {}):
                        changes["nlu.model"] = a.model
        print("\n" + table(rows) + "\n")
    if a.apply:
        try:
            kokoro_voice.download()
            fast = kokoro_voice.KokoroVoice().warm_up()
            print(f"Kokoro makes {fast:.1f} seconds of speech in one second here.")
            if fast >= kokoro_voice.ENOUGH:
                changes["tts.engine"] = "kokoro"
            else:
                print("That is too slow, so I keep your present voice.")
        except RuntimeError as exc:
            print(f"The new voice isn't ready: {exc}.")
        s = cfg.get("stt") or {}
        if str(s.get("model_size", "base.en")).endswith(".en"):
            changes.update({"stt.model_size": "small", "stt.language": "auto", "stt.languages": ["en", "hi"]})
            print("Speech: the model \"small\" for Hindi and English. It is downloaded when you first speak (about 480 MB).")
        try:
            new = changed(text, changes) if changes else text
        except Exception as exc:
            print(f"{exc}.")
            return 1
        if new != text:
            if not kept.is_file():
                shutil.copy2(path, kept)
            with path.open("w", encoding="utf-8", newline="") as f:
                f.write(new)
            print("Changed: " + ", ".join(f"{k} = {v}" for k, v in changes.items()) + ".\nRestart Hestia. To go back: python scripts/fast_mode.py --undo")
    if kept.is_file() and RESULTS.is_file():
        try:
            changes = {**(json.loads(RESULTS.read_text(encoding="utf-8")).get("changed") or {}), **changes}      # an earlier run can be undone too
        except (OSError, ValueError):
            pass
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M"), "models": rows, "changed": changes}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
