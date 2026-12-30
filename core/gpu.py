"""
core/gpu.py

Makes good use of the graphics card. A laptop card with 6 GB just holds a 7B language model, so what matters is that nothing else
sits in its memory: every layer of the model that doesn't fit runs on the processor, and one slow layer slows the whole answer.

Hestia therefore calculates the small text embeddings on the processor when the card is small, loads the speech model in a compact
form, has the language model ready before you ask, and starts Ollama with a compact context memory.

``python -m core.gpu`` shows what runs where and how fast; ``compare`` times the processor too; ``setup`` and ``undo`` change
Ollama's two memory settings for your Windows account; ``free`` empties the card, for CAD or a game.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import requests

from core import resources
from core.ollama_client import SMALL, steady

logger = logging.getLogger(__name__)

#: A card below this has no room for more than the language model and the speech model.
_ROOMY_GB = 7.5
#: What Ollama's own documentation names for saving graphics memory. The second one needs the first.
OLLAMA = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
_loading = threading.Lock()


@lru_cache(maxsize=1)
def total_gb() -> float:
    """The memory of the graphics card.

    Returns:
        float: Gigabytes; 0 without an NVIDIA card.
    """
    card = resources.gpu()
    return float(card["total_gb"]) if card else 0.0


def small() -> bool:
    """Whether the card is needed for the language model alone.

    Returns:
        bool: True for a card with less than 8 GB; False for a larger one and for none.
    """
    return 0 < total_gb() < _ROOMY_GB


def speech_type(compute_type: str) -> str:
    """How exactly the speech model should calculate on the card.

    Args:
        compute_type (str): What the settings say.

    Returns:
        str: ``int8_float16`` instead of ``float16`` on a small card, which takes about half the memory; else the same.
    """
    if compute_type not in ("float16", "bfloat16", "default", "auto") or not small():
        return compute_type
    try:
        import ctranslate2
        return "int8_float16" if "int8_float16" in ctranslate2.get_supported_compute_types("cuda") else compute_type
    except Exception:
        logger.debug("the kinds of speech model aren't known", exc_info=True)
        return compute_type


def loaded(host: str = "127.0.0.1", port: int = 11434) -> Optional[list[dict]]:
    """The language models in memory.

    Args:
        host (str): Where Ollama runs. Defaults to ``'127.0.0.1'``.
        port (int): Its port. Defaults to ``11434``.

    Returns:
        Optional[list[dict]]: ``name``, ``gb`` and ``on_card`` (percent) of each; None when Ollama doesn't answer.
    """
    try:
        r = requests.get(f"http://{host}:{port}/api/ps", timeout=3)
        r.raise_for_status()
        rows = r.json().get("models") or []
    except (requests.RequestException, ValueError):
        return None
    return [{"name": str(m.get("name") or "?"), "gb": round(float(m.get("size") or 0) / 1024 ** 3, 1),
             "on_card": round(100 * float(m.get("size_vram") or 0) / float(m["size"])) if m.get("size") else 0} for m in rows]


def preload(model: str, host: str = "127.0.0.1", port: int = 11434) -> bool:
    """Bring the language model into memory before it is needed, so that the first answer doesn't wait for it.

    Args:
        model (str): The model.
        host (str): Where Ollama runs. Defaults to ``'127.0.0.1'``.
        port (int): Its port. Defaults to ``11434``.

    Returns:
        bool: Whether it was loaded now; False without a card, when it was there already, and when Ollama refused.
    """
    if not total_gb() or not _loading.acquire(blocking=False):
        return False
    try:
        now = loaded(host, port)
        if now is None or any(m["name"].split(":")[0] == model.split(":")[0] for m in now):
            return False
        # The same context size as every other call, or Ollama would load it once more.
        return requests.post(f"http://{host}:{port}/api/generate", json=steady({"model": model, "options": {"num_ctx": SMALL}}), timeout=120).ok
    except requests.RequestException:
        logger.debug("the model could not be loaded beforehand", exc_info=True)
        return False
    finally:
        _loading.release()


def preload_soon(cfg: Optional[dict]) -> None:
    """``preload`` in the background.

    Args:
        cfg (Optional[dict]): The ``ollama:`` settings.
    """
    c = cfg or {}
    threading.Thread(target=preload, args=(str(c.get("model") or "mistral"), str(c.get("host") or "127.0.0.1"), int(c.get("port") or 11434)), name="PreloadModel", daemon=True).start()


def free(host: str = "127.0.0.1", port: int = 11434) -> list[str]:
    """Take the language models out of memory. The next request brings them back.

    Args:
        host (str): Where Ollama runs. Defaults to ``'127.0.0.1'``.
        port (int): Its port. Defaults to ``11434``.

    Returns:
        list[str]: What was taken out.
    """
    out = []
    for m in loaded(host, port) or []:
        try:
            if requests.post(f"http://{host}:{port}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=30).ok:
                out.append(m["name"])
        except requests.RequestException:
            logger.debug("%s stayed in memory", m["name"], exc_info=True)
    return out


def speed(model: str, host: str = "127.0.0.1", port: int = 11434, card: bool = True) -> Optional[float]:
    """How fast a model writes.

    Args:
        model (str): The model.
        host (str): Where Ollama runs. Defaults to ``'127.0.0.1'``.
        port (int): Its port. Defaults to ``11434``.
        card (bool): False to use the processor only. Defaults to ``True``.

    Returns:
        Optional[float]: Word pieces per second; None when it failed.
    """
    body: dict[str, Any] = {"model": model, "stream": False, "prompt": "Explain in about sixty words how a fuel cell works.",
                            "options": {"num_ctx": SMALL, "num_predict": 80, "temperature": 0, **({} if card else {"num_gpu": 0})}}
    try:
        d = requests.post(f"http://{host}:{port}/api/generate", json=steady(body), timeout=300).json()
        return round(d["eval_count"] / (d["eval_duration"] / 1e9), 1)
    except (requests.RequestException, ValueError, KeyError, ZeroDivisionError, TypeError):
        return None


def in_words(host: str = "127.0.0.1", port: int = 11434) -> tuple[str, dict]:
    """What the card does right now.

    Args:
        host (str): Where Ollama runs. Defaults to ``'127.0.0.1'``.
        port (int): Its port. Defaults to ``11434``.

    Returns:
        tuple[str, dict]: Sentences, and ``card`` with ``models``.
    """
    card, models = resources.gpu(), loaded(host, port)
    if card is None:
        return "I see no NVIDIA graphics card here, so everything runs on the processor.", {"card": None, "models": models or []}
    lines = [f"Your {card['name']} is {card['used']:.0f}% busy, with {card['free_gb']} of {card['total_gb']} GB free, at {card['celsius']:.0f} °C."]
    if models is None:
        lines.append("Ollama doesn't answer, so I can't say where the language model runs.")
    elif not models:
        lines.append("No language model is loaded at the moment. It goes onto the card with your next question.")
    for m in models or []:
        where = "completely on the card" if m["on_card"] >= 99 else "on the processor only" if m["on_card"] <= 1 else f"{m['on_card']}% on the card and the rest on the processor, which is slower"
        lines.append(f"{m['name']} ({m['gb']} GB) runs {where}.")
    if any(m["on_card"] < 99 for m in models or []):
        lines.append("Closing CAD programs, games and browser tabs with video makes room. In Hestia's folder, \"python -m core.gpu setup\" saves some memory too.")
    return " ".join(lines), {"card": card, "models": models or []}


def setup(on: bool) -> list[str]:
    """Set or remove Ollama's memory settings for this Windows account. Ollama reads them when it starts.

    Args:
        on (bool): False to remove them.

    Returns:
        list[str]: What was changed.

    Raises:
        ValueError: On a computer without Windows, or when Windows refuses.
    """
    if sys.platform != "win32":
        raise ValueError("Set these for the program that starts Ollama: " + " ".join(f"{k}={v}" for k, v in OLLAMA.items()))
    out = []
    for k, v in OLLAMA.items():
        cmd = ["setx", k, v] if on else ["reg", "delete", r"HKCU\Environment", "/v", k, "/f"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        if r.returncode and on:
            raise ValueError(f"Windows didn't accept {k}: {' '.join((r.stderr or r.stdout).split())[:200]}")
        if not r.returncode:
            out.append(k)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    """The command line.

    Args:
        argv (Optional[list[str]]): ``compare``, ``setup``, ``undo`` or ``free``. Optional.

    Returns:
        int: 0 when it worked.
    """
    import yaml
    what = (argv if argv is not None else sys.argv[1:] or [""])[0]
    if what not in ("", "compare", "setup", "undo", "free"):
        print("python -m core.gpu [compare | setup | undo | free]")
        return 2
    path = Path(__file__).resolve().parent.parent / "config" / "laptop_config.yaml"
    cfg = ((yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None) or {}).get("ollama") or {}
    model, host, port = str(cfg.get("model") or "mistral"), str(cfg.get("host") or "127.0.0.1"), int(cfg.get("port") or 11434)
    if what in ("setup", "undo"):
        try:
            done = setup(what == "setup")
        except ValueError as exc:
            print(exc)
            return 1
        print(("Set: " if what == "setup" else "Removed: ") + (", ".join(done) or "nothing"))
        print("Now quit Ollama with a right click on its icon beside the clock, and start it again from the Start menu.")
        return 0
    if what == "free":
        print("Taken out of memory: " + (", ".join(free(host, port)) or "nothing was loaded"))
        return 0
    print(f"Timing {model} ...", flush=True)
    fast = speed(model, host, port)
    if fast is None:
        print("The model didn't answer. Is Ollama running?")
        return 1
    print(f"{in_words(host, port)[0]}\nIt writes {fast} word pieces a second.")
    if what == "compare":
        print("The same on the processor only; this takes a minute ...", flush=True)
        slow = speed(model, host, port, card=False)
        print(f"Processor only: {slow} a second, so the card is {fast / slow:.1f} times as fast." if slow else "That didn't work on the processor.")
        free(host, port)
        preload(model, host, port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
