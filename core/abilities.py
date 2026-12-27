"""
core/abilities.py

Everything Hestia can do, by module, with a sentence for each: for the Abilities page and the written guide
(``scripts/build_module_guide.py``). It comes from the intent registry, the manifests and the examples, so it is never out of date.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
_MAX_PHRASE = 90

# Registry name -> (heading, manifest folder), in reading order.
MODULES: tuple[tuple[str, str, str], ...] = (
    ("core", "Hestia (core)", "hestia"), ("mnemosyne", "Mnemosyne", "mnemosyne"), ("athena", "Athena", "athena"),
    ("iris", "Iris", "iris"), ("hermes", "Hermes", "hermes"), ("chronos", "Chronos", "chronos"),
    ("hephaestus", "Hephaestus", "hephaestus"), ("prometheus", "Prometheus", "prometheus"), ("pluto", "Pluto", "pluto"), ("apollo", "Apollo", "apollo"),
    ("artemis", "Artemis", "artemis"), ("dionysus", "Dionysus", "dionysus"), ("ares", "Ares", "ares"),
    ("metis", "Metis", "metis"), ("orpheus", "Orpheus", "orpheus"), ("oracle", "Oracle", "oracle"),
    ("tethys", "Tethys", "tethys"), ("charon", "Charon", "charon"), ("aeolus", "Aeolus", "aeolus"),
    ("soteria", "Soteria", "soteria"), ("demeter", "Demeter", "demeter"),
)


def example_phrases() -> dict[str, str]:
    """One short example phrase per intent.

    Returns:
        dict[str, str]: Intent to phrase, for the intents that have an example.
    """
    from core.language_detect import detect_script
    out: dict[str, str] = {}
    longer: dict[str, str] = {}
    for name in ("nlu_examples.yaml", "nlu_examples_extra.yaml"):
        data = yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8")) or {}
        for ex in data.get("examples") or []:
            phrase = " ".join(str(ex.get("utterance") or "").split())
            if phrase and detect_script(phrase) == "latin":
                if len(phrase) <= _MAX_PHRASE:
                    out.setdefault(str(ex.get("intent")), phrase)
                else:
                    longer.setdefault(str(ex.get("intent")), phrase[:_MAX_PHRASE].rsplit(" ", 1)[0] + " ...")
    aliases = yaml.safe_load((ROOT / "config" / "intent_aliases.yaml").read_text(encoding="utf-8")) or {}
    for intent, entries in aliases.items():
        first = (entries if isinstance(entries, list) else [entries])[0]
        longer.setdefault(str(intent), str(first.get("phrase") if isinstance(first, dict) else first))
    return {**longer, **out}


@lru_cache(maxsize=1)
def _all() -> tuple[dict, ...]:
    """The catalogue, read once.

    Returns:
        tuple[dict, ...]: ``key``, ``name``, ``about`` and ``abilities`` (``id``, ``say`` and ``asks``) for each module.
    """
    from modules.hecate.intent_registry import DESTRUCTIVE, EXTERNAL, INTENT_MODULE_MAP, WRITE, risk_for
    asks, phrases, out = {WRITE: "changes", DESTRUCTIVE: "deletes", EXTERNAL: "outside"}, example_phrases(), []
    for key, name, folder in MODULES:
        about = yaml.safe_load((ROOT / "modules" / folder / "manifest.yaml").read_text(encoding="utf-8"))["domain"]
        rows = [{"id": i, "say": phrases[i], "asks": asks.get(risk_for(i), "")} for i, m in INTENT_MODULE_MAP.items() if m == key and i in phrases]
        out.append({"key": key, "name": name.replace(" (core)", ""), "about": " ".join(str(about).split()), "abilities": rows})
    return tuple(out)


def catalogue(on: Optional[set] = None) -> list[dict]:
    """Every module and what you can say to it.

    Args:
        on (Optional[set]): The modules that run; all count as running when omitted. Optional.

    Returns:
        list[dict]: As in ``_all``, with ``on``.
    """
    return [{**m, "on": on is None or m["key"] in on} for m in _all()]
