"""The graphics card: what goes onto it, and what stays off a small one."""
from types import SimpleNamespace

import pytest
import requests

from core import gpu, resources, shared_models, stt
from core.skills import classify

CARD = {"name": "NVIDIA GeForce RTX 4050 Laptop GPU", "used": 12.0, "free_gb": 0.4, "total_gb": 6.0, "celsius": 51.0}


@pytest.fixture
def ollama(monkeypatch):
    """A 6 GB card and an Ollama that keeps what it is told."""
    o = SimpleNamespace(models=[], calls=[], card=CARD)
    monkeypatch.setattr(resources, "gpu", lambda: o.card)
    gpu.total_gb.cache_clear()

    def answer(d):
        return SimpleNamespace(ok=True, json=lambda: d, raise_for_status=lambda: None)

    def post(url, json=None, timeout=0):
        o.calls.append(json)
        if json.get("keep_alive") == 0:
            o.models = [m for m in o.models if m["name"] != json["model"]]
        elif not json.get("prompt"):
            o.models = [{"name": json["model"] + ":latest", "size": 5 * 1024 ** 3, "size_vram": 4 * 1024 ** 3}]
        return answer({"eval_count": 80, "eval_duration": 4e9 if "num_gpu" not in json["options"] else 1.6e10} if json.get("prompt") else {})
    monkeypatch.setattr(gpu.requests, "post", post)
    monkeypatch.setattr(gpu.requests, "get", lambda url, timeout=0: answer({"models": o.models}))
    yield o
    gpu.total_gb.cache_clear()


def test_the_model_is_loaded_once_and_with_the_usual_context(ollama):
    assert gpu.preload("mistral") and ollama.calls == [{"model": "mistral", "options": {"num_ctx": 4096}, "think": False}]
    assert not gpu.preload("mistral") and len(ollama.calls) == 1
    assert gpu.loaded() == [{"name": "mistral:latest", "gb": 5.0, "on_card": 80}]
    assert "80% on the card" in gpu.in_words()[0] and "setup" in gpu.in_words()[0]
    assert gpu.free() == ["mistral:latest"] and gpu.loaded() == [] and gpu.free() == []
    assert gpu.speed("mistral") == 20.0 and gpu.speed("mistral", card=False) == 5.0


def test_a_small_card_is_kept_for_the_language_model(ollama, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1, get_supported_compute_types=lambda d: {"float16", "int8_float16"}))
    assert shared_models._resolve_device(None) == "cpu" and shared_models._resolve_device("cuda") == "cuda"
    assert stt._resolve_device("auto", "float16") == ("cuda", "int8_float16") and stt._resolve_device("cpu", "int8") == ("cpu", "int8")
    ollama.card = {**CARD, "total_gb": 12.0}
    gpu.total_gb.cache_clear()
    assert stt._resolve_device("auto", "float16") == ("cuda", "float16") and not gpu.small()


def test_without_a_card_nothing_changes(ollama, monkeypatch):
    ollama.card = None
    gpu.total_gb.cache_clear()
    assert not gpu.preload("mistral") and ollama.calls == [] and not gpu.small() and "no NVIDIA" in gpu.in_words()[0]

    def off(*a, **k):
        raise requests.ConnectionError("off")
    monkeypatch.setattr(gpu.requests, "get", off)
    assert gpu.loaded() is None and gpu.free() == []


def test_a_full_but_idle_card_does_not_stop_background_work():
    r = resources.Resources()
    calm = {"cpu": 5.0, "free_ram_gb": 8.0, "free_disk_gb": 90.0}
    r.now = lambda: {**calm, "gpu": CARD}
    assert r.busy() == ""
    r.now = lambda: {**calm, "gpu": {**CARD, "used": 90.0}}
    assert "graphics card" in r.busy()


def test_ollamas_settings(monkeypatch):
    seen = []
    monkeypatch.setattr(gpu.sys, "platform", "win32")
    monkeypatch.setattr(gpu.subprocess, "run", lambda c, **k: seen.append(c) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert gpu.setup(True) == list(gpu.OLLAMA) and seen[0] == ["setx", "OLLAMA_FLASH_ATTENTION", "1"]
    assert gpu.setup(False) == list(gpu.OLLAMA) and seen[-1][:2] == ["reg", "delete"]
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    with pytest.raises(ValueError, match="OLLAMA_KV_CACHE_TYPE=q8_0"):
        gpu.setup(True)


@pytest.mark.parametrize("said", ["are you using my GPU", "hey hestia, does Hestia use my RTX 4050?", "free my gpu", "free up the graphics card for SolidWorks", "gpu status", "how is my graphics card"])
def test_what_you_say(said):
    from core.politeness import bare
    assert classify(bare(said)) == "tethys_graphics_card"


def test_other_words_about_graphics_stay():
    for t in ("limit gpu to 60 watts", "show my gpu power", "free up disk space", "how hot is my gpu"):
        assert classify(t) != "tethys_graphics_card", t
