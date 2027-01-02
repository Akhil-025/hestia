"""
core/free_models.py

Asks large language models on the internet that are free with a key. A question goes there when you say "ask the cloud ...", or by itself
with ``models.free.enabled`` when it is about the world and not about you (``core/cloud_gate.py`` decides). That question is sent with what
Hestia calculated or looked up in public for it (``core/aide.py``), never your notes, files, memory or earlier talk about you. Secrets are hidden first (core/redact.py), and a text that holds something of yours is
refused here, whoever asks.

When one service has reached its free limit or doesn't answer, the next one is asked, and the first one rests for a while. When none is
left, the caller goes on with the model on this computer.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable, Optional

from core import api_hub as hub
from core import cloud_gate
from core.redact import redact

logger = logging.getLogger(__name__)

#: In the order they are asked: address and model. ``models.free.models`` in the config can name other models.
CHAIN: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "openai/gpt-oss-120b"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "gemini-flash-latest"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "openrouter/free"),
    "mistral_cloud": ("https://api.mistral.ai/v1/chat/completions", "mistral-small-latest"),
    "nvidia": ("https://integrate.api.nvidia.com/v1/chat/completions", "openai/gpt-oss-120b"),
    "cloudflare": ("https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions", "@cf/openai/gpt-oss-120b"),
    "sambanova": ("https://api.sambanova.ai/v1/chat/completions", "gpt-oss-120b"),
    "cohere": ("https://api.cohere.ai/compatibility/v1/chat/completions", "command-a-03-2025"),
    "huggingface": ("https://router.huggingface.co/v1/chat/completions", "openai/gpt-oss-120b"),
}
_NAMES = {"groq": "groq", "gemini": "gemini", "google": "gemini", "openrouter": "openrouter", "open router": "openrouter", "mistral": "mistral_cloud", "nvidia": "nvidia", "cloudflare": "cloudflare", "sambanova": "sambanova", "cohere": "cohere", "hugging face": "huggingface", "huggingface": "huggingface"}
_models: dict[str, str] = {}
_order: list[str] = []                                             # ``models.free.order``; all of them when empty
_rest: dict[str, float] = {}                                       # service -> when it may be asked again
_state = {"enabled": False}


class Private(ValueError):
    """The text holds something of yours, so it wasn't sent."""


def on() -> bool:
    """Whether Hestia may use them by herself.

    Returns:
        bool: ``models.free.enabled``, unless you switched the cloud off, and only when at least one has a key.
    """
    return _state["enabled"] and not cloud_gate.off() and bool(available())


def configure(config: Optional[dict]) -> None:
    """Take the switch, the order and other model names from the config.

    Args:
        config (Optional[dict]): The ``models.free`` section. Optional.
    """
    _models.clear()
    _rest.clear()
    _state["enabled"] = bool((config or {}).get("enabled"))
    _order[:] = [k for k in (str(x).lower() for x in (config or {}).get("order") or []) for k in [_NAMES.get(k, k)] if k in CHAIN]
    _models.update({k: str(v) for k, v in ((config or {}).get("models") or {}).items() if k in CHAIN and v})


def named(word: str) -> str:
    """The service a person means.

    Args:
        word (str): Such as "gemini"; "the cloud" means whichever answers.

    Returns:
        str: Its short name, or "".
    """
    return _NAMES.get(word.strip().lower(), "")


def available() -> list[str]:
    """The services that have a key.

    Returns:
        list[str]: Their short names, in the order they are asked.
    """
    return [n for n in _order or CHAIN if hub.ready(n)]


def ask(prompt: str, *, only: str = "", most: int = 900, timeout: float = 60.0, agreed: bool = False) -> tuple[str, str]:
    """Ask the first free model that answers.

    Args:
        prompt (str): The question; this is sent, without anything that looks like a secret.
        only (str): One service, when you named it. Defaults to ``''``.
        most (int): Tokens of the answer. Defaults to ``900``.
        timeout (float): Seconds for each. Defaults to ``60.0``.
        agreed (bool): You saw this very text and said yes to sending it. Defaults to ``False``.

    Returns:
        tuple[str, str]: The answer, and which service and model gave it.

    Raises:
        Private: When it holds something of yours and you didn't agree.
        ValueError: When none answers.
    """
    prompt = redact(prompt)
    if cloud_gate.off():
        raise ValueError("You switched the cloud off. Say \"switch the cloud on\" to use it again")
    if not agreed and (what := cloud_gate.holds(prompt.replace("[hidden]", ""))):
        raise Private(f"I didn't send that, because it holds {what}")

    if agreed:
        with cloud_gate.agreed():
            return _chain(prompt, only, most, timeout)
    return _chain(prompt, only, most, timeout)


def _chain(prompt: str, only: str, most: int, timeout: float) -> tuple[str, str]:
    """Ask one after the other.

    Args:
        prompt (str): What is sent.
        only (str): One service, or "".
        most (int): Tokens of the answer.
        timeout (float): Seconds for each.

    Returns:
        tuple[str, str]: The answer, and which service and model gave it.

    Raises:
        ValueError: When none answers.
    """
    def one(name: str) -> Callable[[], str]:
        """How to ask one service.

        Args:
            name (str): Its short name.

        Returns:
            Callable[[], str]: Asks it.
        """
        def send() -> str:
            """Ask it.

            Returns:
                str: The answer without the model's notes to itself.
            """
            url, model = CHAIN[name][0], _models.get(name) or CHAIN[name][1]
            for e in hub.service(name).env[1:]:
                url = url.replace("{" + e + "}", hub.key(e))
            body: dict[str, Any] = {"model": model, "max_tokens": most, "messages": [{"role": "user", "content": prompt if prompt.startswith("Today is ") else f"Today is {time.strftime('%A, %d %B %Y')}.\n\n{prompt}"}]}
            cloud_gate.note(name, prompt)                          # before it leaves, so that a failed try is in the list too
            try:
                d = hub.get(name, url, body=body, ttl=0, timeout=timeout) or {}
                out = re.sub(r"<think>.*?</think>", "", str(d["choices"][0]["message"].get("content") or ""), flags=re.S).strip()
            except (ValueError, KeyError, IndexError, TypeError):
                _rest[name] = time.monotonic() + 600
                raise
            _rest.pop(name, None)
            return out
        return send
    names = [only] if only else [n for n in _order or CHAIN if time.monotonic() >= _rest.get(n, 0)]
    if not names:
        raise ValueError("The free models are all resting after a limit or a fault. I try them again in a few minutes")
    source, out = hub.first(*((n, one(n)) for n in names))
    sid = next(n for n in names if hub.service(n).name == source)
    return out, f"{source}, {_models.get(sid) or CHAIN[sid][1]}"
