"""
core/free_models.py

Asks large language models on the internet that are free with a key. Two rules: a question goes there only when you say "ask the
cloud ..." (or switch on ``models.free.enabled`` for hard questions that hold nothing about you), and only that question is sent, never
your notes, files or the conversation. Passwords, keys, card numbers and one-time codes in it are hidden first (core/redact.py).

When one service has reached its free limit, the next one is asked.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable, Optional

from core import api_hub as hub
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


def configure(config: Optional[dict]) -> None:
    """Take other model names from ``models.free.models``.

    Args:
        config (Optional[dict]): The ``models.free`` section. Optional.
    """
    _models.clear()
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
    return [n for n in CHAIN if hub.ready(n)]


def ask(prompt: str, *, only: str = "", most: int = 900, timeout: float = 60.0) -> tuple[str, str]:
    """Ask the first free model that answers.

    Args:
        prompt (str): The question; this is sent, without anything that looks like a secret.
        only (str): One service, when you named it. Defaults to ``''``.
        most (int): Tokens of the answer. Defaults to ``900``.
        timeout (float): Seconds for each. Defaults to ``60.0``.

    Returns:
        tuple[str, str]: The answer, and which service and model gave it.
    """
    prompt = redact(prompt)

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
            body: dict[str, Any] = {"model": model, "max_tokens": most, "messages": [{"role": "user", "content": prompt}]}
            d = hub.get(name, url, body=body, ttl=0, timeout=timeout) or {}
            return re.sub(r"<think>.*?</think>", "", str(d["choices"][0]["message"].get("content") or ""), flags=re.S).strip()
        return send
    names = [only] if only else list(CHAIN)
    source, out = hub.first(*((n, one(n)) for n in names))
    sid = next(n for n in names if hub.service(n).name == source)
    return out, f"{source}, {_models.get(sid) or CHAIN[sid][1]}"
