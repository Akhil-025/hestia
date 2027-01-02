"""
core/model_router.py

Chooses which language model answers: the small local one for simple things, the large local one for hard things, and a
model on the internet only if you set one up, only for text that isn't private, and only within your monthly budget.

    models:
      small: qwen2.5:3b
      large: mistral
      cloud:
        enabled: false
        style: anthropic            # or openai, for any service with that interface
        url: https://api.anthropic.com
        model: your-model-name
        key: vault:anthropic
        dollars_per_million_in: 3
        dollars_per_million_out: 15
        dollars_per_month: 5
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)
#: Words that mark a text as yours alone. The caller's own mark always counts too.
_PRIVATE = re.compile(r"\b(?:my|mine|me|i|salary|bank|account|loan|password|diagnos\w+|medicine|medical|doctor|address|phone number|aadhaar|pan card|passport|upi)\b|\b\d{10,}\b|[\w.]+@[\w.]+", re.I)
_HARD = re.compile(r"\b(?:why|explain|compare|prove|derive|design|plan|analy[sz]e|evaluate|trade-?offs?|strategy|review|debug|optimi[sz]e|step by step|research)\b", re.I)


@dataclass(frozen=True)
class Choice:
    """Which model, why, and what it will take."""

    tier: str
    model: str
    why: str
    tokens_in: int
    tokens_out: int
    dollars: float
    seconds: float


def tokens(text: str) -> int:
    """About how many tokens a text has.

    Args:
        text (str): The request.

    Returns:
        int: One for each four Latin letters, more for other scripts.
    """
    latin = sum(c < "\u0250" for c in text)
    return max(1, round(latin / 4 + (len(text) - latin) / 1.5))


class ModelRouter:
    """Picks a model and asks it."""

    def __init__(self, config: Optional[dict], ollama: Optional[dict], usage_file: str = "data/hecate/model_usage.json", local: Optional[Callable[..., str]] = None, opener: Optional[Callable] = None) -> None:
        """Read the settings.

        Args:
            config (Optional[dict]): The ``models:`` section. Optional.
            ollama (Optional[dict]): The ``ollama:`` section. Optional.
            usage_file (str): Remembers speed and spending. Defaults to ``'data/hecate/model_usage.json'``.
            local (Optional[Callable[..., str]]): Asks a local model; Ollama when omitted. Optional.
            opener (Optional[Callable]): Sends a web request. Optional.
        """
        self.cfg, self.ollama, self._file = dict(config or {}), dict(ollama or {}), Path(usage_file)
        self.cloud = dict(self.cfg.get("cloud") or {})
        if local is None:
            from core.ollama_client import generate as local
        self._local, self._open = local, opener or urllib.request.urlopen
        self.hosts: Callable[[], list[tuple[str, int]]] = list       # other computers of yours that run Ollama
        try:
            self._use = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._use = {}

    def model(self, tier: str) -> str:
        """The model of a tier.

        Args:
            tier (str): ``small``, ``large`` or ``cloud``.

        Returns:
            str: Its name.
        """
        usual = str(self.ollama.get("model") or "mistral")
        return str(self.cloud.get("model") or "") if tier == "cloud" else str(self.cfg.get(tier) or usual)

    def spent(self) -> float:
        """What the internet model cost this month.

        Returns:
            float: Dollars.
        """
        return float((self._use.get("spent") or {}).get(time.strftime("%Y-%m"), 0.0))

    def choose(self, prompt: str, *, private: bool = True, hurry: bool = False, hard: Optional[bool] = None, answer: int = 400) -> Choice:
        """Pick a model.

        Args:
            prompt (str): What will be asked.
            private (bool): Whether it holds anything about you. Defaults to ``True``: say so only when it surely doesn't.
            hurry (bool): Whether a quick answer matters more than a good one. Defaults to ``False``.
            hard (Optional[bool]): Whether it is a hard question; judged from the words when omitted. Optional.
            answer (int): Tokens expected back. Defaults to ``400``.

        Returns:
            Choice: The model with its reason and estimate.
        """
        n = tokens(prompt)
        hard = bool(_HARD.search(prompt[-1500:])) or n > 1500 if hard is None else hard
        private = private or bool(_PRIVATE.search(prompt))
        price = (n * float(self.cloud.get("dollars_per_million_in", 0)) + answer * float(self.cloud.get("dollars_per_million_out", 0))) / 1e6
        if hard and not hurry and self.cloud.get("enabled") and self.cloud.get("key"):
            if private:
                why = "it stays here because it is about you"
            elif self.spent() + price > float(self.cloud.get("dollars_per_month", 0)):
                why = "this month's budget for internet models is used up"
            else:
                return Choice("cloud", self.model("cloud"), "it is hard and holds nothing about you", n, answer, round(price, 5), 8.0)
        else:
            why = "it is a hard question" if hard else "it is a simple question"
        tier = "large" if hard and not hurry else "small"
        speed = float((self._use.get("speed") or {}).get(self.model(tier), 15.0))
        return Choice(tier, self.model(tier), why, n, answer, 0.0, round(answer / max(0.5, speed) + n / max(5.0, speed * 12), 1))

    def ask(self, prompt: str, *, fmt: Optional[str] = None, timeout: float = 120.0, options: Optional[dict] = None, **how: Any) -> str:
        """Ask the model that fits; the other local model answers when it fails.

        Args:
            prompt (str): What the language model is asked.
            fmt (Optional[str]): ``json`` to get JSON. Optional.
            timeout (float): Seconds. Defaults to ``120.0``.
            options (Optional[dict]): For Ollama. Optional.
            **how (Any): As ``choose``.

        Returns:
            str: The answer.

        Raises:
            RuntimeError: When no model can be reached.
        """
        c = self.choose(prompt, **how)
        if (self.cfg.get("free") or {}).get("enabled") and c.why == "it is a hard question" and not fmt and how.get("private", True) is False and not _PRIVATE.search(prompt):
            from core import free_models
            try:
                started = time.monotonic()
                from core.aide import wrong_sums
                out, who = free_models.ask(prompt, most=max(256, c.tokens_out * 2), timeout=min(timeout, 45.0))
                logger.info("%s answered in %.1f s.", who, time.monotonic() - started)
                if bad := wrong_sums(out):
                    out += "\n(Worked out again: " + "; ".join(f"{s} should be {r}" for s, r in bad[:5]) + ".)"
                return out
            except ValueError as exc:
                logger.info("No free model on the internet answered (%s); the local one does.", exc)
        order = [c.tier] + [t for t in ("large", "small") if t != c.tier]
        last: Optional[Exception] = None
        for tier in dict.fromkeys(order):
            started = time.monotonic()
            try:
                out = self._cloud(prompt, c.tokens_out, timeout) if tier == "cloud" else self._near(prompt, self.model(tier), fmt, timeout, options)
                if out:
                    self._note(tier, self.model(tier), prompt, out, time.monotonic() - started)
                    return out
            except Exception as exc:
                last = exc
                logger.info("The %s model didn't answer (%s).", tier, type(exc).__name__)
        raise RuntimeError("No language model answers") from last

    def _near(self, prompt: str, model: str, fmt: Optional[str], timeout: float, options: Optional[dict]) -> str:
        """Ask Ollama here, then on your other computers.

        Args:
            prompt (str): What the language model is asked.
            model (str): The name of the language model.
            fmt (Optional[str]): The format.
            timeout (float): Seconds.
            options (Optional[dict]): Its options.

        Returns:
            str: The answer.

        Raises:
            Exception: The last failure.
        """
        last: Exception = RuntimeError("no host")
        for host, port in [(str(self.ollama.get("host") or "127.0.0.1"), int(self.ollama.get("port") or 11434)), *self.hosts()]:
            try:
                if out := self._local(prompt, model=model, host=host, port=port, fmt=fmt, timeout=timeout, options=options):
                    return out                                       # Ollama's client answers "" when it can't reach the model
            except Exception as exc:
                last = exc
        raise last

    def _cloud(self, prompt: str, most: int, timeout: float) -> str:
        """Ask the internet model.

        Args:
            prompt (str): What the language model is asked.
            most (int): Tokens expected; four times as many are allowed.
            timeout (float): Seconds.

        Returns:
            str: The answer.
        """
        url, key, style = str(self.cloud.get("url") or "").rstrip("/"), str(self.cloud["key"]), self.cloud.get("style", "openai")
        if not url.startswith("https://"):
            raise ValueError("models.cloud.url must be https")
        from core.redact import redact
        prompt = redact(prompt)
        from core import cloud_gate
        if cloud_gate.off():
            raise ValueError("the cloud is switched off")
        if what := cloud_gate.holds(prompt):
            raise ValueError(f"not sent, because it holds {what}")
        cloud_gate.note("the paid model", prompt)
        body: dict[str, Any] = {"model": self.model("cloud"), "max_tokens": max(256, most * 4), "messages": [{"role": "user", "content": prompt}]}
        head = {"x-api-key": key, "anthropic-version": "2023-06-01"} if style == "anthropic" else {"Authorization": f"Bearer {key}"}
        req = urllib.request.Request(url + ("/v1/messages" if style == "anthropic" else "/v1/chat/completions"), json.dumps(body).encode(), {"Content-Type": "application/json", **head})
        with self._open(req, timeout=timeout) as r:
            doc = json.loads(r.read().decode())
        return "".join(p.get("text", "") for p in doc["content"]) if style == "anthropic" else str(doc["choices"][0]["message"]["content"])

    def _note(self, tier: str, model: str, prompt: str, out: str, seconds: float) -> None:
        """Remember how fast a model was and what it cost.

        Args:
            tier (str): How strong the model is.
            model (str): The name of the language model.
            prompt (str): What was asked.
            out (str): The answer.
            seconds (float): How long it took.
        """
        if tier == "cloud":
            month, cost = time.strftime("%Y-%m"), (tokens(prompt) * float(self.cloud.get("dollars_per_million_in", 0)) + tokens(out) * float(self.cloud.get("dollars_per_million_out", 0))) / 1e6
            self._use.setdefault("spent", {})[month] = round(self.spent() + cost, 6)
        elif seconds > 0.2:
            old = (self._use.setdefault("speed", {})).get(model)
            v = tokens(out) / seconds
            self._use["speed"][model] = round(v if old is None else 0.8 * old + 0.2 * v, 2)
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            self._file.write_text(json.dumps(self._use), encoding="utf-8")
        except OSError:
            logger.debug("The model usage couldn't be saved.", exc_info=True)
