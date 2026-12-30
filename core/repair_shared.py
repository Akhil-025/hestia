"""Code that several modules used to have copies of: asking a language model, and finding reminders by their text."""
import json

def shared_llm(self, prompt, generate, LLMError):
    """Ask a module's language model for text.

    Args:
        self (Any): The module's client, with ``_llm_instance`` and ``_cfg``.
        prompt (str): The question.
        generate (Callable): Asks Ollama when the client has no model of its own.
        LLMError (type): What to raise when nothing comes back.

    Returns:
        str: The answer.

    Raises:
        LLMError: When the answer is empty.
    """
    if self._llm_instance is not None:
        result = self._llm_instance.generate(prompt)
    else:
        result = generate(
            prompt,
            model=self._cfg.model,
            host=self._cfg.host,
            port=self._cfg.port,
        )
    if not result or not result.strip():
        raise LLMError("LLM returned an empty response.")
    return result.strip()

def shared_llm_json(self, prompt, generate, LLMResponseError, fit, shape_of):
    """Ask a module's language model for JSON.

    Args:
        self (Any): The module's client, with ``_llm_instance`` and ``_cfg``.
        prompt (str): The question.
        generate (Callable): Asks Ollama when the client has no model of its own.
        LLMResponseError (type): What to raise for an unusable answer.
        fit (Callable): Puts the answer in the expected form.
        shape_of (Callable): Reads that form from the prompt.

    Returns:
        Any: The parsed answer.

    Raises:
        LLMResponseError: When it is empty or isn't JSON.
    """
    if self._llm_instance is not None:
        raw = self._llm_instance.generate(prompt, fmt="json")
    else:
        raw = generate(
            prompt,
            model=self._cfg.model,
            host=self._cfg.host,
            port=self._cfg.port,
            fmt="json",
        )
    if not raw or not raw.strip():
        raise LLMResponseError("LLM returned an empty JSON response.")
    try:
        return fit(json.loads(raw), shape_of(prompt))
    except json.JSONDecodeError as exc:
        raise LLMResponseError(
            f"LLM response is not valid JSON: {exc}"
        ) from exc

def shared_find_reminders_by_text(self, needle, status='pending'):
    """Reminders whose text holds some words.

    Args:
        self (Any): A store with a ``_conn``.
        needle (str): The words.
        status (Optional[str]): Only those in this state; None for all, the latest first. Defaults to ``'pending'``.

    Returns:
        list[dict]: The reminders.
    """
    like = "%" + str(needle).strip().lower().replace("%", "").replace("_", "") + "%"
    if status is None:
        cur = self._conn.execute(
            "SELECT * FROM reminders WHERE lower(text) LIKE ? "
            "ORDER BY julianday(fired_at) DESC, id DESC", (like,))
    else:
        cur = self._conn.execute(
            "SELECT * FROM reminders WHERE status = ? AND lower(text) LIKE ? "
            "ORDER BY due_time IS NULL, julianday(due_time), id",
            (status, like),
        )
    return [dict(r) for r in cur.fetchall()]

