"""One door to the language model on this computer.

Modules call ``HestiaLLM.generate`` and don't need to know which model runs or where.
"""

# core/llm.py

from core.ollama_client import generate, generate_stream


class HestiaLLM:
    """
    Thin wrapper around the Ollama generate function.
    Passed as a dependency to modules that need LLM access (Athena, Mnemosyne, Iris).
    Not a BaseModule — this is infrastructure, not a capability.
    """

    def __init__(self, host: str, port: int, model: str):
        """Initialise the ``HestiaLLM``.

        Args:
            host (str): Host name or address.
            port (int): TCP port.
            model (str): Name of the model to use.
        """
        self.host  = host
        self.port  = port
        self.model = model

    def generate(self, prompt: str, fmt: str = None, options: dict = None) -> str:
        """Callers must specify fmt explicitly (e.g. fmt="json") when they need structured output.
        Auto-detecting JSON from a trailing "}" in the prompt text was unreliable and has been removed.
        `options` (e.g. {"temperature": 0.2}) is forwarded to Ollama as-is. Left as None by default so
        existing callers (chat, etc.) keep Ollama's normal sampling behaviour; analytical/JSON callers
        should pass a low temperature explicitly.

        Args:
            prompt (str): Prompt sent to the language model.
            fmt (str): The form of the answer, such as ``json``. Optional.
            options (dict): Settings. Optional.

        Returns:
            str: The generated result.
        """
        return generate(
            prompt,
            model=self.model,
            host=self.host,
            port=self.port,
            fmt=fmt,
            options=options,
        )

    def generate_stream(self, prompt: str, options: dict = None):
        """Streaming counterpart to generate() — yields text pieces as the
        model produces them instead of returning one finished string.
        No `fmt` parameter: streaming and structured/JSON output don't mix
        (you can't parse a partial JSON object), so callers wanting
        schema-constrained output should keep using generate().

        Args:
            prompt (str): Prompt sent to the language model.
            options (dict): Settings. Optional.

        Returns:
            The generated stream.
        """
        return generate_stream(
            prompt,
            model=self.model,
            host=self.host,
            port=self.port,
            options=options,
        )