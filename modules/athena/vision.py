"""Describe pages without text by a model that can see."""

#athena/vision.py

import base64
import logging
import requests
from io import BytesIO

logger = logging.getLogger(__name__)


class VisionModel:
    """Vision model."""
    def __init__(self, model="llava"):
        """Initialise the ``VisionModel``.

        Args:
            model (str): Name of the model to use. Defaults to ``'llava'``.
        """
        self.model = model
        self.url = "http://127.0.0.1:11434/api/generate"

    def _encode_image(self, image):
        """Turn a picture into text that can be sent.

        Args:
            image: The image to work on.

        Returns:
            The value of ``base64.b64encode(buffer.getvalue()).decode()``.
        """
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    def describe(self, image) -> str:
        """Say what is in a picture; empty when that fails.

        Args:
            image: The image to work on.

        Returns:
            str: The text.
        """
        try:
            img_b64 = self._encode_image(image)

            payload = {
                "model": self.model,
                "prompt": "Describe this engineering diagram clearly and concisely.",
                "images": [img_b64],
                "stream": False
            }

            response = requests.post(self.url, json=payload, timeout=30)
            response.raise_for_status()

            return response.json().get("response", "").strip()

        except Exception as e:
            logger.warning("[VisionModel] describe() failed: %s", e, exc_info=True)
            return ""