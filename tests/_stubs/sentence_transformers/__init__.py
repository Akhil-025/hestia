import hashlib
class SentenceTransformer:
    """Sentence transformer."""
    def __init__(self, model_name, device='cpu'):
        """Initialise the instance.

        Args:
            model_name: The model name.
            device (str): The device. Defaults to ``'cpu'``.
        """
        self.model_name = model_name
    def encode(self, batch, show_progress_bar=False, normalize_embeddings=True):
        """Encode the ``SentenceTransformer``.

        Args:
            batch: The batch.
            show_progress_bar (bool): If True, show progress bar. Defaults to ``False``.
            normalize_embeddings (bool): If True, normalize embeddings. Defaults to ``True``.

        Returns:
            The result of encode.
        """
        out = []
        for text in batch:
            h = hashlib.sha256(text.encode()).digest()
            vec = [b / 255.0 for b in h[:8]]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return _FakeArr(out)
class _FakeArr(list):
    """Fake arr used in place of the real one."""
    def tolist(self): 
        """Return the tolist.

        Returns:
            The tolist.
        """
        return list(self)
