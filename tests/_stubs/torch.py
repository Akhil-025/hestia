class _Cuda:
    """Cuda."""
    @staticmethod
    def is_available(): 
        """Return whether available.

        Returns:
            True if so, otherwise False.
        """
        return False
    @staticmethod
    def set_device(i): 
        """Set device.

        Args:
            i: The i.
        """
        pass
cuda = _Cuda()


# Libraries such as scikit-learn, LightGBM and XGBoost look for ``torch.Tensor`` once "torch" is in sys.modules,
# so a stub without these names breaks unrelated tests that run later in the same session.
__version__ = "0.0.0-stub"
__hestia_stub__ = True


class Tensor:  # never instantiated; exists only so isinstance(x, torch.Tensor) checks are False
    """Tensor."""
    pass


class device:  # noqa: N801 - mirrors torch.device
    """Device."""
    def __init__(self, *a, **k):
        """Initialise the instance.

        Args:
            *a: Extra positional arguments, passed through.
            **k: Extra keyword arguments, passed through.
        """
        self.type = "cpu"


def is_tensor(obj):
    """Return whether tensor.

    Args:
        obj: The obj.

    Returns:
        True if so, otherwise False.
    """
    return False
