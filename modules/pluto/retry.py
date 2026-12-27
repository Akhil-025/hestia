"""

modules/pluto/retry.py
Retry decorator with exponential backoff and jitter.

"""


import time
import random
import functools
from typing import Type, Tuple, Optional, Callable, Any
import logging

logger = logging.getLogger(__name__)


def retry(
    max_retries: int = 3,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    delay: float = 1.0,
    backoff: float = 2.0,
    jitter: float = 0.5,
    give_up_on: Tuple[Type[Exception], ...] = (),
    on_retry: Optional[Callable[[int, Exception, float], None]] = None,
) -> Callable:
    """Retry decorator with exponential backoff and jitter.

    ``give_up_on``: exception types that propagate at once, without a retry
    (for example a rate-limit error, where retrying only makes it worse).
    ``on_retry(attempt, exc, wait_seconds)``: called just before each sleep,
    so callers can count retries. Both default to the old
    behaviour.

    Args:
        max_retries (int): Maximum retries. Defaults to ``3``.
        exceptions (Tuple[Type[Exception], ...]): The errors after which it is tried again. Defaults
            to ``(Exception,)``.
        delay (float): How many seconds to wait between tries. Defaults to ``1.0``.
        backoff (float): By how much the wait grows after each failure. Defaults to ``2.0``.
        jitter (float): How much chance is in the wait, so that not all ask at once. Defaults to
            ``0.5``.
        give_up_on (Tuple[Type[Exception], ...]): ``give_up_on``: exception types that propagate at once,
            without a retry (for example a rate-limit error, where retrying only makes it worse). Defaults to
            ``()``.
        on_retry (Optional[Callable[[int, Exception, float], None]]): Is told about each new try.
            Optional.

    Returns:
        Callable: The ``Callable``.
    """
    def decorator(func: Callable) -> Callable:
        """Wrap a function so that it is tried again after an error.

        Args:
            func (Callable): Function to call.

        Returns:
            Callable: The ``Callable``.
        """
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            """Call the function, wait longer after each failure, and give up in the end.

            Args:
                *args: Extra positional arguments, passed through.
                **kwargs: Extra keyword arguments, passed through.

            Returns:
                Any: What the wrapped function gives.
            """
            current_delay = delay
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except give_up_on:
                    raise
                except exceptions as e:
                    # Nothing is listening: retrying only wastes seconds.
                    if isinstance(e, ConnectionRefusedError) or "Connection refused" in str(e) \
                            or type(e).__name__ == "OperationalError":
                        logger.error(f"{func.__name__} failed without retry: {e}")
                        raise
                    if attempt == max_retries - 1:
                        logger.error(
                            f"All retries failed for {func.__name__}: {e}",
                            extra={"function": func.__name__, "attempt": attempt + 1}
                        )
                        raise
                    wait_time = current_delay * (1 + jitter * (random.random() * 2 - 1))
                    logger.warning(
                        f"Retry {attempt + 1}/{max_retries} for {func.__name__} "
                        f"after {wait_time:.2f}s: {e}",
                        extra={"function": func.__name__, "attempt": attempt + 1}
                    )
                    if on_retry is not None:
                        try:
                            on_retry(attempt + 1, e, wait_time)
                        except Exception:       # a broken hook must not break the retry
                            logger.exception("retry on_retry hook failed")
                    time.sleep(wait_time)
                    current_delay *= backoff
            return func(*args, **kwargs)  # fallback
        return wrapper
    return decorator