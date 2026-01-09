"""
Retry utilities for TTS clients.

This module provides retry decorators that can be used across all TTS client
implementations.
"""

import logging
from collections.abc import Callable
from functools import wraps
from typing import Any, Optional, TypeVar

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# Type variable for decorated functions
F = TypeVar("F", bound=Callable[..., Any])


def tts_retry(
    max_attempts: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 60.0,
    logger: Optional[logging.Logger] = None,
) -> Callable[[F], F]:
    """
    Retry decorator for TTS operations.

    Args:
        max_attempts: Maximum number of retry attempts
        min_wait: Minimum wait time between retries (seconds)
        max_wait: Maximum wait time between retries (seconds)
        logger: Logger instance for retry messages

    Returns:
        Decorator function
    """

    def decorator(func: F) -> F:
        @wraps(func)
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=2, min=min_wait, max=max_wait),
            retry=retry_if_exception_type(Exception),
            before_sleep=before_sleep_log(
                logger or logging.getLogger(__name__), logging.WARNING
            ),
        )
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        return wrapper  # type: ignore

    return decorator


def api_retry(
    max_attempts: int = 5,
    min_wait: float = 2.0,
    max_wait: float = 120.0,
) -> Callable[[F], F]:
    """
    Retry decorator specifically for API calls with longer waits.

    Args:
        max_attempts: Maximum number of retry attempts
        min_wait: Minimum wait time between retries (seconds)
        max_wait: Maximum wait time between retries (seconds)

    Returns:
        Decorator function
    """

    def decorator(func: F) -> F:
        @wraps(func)
        @retry(
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential(multiplier=2, min=min_wait, max=max_wait),
            retry=retry_if_exception_type(Exception),
        )
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        return wrapper  # type: ignore

    return decorator
