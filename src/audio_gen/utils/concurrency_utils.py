"""Concurrency utilities for rate limiting API calls."""

import functools
import threading
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., object])

_named_semaphores: dict[str, threading.Semaphore] = {}
_semaphore_lock = threading.Lock()


def concurrency_slots(slots: int, lock_name: str) -> Callable[[F], F]:
    """Limit concurrent executions to 'slots' threads for a given lock_name."""
    with _semaphore_lock:
        if lock_name not in _named_semaphores:
            _named_semaphores[lock_name] = threading.Semaphore(slots)

    semaphore = _named_semaphores[lock_name]

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with semaphore:
                return func(*args, **kwargs)
        return wrapper  # type: ignore
    return decorator

