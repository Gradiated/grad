"""One shared event-loop thread for ``async def`` environment methods and tools.

Rollouts run on worker threads; an awaitable an environment returns is run here with
``run_coroutine_threadsafe``, so many rollouts share one loop (and its connections) and a
timed-out call can be cancelled.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import threading
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, TypeVar

T = TypeVar("T")

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_tls = threading.local()


def loop() -> asyncio.AbstractEventLoop:
    """The shared loop, started on first use (a daemon thread)."""
    global _loop
    with _lock:
        if _loop is None or _loop.is_closed():
            new = asyncio.new_event_loop()
            threading.Thread(target=new.run_forever, name="grad-env-loop", daemon=True).start()
            _loop = new
        return _loop


def submit(awaitable: Awaitable[T]) -> concurrent.futures.Future[T]:
    """Schedule ``awaitable`` on the shared loop."""

    async def run() -> T:
        return await awaitable

    return asyncio.run_coroutine_threadsafe(run(), loop())


@contextlib.contextmanager
def track_calls(
    on_submit: Callable[[concurrent.futures.Future[Any]], None],
    on_clear: Callable[[], None],
    on_cancelled: Callable[[], BaseException],
) -> Iterator[None]:
    """Track awaitables resolved via :func:`resolve` on the current thread so they can be cancelled."""
    prev = getattr(_tls, "tracker", None)
    _tls.tracker = (on_submit, on_clear, on_cancelled)
    try:
        yield
    finally:
        _tls.tracker = prev


def resolve(value: Any, *, timeout: float | None = None) -> Any:
    """``value``, or its result when it is awaitable (run on the shared loop, blocking this thread)."""
    if not hasattr(value, "__await__"):
        return value
    tracker = getattr(_tls, "tracker", None)
    cf = submit(value)
    if tracker is not None:
        on_submit, on_clear, on_cancelled = tracker
        try:
            on_submit(cf)
            return cf.result(timeout=timeout)
        except concurrent.futures.CancelledError:
            raise on_cancelled() from None
        except concurrent.futures.TimeoutError:
            cf.cancel()
            raise TimeoutError(f"async call did not finish within {timeout}s") from None
        finally:
            on_clear()
    try:
        return cf.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        cf.cancel()
        raise TimeoutError(f"async call did not finish within {timeout}s") from None
