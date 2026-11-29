"""One shared event-loop thread for ``async def`` environment methods and tools.

Rollouts run on worker threads; an awaitable an environment returns is run here with
``run_coroutine_threadsafe``, so many rollouts share one loop (and its connections) and a
timed-out call can be cancelled.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections.abc import Awaitable
from typing import Any, TypeVar

T = TypeVar("T")

_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None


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


def resolve(value: Any) -> Any:
    """``value``, or its result when it is awaitable (run on the shared loop, blocking this thread)."""
    if not hasattr(value, "__await__"):
        return value
    return submit(value).result()
