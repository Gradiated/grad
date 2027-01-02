"""Access to a CLI-owned login. The CLI alone rotates refresh tokens."""

from collections.abc import Callable
from concurrent.futures import Future
import os
import subprocess
import threading
import time
from typing import TypeVar
from weakref import WeakSet

from . import _login_cli
from ._errors import GradConfigError, LoginUnavailable

ERROR = "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login."
_T = TypeVar("_T")
_RENEW_EARLY = 30
_RENEW_COOLDOWN = 5
_EXPIRY_GUARD = 5  # Leave time for a request to reach the server.
_PUBLISH_GRACE = 5  # Allow cleanup and publication after the CLI returns.


def _locked(lock: threading.RLock, action: Callable[[], _T], timeout: float = -1) -> _T:
    # A signal handler must not enter a half-updated login or release the
    # interrupted call's acquisition. Login transitions never nest.
    owned = getattr(lock, "_is_owned", None)
    if owned is not None and owned():
        raise GradConfigError(ERROR)
    # On CPython 3.14 an interrupt can land after RLock.__enter__ acquires
    # the lock but before a with statement installs its cleanup handler.
    # Protect both native calls, including when there is no deadline.
    try:
        if lock.acquire(timeout=timeout):
            result = action()
            lock.release()
            return result
    except BaseException:
        try:
            lock.release()
        except RuntimeError:
            pass  # An RLock cannot release another thread's acquisition.
        raise
    raise TimeoutError("timed out")


class _Renewal(Future[str | None]):
    def __init__(self) -> None:
        super().__init__()
        # Bound followers' waits separately from the lifetime of the CLI.
        self.started = time.monotonic()
        self.until = self.started + _login_cli.HELPER_TIMEOUT + _PUBLISH_GRACE
        self.helper_lock = threading.Lock()
        self.helper_owner: threading.Thread | None = None
        self.dispatched = False
        self.error = ERROR
        # A previous grant can survive a missing CLI or bad invocation, but
        # only temporary exchange failures should make polling retry.
        self.transient_failure = False
        self.retryable = False
        self.previous: tuple[str, float] | None = None


_logins: WeakSet["CliLogin"] = WeakSet()


def _reset_after_fork() -> None:
    for login in _logins:
        login._reset()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


class CliLogin:
    def __init__(self, base_url: str, profile: str, session: str):
        self._args = [
            "__sdk-credential",
            f"--profile={profile}",
            f"--base-url={base_url}",
            "--confirm",
        ]
        self._session = session
        self._grant: tuple[str, float] | None = None
        self._renew_after = 0.0
        self._rejected: dict[str, float] = {}
        self._reset()
        _logins.add(self)

    def _reset(self) -> None:
        # A cached grant keeps its original expiry across fork. Locks and
        # pending work belong to threads that may exist only in the parent.
        self._lock = threading.RLock()
        self._pending: _Renewal | None = None

    def _in_flight(self) -> _Renewal | None:
        # Under the login lock, any caller can finish an interrupted publication.
        # Detach before consulting the cache so rejection and expiry still apply.
        pending = self._pending
        if pending is None:
            return None
        if self._grant is None and not pending.transient_failure and not pending.done():
            owner = pending.helper_owner
            if time.monotonic() < pending.until or (owner and owner.is_alive() and pending.helper_lock.locked()):
                return pending
            if owner is None:
                # The startup deadline elapsed before the CLI was authorized.
                pending.retryable = True
        self._publish(pending)
        return None

    def _usable(self, grant: tuple[str, float] | None, margin: int) -> tuple[str, float] | None:
        if grant and grant[0] not in self._rejected and time.monotonic() + margin < grant[1]:
            return grant
        return None

    def _prune_rejections(self) -> None:
        now = time.monotonic()
        self._rejected = {key: until for key, until in self._rejected.items() if now < until}

    def _invalidate(self, token: str, pending: _Renewal | None) -> None:
        # A delayed 401 must not undo the rejection of a newer grant.
        self._prune_rejections()
        self._rejected[token] = time.monotonic() + _login_cli.MAX_GRANT_SECONDS
        if self._grant and self._grant[0] == token:
            self._grant = None
        if pending and pending.previous and pending.previous[0] == token:
            pending.previous = None

    def reject(self, token: str) -> None:
        """Invalidate on receipt of a 401, even if the request cannot replay."""
        _locked(self._lock, lambda: self._invalidate(token, self._in_flight()))

    def token(self, rejected: str | None = None, *, deadline: float | None = None) -> str:
        # Only the owner runs the CLI. Overlapping callers share its result.
        owner: _Renewal | None = None

        def select() -> str | _Renewal:
            nonlocal owner
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError("timed out")
            pending = self._in_flight()
            if rejected is not None:
                self._invalidate(rejected, pending)
            if pending is None:
                # A failed background exchange should not launch a CLI per
                # request. Rejection and the expiry guard still take precedence.
                margin = _EXPIRY_GUARD if now < self._renew_after else _RENEW_EARLY
                cached = self._usable(self._grant, margin)
                if cached is not None:
                    return cached[0]
                owner = pending = _Renewal()
                pending.previous = self._usable(self._grant, _EXPIRY_GUARD)
                self._grant = None
                self._pending = pending
            return pending

        try:
            timeout = -1.0 if deadline is None else min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))
            pending = _locked(self._lock, select, timeout)
            if isinstance(pending, str):
                return pending

            if owner is not None:
                if deadline is None and owner.previous is None:
                    self._refresh(owner)
                else:
                    # Do not let a worker start an exchange if Thread.start
                    # itself was interrupted before the handoff completed.
                    with owner.helper_lock:
                        try:
                            threading.Thread(target=self._refresh, args=(owner, True), daemon=True).start()
                        except RuntimeError:
                            self._mark_transient(owner, retryable=True)
                        else:
                            owner.dispatched = True
        finally:
            if owner is not None and not owner.dispatched and not owner.done():
                self._finish(owner)

        # Proactive renewal should never stall a request with a usable grant.
        # Recheck after dispatch in case another request received a 401.
        if pending.previous is not None:
            current = self._current(deadline)
            if isinstance(current, str):
                return current
        return self._wait(pending, deadline)

    def _current(self, deadline: float | None, issued: str | None = None) -> str | _Renewal | None:
        # A waiter can wake after a 401, expiry, or another renewal. Only
        # consult the login's current grant, never a retired future's copy.
        # Publication wakes followers while the publisher still owns the lock.
        # The immutable tuple can be read directly if it is still current.
        grant = self._grant
        if grant and grant[0] == issued and self._usable(grant, 0) and self._grant is grant:
            return grant[0]

        def current() -> str | _Renewal | None:
            pending = self._in_flight()
            grant = pending.previous if pending is not None else self._grant
            margin = 0 if grant and grant[0] == issued else _EXPIRY_GUARD
            usable = self._usable(grant, margin)
            return usable[0] if usable else pending

        timeout = -1.0 if deadline is None else min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))
        return _locked(self._lock, current, timeout)

    def _wait(self, pending: _Renewal, deadline: float | None) -> str:
        # A faster caller may have already rejected this result and started a
        # replacement. Join it once without launching work or resetting the deadline.
        for _ in range(2):
            token = self._result(pending, deadline)
            if token is None and not pending.transient_failure:
                break
            current = self._current(deadline, token)
            if isinstance(current, str):
                return current
            if current is None or current is pending:
                break
            pending = current
        if pending.retryable:
            raise LoginUnavailable(pending.error)
        raise GradConfigError(pending.error)

    def _result(self, pending: _Renewal, deadline: float | None) -> str | None:
        # Ctrl-C can interrupt Future.set_result after it marks the result
        # complete but before it wakes waiters. Recheck even without a deadline.
        def recover() -> None:
            if deadline is not None and time.monotonic() >= deadline:
                return
            if self._pending is pending:
                self._in_flight()

        while True:
            until = pending.until if deadline is None else min(pending.until, deadline)
            wait = min(0.25, max(0.0, until - time.monotonic()))
            try:
                return pending.result(timeout=wait)
            except TimeoutError:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise
                if not pending.helper_lock.locked() or now >= pending.until:
                    # Let a publisher finish within the caller budget.
                    grace = 0.01 if now >= pending.until else 0.0
                    if deadline is not None:
                        grace = min(grace, max(0.0, deadline - time.monotonic()))
                    try:
                        _locked(self._lock, recover, grace)
                    except TimeoutError:
                        pass  # A publisher may still hold the lock.
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("timed out") from None
                if now >= pending.until and not pending.done():
                    raise LoginUnavailable(ERROR) from None

    def _save(self, grant: tuple[str, int], started: float) -> None:
        token, ttl = grant
        self._prune_rejections()
        self._renew_after = 0.0
        self._grant = self._usable((token, started + ttl), 0)
        if self._grant is None and self._pending is not None:
            # An unusable response is not a refusal of the previous grant.
            self._pending.transient_failure = True

    def _mark_transient(self, pending: _Renewal, *, retryable: bool = False) -> None:
        # A late helper cannot change the outcome of an abandoned renewal.
        def mark() -> None:
            if self._pending is pending and not pending.done():
                pending.retryable = retryable
                pending.transient_failure = True

        _locked(self._lock, mark)

    def _publish(self, pending: _Renewal) -> None:
        """Complete a renewal under the login lock, including interrupted saves."""
        if self._pending is not pending:
            return
        try:
            if not pending.done():
                if pending.transient_failure:
                    self._grant = self._usable(pending.previous, _EXPIRY_GUARD)
                    if self._grant is not None:
                        self._renew_after = time.monotonic() + _RENEW_COOLDOWN
                    pending.set_result(None)  # Waiters must recheck the fallback.
                else:
                    self._grant = self._usable(self._grant, 0)
                    pending.set_result(self._grant[0] if self._grant else None)
        finally:
            if pending.done():
                self._pending = None

    def _finish(self, pending: _Renewal) -> None:
        _locked(self._lock, lambda: self._publish(pending))

    def _refresh(self, pending: _Renewal, background: bool = False) -> None:
        try:
            # Cover startup, the exchange and cleanup. A delayed worker must
            # still own this renewal before it can run the CLI.
            with pending.helper_lock:
                if background and not pending.dispatched:
                    return
                if not _locked(self._lock, lambda: self._pending is pending):
                    return
                try:
                    grant = self._exchange(pending)
                except (OSError, subprocess.TimeoutExpired) as exc:
                    # Local I/O errors, timeouts and CLI endpoint outages
                    # permit fallback. Session refusals and bad replies do not.
                    self._mark_transient(pending, retryable=isinstance(exc, (ConnectionError, TimeoutError, subprocess.TimeoutExpired)))
                    return

                def save() -> None:
                    if self._pending is pending:
                        self._save(grant, pending.started)

                _locked(self._lock, save)
        except _login_cli.UsageError:
            pending.error = _login_cli.USAGE_ERROR
            self._mark_transient(pending)
        except Exception:
            # The helper handles credentials. Never forward its exception or
            # traceback to a caller, a shared Future, or threading.excepthook.
            pass
        finally:
            self._finish(pending)

    def _exchange(self, pending: _Renewal) -> tuple[str, int]:
        def authorize() -> float:
            now = time.monotonic()
            if self._pending is not pending or now >= pending.until:
                raise TimeoutError("timed out")
            # No grant can be issued before confirmation. Exclude startup
            # from both the exchange budget and the cached grant's age.
            pending.started = now
            until = now + _login_cli.HELPER_TIMEOUT
            pending.until = until + _PUBLISH_GRACE
            pending.helper_owner = threading.current_thread()
            return until

        return _login_cli.exchange(
            self._args, self._session, pending.until,
            lambda: _locked(self._lock, authorize, max(0.0, pending.until - time.monotonic())),
        )
