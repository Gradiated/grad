"""Access to a CLI-owned login. The CLI alone rotates refresh tokens."""

from collections.abc import Callable
from concurrent.futures import Future
import errno
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TypeVar
from weakref import WeakSet

from ._errors import GradConfigError

ERROR = "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login."
_USAGE_ERROR = (
    "Grad CLI rejected the login arguments. Check the profile, server URL and grad --version. "
    "If the CLI is out of date, upgrade the Grad CLI on PATH."
)
if os.name == "nt":
    _USAGE_ERROR += " The SDK ignores the current directory and relative PATH entries on Windows."
_HELPER_TIMEOUT = 65
_T = TypeVar("_T")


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
        self.until = time.monotonic() + _HELPER_TIMEOUT + 5
        self.helper_lock = threading.Lock()
        self.helper_owner: threading.Thread | None = None
        self.dispatched = False
        self.error = ERROR


def _windows_cli(path: str) -> str:
    # Windows searches the working directory before PATH for bare executables.
    for entry in path.split(";"):
        directory = entry.strip('"')
        if not Path(directory).is_absolute():
            continue
        candidate = os.path.join(directory, "grad.exe")
        if os.path.isfile(candidate) and not os.path.samefile(directory, os.curdir):
            return candidate
    raise FileNotFoundError("Grad CLI unavailable")


def _read_pipe(child: subprocess.Popen[bytes], until: float, limit: int) -> bytearray:
    """Drain the pipe as the CLI writes, without daemon threads or disk files."""
    assert child.stdout is not None
    fd = child.stdout.fileno()
    data = bytearray()
    if sys.platform == "win32":
        import _winapi
        import msvcrt

        handle = msvcrt.get_osfhandle(fd)
    else:
        import select

        poller = select.poll() if hasattr(select, "poll") else None
        if poller is not None:
            poller.register(fd, select.POLLIN)
        else:
            # select() cannot handle high-numbered file descriptors.
            os.set_blocking(fd, False)

    while len(data) < limit:
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired("grad", _HELPER_TIMEOUT)
        size = limit - len(data)
        try:
            if sys.platform == "win32":
                # Windows pipes cannot be selected, and Python 3.11 cannot
                # put them into nonblocking mode. Only read available bytes.
                size = min(size, int(_winapi.PeekNamedPipe(handle)[0]))
                if size == 0:
                    time.sleep(min(0.01, remaining))
                    continue
            elif poller is not None and not poller.poll(remaining * 1000):
                raise subprocess.TimeoutExpired("grad", _HELPER_TIMEOUT)
            chunk = os.read(fd, size)
        except BlockingIOError:
            time.sleep(min(0.01, remaining))
            continue
        except BrokenPipeError:
            break
        if not chunk:
            break
        data.extend(chunk)

    return data


def _read_output(child: subprocess.Popen[bytes], until: float) -> bytearray:
    data = _read_pipe(child, until, 65537)
    if len(data) > 65536:
        raise ValueError
    child.wait(timeout=max(0.0, until - time.monotonic()))
    return data


def _wait_for_ready(child: subprocess.Popen[bytes], pending: _Renewal) -> None:
    # The CLI starts its budget before acknowledging the probe. It still
    # needs a separate confirmation before it can touch the saved login.
    if time.monotonic() >= pending.until:
        raise TimeoutError("timed out")
    assert child.stdin is not None
    try:
        child.stdin.write(b"?")
    except OSError as exc:
        # Windows can report EINVAL when an older CLI rejects --confirm.
        if not isinstance(exc, BrokenPipeError) and not (sys.platform == "win32" and exc.errno == errno.EINVAL):
            raise
    reply = _read_pipe(child, pending.until, 1)
    if reply == b"+":
        return
    if not reply and child.wait(timeout=max(0.0, pending.until - time.monotonic())) == 2:
        pending.error = _USAGE_ERROR
    raise ValueError


def _drain_after_interrupt(child: subprocess.Popen[bytes], until: float, *, exiting: bool) -> None:
    # Rotation may already have consumed the old credential. Give the CLI
    # one chance to finish on exit, and tolerate one extra Ctrl-C otherwise.
    for _ in range(1 if exiting else 2):
        if child.returncode is not None or time.monotonic() >= until:
            return
        try:
            _read_output(child, until)
            return
        except KeyboardInterrupt:
            continue
        except Exception:
            return


def _close_input(child: subprocess.Popen[bytes]) -> None:
    if child.stdin is not None:
        try:
            child.stdin.close()
        except OSError:
            pass


def _close_helper(child: subprocess.Popen[bytes]) -> None:
    # Popen.__exit__ can wait indefinitely, including during SystemExit.
    _close_input(child)
    if child.returncode is None:
        try:
            child.kill()
        except OSError:
            pass
        try:
            child.wait(timeout=1)
        except (OSError, subprocess.TimeoutExpired):
            pass  # Leave deferred reaping to subprocess.
    if child.stdout is not None:
        try:
            child.stdout.close()
        except OSError:
            pass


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
        if not pending.done():
            if self._grant is None:
                now = time.monotonic()
                if now < pending.until:
                    return pending
                if pending.helper_lock.locked() and pending.helper_owner is not None and pending.helper_owner.is_alive():
                    return pending
            pending.set_result(self._grant[0] if self._grant else None)
        self._pending = None
        return None

    def _cached(self, now: float, rejected: str | None) -> str | None:
        if self._grant is None:
            return None
        token, renew_at = self._grant
        return token if now < renew_at and token != rejected else None

    def token(self, rejected: str | None = None, *, deadline: float | None = None) -> str:
        # Only the owner runs the CLI. Overlapping callers share even a failure
        # or a short-lived grant which won't be reused by the next request.
        lock = self._lock
        owner: _Renewal | None = None
        pending: _Renewal | None = None
        cached: str | None = None
        now: float

        def select() -> None:
            nonlocal now, pending, cached, owner
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError("timed out")
            pending = self._in_flight()
            if pending is None:
                cached = self._cached(now, rejected)
                if cached is None:
                    owner = pending = _Renewal()
                    self._grant = None
                    self._pending = pending

        try:
            timeout = -1.0 if deadline is None else min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))
            _locked(lock, select, timeout)
            if cached is not None:
                return cached
            assert pending is not None

            if owner is not None:
                if deadline is None:
                    self._refresh(owner, now)
                else:
                    # Do not let a worker start an exchange if Thread.start
                    # itself was interrupted before the handoff completed.
                    with owner.helper_lock:
                        try:
                            threading.Thread(target=self._refresh, args=(owner, now, True), daemon=True).start()
                        except RuntimeError:
                            raise GradConfigError(ERROR) from None
                        owner.dispatched = True
        finally:
            if owner is not None and not owner.dispatched and not owner.done():
                self._finish(owner)

        # Ctrl-C can interrupt Future.set_result after it marks the result
        # complete but before it wakes waiters. Recheck even without a deadline.
        def recover() -> None:
            if deadline is not None and time.monotonic() >= deadline:
                return
            if self._pending is pending:
                self._in_flight()

        until = pending.until if deadline is None else min(pending.until, deadline)
        while True:
            wait = min(0.25, max(0.0, until - time.monotonic()))
            try:
                token = pending.result(timeout=wait)
                break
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
                        _locked(lock, recover, grace)
                    except TimeoutError:
                        pass  # A publisher may still hold the lock.
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("timed out") from None
                if now >= pending.until and not pending.done():
                    raise GradConfigError(ERROR) from None
        if token is None:
            raise GradConfigError(pending.error)
        return token

    def _save(self, grant: tuple[str, int], started: float) -> None:
        token, ttl = grant
        self._grant = token, started + max(0, ttl - 30)

    def _finish(self, pending: Future[str | None]) -> None:
        def publish() -> None:
            if self._pending is not pending:
                return
            # A Ctrl-C after the atomic save must still deliver this grant.
            try:
                pending.set_result(self._grant[0] if self._grant else None)
            finally:
                if pending.done():
                    self._pending = None

        _locked(self._lock, publish)

    def _refresh(self, pending: _Renewal, started: float, background: bool = False) -> None:
        try:
            # Cover startup, the exchange and cleanup. A delayed worker must
            # still own this renewal before it can run the CLI.
            with pending.helper_lock:
                if background and not pending.dispatched:
                    return
                if not _locked(self._lock, lambda: self._pending is pending):
                    return
                grant = self._exchange(pending)

                def save() -> None:
                    if self._pending is pending:
                        self._save(grant, started)

                _locked(self._lock, save)
        except Exception:
            # The helper handles credentials. Never forward its exception or
            # traceback to a caller, a shared Future, or threading.excepthook.
            pass
        finally:
            self._finish(pending)

    def _exchange(self, pending: _Renewal) -> tuple[str, int]:
        executable = _windows_cli(os.environ.get("PATH", "")) if os.name == "nt" else "grad"
        if time.monotonic() >= pending.until:
            raise TimeoutError("timed out")
        child = None
        confirming = False
        until = pending.until + _HELPER_TIMEOUT
        env = {**os.environ, "GRAD_SDK_PENDING_SESSION": self._session}
        env.pop("GRAD_SDK_SESSION", None)
        try:
            child = subprocess.Popen(
                [executable, *self._args],
                env=env,
                stdin=subprocess.PIPE,
                bufsize=0,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=os.name == "posix",
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
            _wait_for_ready(child, pending)

            # Process launch or the probe may have stalled while another
            # caller took over. Only the current owner can confirm.
            def authorize() -> float:
                now = time.monotonic()
                if self._pending is not pending or now >= pending.until:
                    raise TimeoutError("timed out")
                pending.helper_owner = threading.current_thread()
                return now + _HELPER_TIMEOUT

            until = _locked(self._lock, authorize)
            assert child.stdin is not None
            # An interrupt inside the unbuffered write can arrive after the
            # bytes reached the CLI. Only then can a save need draining.
            confirming = True
            child.stdin.write(b"!")
            _close_input(child)
            output = _read_output(child, until)
            if child.returncode:
                if child.returncode == 2:
                    pending.error = _USAGE_ERROR
                raise ValueError
        except (KeyboardInterrupt, SystemExit) as exc:
            if child is not None and confirming:
                _close_input(child)
                _drain_after_interrupt(
                    child, min(time.monotonic() + _HELPER_TIMEOUT, until), exiting=isinstance(exc, SystemExit)
                )
            raise
        finally:
            if child is not None:
                _close_helper(child)
        grant = json.loads(output)
        token, ttl = grant["access_token"], grant["expires_in"]
        if (
            not isinstance(token, str)
            or not token.startswith("grada_")
            or any(c.isspace() for c in token)
            or type(ttl) is not int
            or not 0 < ttl <= 300
        ):
            raise ValueError
        return token, ttl
