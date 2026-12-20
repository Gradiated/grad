"""Access to a CLI-owned login. The CLI alone rotates refresh tokens."""

from concurrent.futures import Future
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from ._errors import GradConfigError

ERROR = "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login."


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


def _read_output(child: subprocess.Popen[bytes], until: float) -> bytearray:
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

    while len(data) <= 65536:
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired("grad", 65)
        size = 65537 - len(data)
        try:
            if sys.platform == "win32":
                # Windows pipes cannot be selected, and Python 3.11 cannot
                # put them into nonblocking mode. Only read available bytes.
                size = min(size, int(_winapi.PeekNamedPipe(handle)[0]))
                if size == 0:
                    time.sleep(min(0.01, remaining))
                    continue
            elif poller is not None and not poller.poll(remaining * 1000):
                raise subprocess.TimeoutExpired("grad", 65)
            chunk = os.read(fd, size)
        except BlockingIOError:
            time.sleep(min(0.01, remaining))
            continue
        except BrokenPipeError:
            break
        if not chunk:
            break
        data.extend(chunk)

    if len(data) > 65536:
        raise ValueError
    child.wait(timeout=max(0.0, until - time.monotonic()))
    return data


class CliLogin:
    def __init__(self, base_url: str, profile: str, session: str):
        self._args = [
            "__sdk-credential",
            f"--profile={profile}",
            f"--base-url={base_url}",
        ]
        self._session = session
        self._lock = threading.Lock()
        self._grant: tuple[str, float] | None = None
        self._pending: Future[str | None] | None = None

    def _in_flight(self) -> Future[str | None] | None:
        # An interrupt can land after notification but before detachment.
        # A completed future must never bypass expiry or a rejected grant.
        if self._pending is not None and self._pending.done():
            self._pending = None
        return self._pending

    def _cached(self, now: float, rejected: str | None) -> str | None:
        if self._grant is None:
            return None
        token, renew_at = self._grant
        return token if now < renew_at and token != rejected else None

    def token(self, rejected: str | None = None, *, deadline: float | None = None) -> str:
        # Only the owner runs the CLI. Overlapping callers share even a failure
        # or a short-lived grant which won't be reused by the next request.
        owner: Future[str | None] | None = None
        try:
            if deadline is None:
                with self._lock:
                    now = time.monotonic()
                    pending = self._in_flight()
                    if pending is None:
                        if cached := self._cached(now, rejected):
                            return cached
                        owner = pending = Future()
                        self._grant = None
                        self._pending = pending
                if owner is not None:
                    self._refresh(owner, now)
            else:
                pending = self._timed(rejected, deadline)
        finally:
            # Cover interruption between publishing the future and starting
            # the inline exchange. Never forward a caller's Ctrl-C to waiters.
            if owner is not None and not owner.done():
                self._finish(owner)

        # Ctrl-C can interrupt Future.set_result after it marks the result
        # complete but before it wakes waiters. Recheck even without a deadline.
        while True:
            wait = 0.25 if deadline is None else min(0.25, max(0.0, deadline - time.monotonic()))
            try:
                token = pending.result(timeout=wait)
                break
            except TimeoutError:
                if deadline is not None and time.monotonic() >= deadline:
                    raise
        if token is None:
            raise GradConfigError(ERROR)
        return token

    def _timed(self, rejected: str | None, deadline: float) -> Future[str | None]:
        wait = min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))
        if not self._lock.acquire(timeout=wait):
            raise TimeoutError("timed out")
        try:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("timed out")
            if active := self._in_flight():
                return active
            pending: Future[str | None] = Future()
            if cached := self._cached(now, rejected):
                pending.set_result(cached)
                return pending
            try:
                threading.Thread(target=self._refresh, args=(pending, now), daemon=True).start()
            except RuntimeError:
                raise GradConfigError(ERROR) from None
            self._grant = None
            self._pending = pending
            return pending
        finally:
            self._lock.release()

    def _save(self, grant: tuple[str, int], started: float) -> None:
        token, ttl = grant
        self._grant = token, started + max(0, ttl - 30)

    def _finish(self, pending: Future[str | None]) -> None:
        with self._lock:
            if self._pending is not pending:
                return
            # A Ctrl-C after the atomic save must still deliver this grant.
            try:
                pending.set_result(self._grant[0] if self._grant else None)
            finally:
                if pending.done():
                    self._pending = None

    def _refresh(self, pending: Future[str | None], started: float) -> None:
        try:
            # Timed callers start a worker under this lock. If the caller was
            # interrupted before registering it, do not rotate the login.
            with self._lock:
                if self._pending is not pending:
                    return
            grant = self._exchange()
            with self._lock:
                if self._pending is pending:
                    self._save(grant, started)
        except Exception:
            # The helper handles credentials. Never forward its exception or
            # traceback to a caller, a shared Future, or threading.excepthook.
            pass
        finally:
            self._finish(pending)

    def _exchange(self) -> tuple[str, int]:
        with subprocess.Popen(
            [_windows_cli(os.environ.get("PATH", "")) if os.name == "nt" else "grad", *self._args],
            env={**os.environ, "GRAD_SDK_SESSION": self._session},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        ) as child:
            until = time.monotonic() + 65
            try:
                output = _read_output(child, until)
            except (KeyboardInterrupt, SystemExit):
                # Let the CLI finish saving its rotated login before unwinding.
                # A partial response cannot be validated, so discard the drain.
                try:
                    _read_output(child, until)
                except Exception:
                    pass
                finally:
                    if child.returncode is None:
                        child.kill()
                        child.wait()
                raise
            except Exception:
                child.kill()
                raise
            if child.returncode:
                raise ValueError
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
