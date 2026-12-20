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

ERROR = "Grad login unavailable. Retry the request. If it keeps failing, run grad login."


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

        poller = select.poll()
        poller.register(fd, select.POLLIN)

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
            elif not poller.poll(remaining * 1000):
                raise subprocess.TimeoutExpired("grad", 65)
            chunk = os.read(fd, size)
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
        self._token = ""
        self._pending: Future[str | None] | None = None
        self._renew_at = 0.0

    def token(self, rejected: str | None = None, *, deadline: float | None = None) -> str:
        # Only the owner runs the CLI. Overlapping callers share even a failure
        # or a short-lived grant which won't be reused by the next request.
        owner: Future[str | None] | None = None
        try:
            if deadline is None:
                with self._lock:
                    now = time.monotonic()
                    if now < self._renew_at and self._token != rejected:
                        return self._token
                    pending = self._pending
                    if pending is None:
                        owner = pending = Future()
                        self._pending = pending
                        self._renew_at = 0.0
                if owner is not None:
                    self._refresh(owner, now)
            else:
                pending = self._timed(rejected, deadline)
        finally:
            # Cover interruption between publishing the future and starting
            # the inline exchange. Never forward a caller's Ctrl-C to waiters.
            if owner is not None and not owner.done():
                self._fail(owner)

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
            if self._pending is not None:
                return self._pending
            pending: Future[str | None] = Future()
            if now < self._renew_at and self._token != rejected:
                pending.set_result(self._token)
                return pending
            try:
                threading.Thread(target=self._refresh, args=(pending, now), daemon=True).start()
            except RuntimeError:
                raise GradConfigError(ERROR) from None
            self._pending = pending
            self._renew_at = 0.0
            return pending
        finally:
            self._lock.release()

    def _save(self, grant: tuple[str, int], started: float) -> None:
        self._token, ttl = grant
        self._renew_at = started + max(0, ttl - 30)

    def _fail(self, pending: Future[str | None]) -> None:
        with self._lock:
            if self._pending is pending:
                self._pending = None
            pending.set_result(None)

    def _refresh(self, pending: Future[str | None], started: float) -> None:
        try:
            grant = self._exchange()
            with self._lock:
                self._save(grant, started)
                self._pending = None
                pending.set_result(self._token)
        except GradConfigError:
            pass
        finally:
            if not pending.done():
                self._fail(pending)

    def _exchange(self) -> tuple[str, int]:
        try:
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
                    try:
                        _read_output(child, until)
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        child.kill()
                    raise
                except (OSError, ValueError, subprocess.TimeoutExpired):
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
        except (
            OSError,
            subprocess.SubprocessError,
            RecursionError,
            KeyError,
            TypeError,
            ValueError,
        ):
            raise GradConfigError(ERROR) from None
        return token, ttl
