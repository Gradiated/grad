"""Access to a CLI-owned login. The CLI alone rotates refresh tokens."""

from concurrent.futures import Future
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from ._errors import GradConfigError

ERROR = "Grad login unavailable. Set GRADIATED_API_KEY to continue."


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
        self._pending: Future[str] | None = None
        self._renew_at = 0.0

    def token(self, rejected: str | None = None, *, deadline: float | None = None) -> str:
        if deadline is None:
            # There is no waiting future owned by the calling thread. An
            # interrupt simply releases the lock and the next caller can retry.
            with self._lock:
                pending = self._pending
                if pending is None:
                    now = time.monotonic()
                    if now >= self._renew_at or self._token == rejected:
                        self._renew_at = 0.0
                        self._save(self._exchange(), now)
                    return self._token
            return pending.result()

        # An inference request can stop waiting without interrupting rotation.
        wait = min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))
        if not self._lock.acquire(timeout=wait):
            raise TimeoutError("timed out")
        try:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("timed out")
            if now < self._renew_at and self._token != rejected:
                return self._token
            pending = self._pending
            if pending is None:
                pending = Future()
                try:
                    threading.Thread(target=self._refresh, args=(pending, now), daemon=True).start()
                except RuntimeError:
                    raise GradConfigError(ERROR) from None
                self._pending = pending
                self._renew_at = 0.0
        finally:
            self._lock.release()
        return pending.result(timeout=max(0.0, deadline - time.monotonic()))

    def _save(self, grant: tuple[str, int], started: float) -> None:
        self._token, ttl = grant
        self._renew_at = started + max(0, ttl - 30)

    def _refresh(self, pending: Future[str], started: float) -> None:
        grant = None
        try:
            grant = self._exchange()
        except GradConfigError:
            pass
        finally:
            with self._lock:
                self._pending = None
                try:
                    if grant is not None:
                        self._save(grant, started)
                        pending.set_result(self._token)
                finally:
                    if not pending.done():
                        pending.set_exception(GradConfigError(ERROR))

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
                    if os.name == "nt":
                        # Windows communicate() needs daemon threads, which
                        # isolated interpreters forbid. The CLI writes one small grant.
                        child.wait(timeout=65)
                        assert child.stdout is not None
                        output = child.stdout.read(65537)
                    else:
                        output, _ = child.communicate(timeout=65)
                except (KeyboardInterrupt, SystemExit):
                    # Let the CLI finish saving its rotated login before unwinding.
                    try:
                        child.wait(timeout=max(0.0, until - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        child.kill()
                    raise
                except subprocess.TimeoutExpired:
                    child.kill()
                    raise
                if child.returncode or len(output) > 65536:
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
            KeyError,
            TypeError,
            ValueError,
        ):
            raise GradConfigError(ERROR) from None
        return token, ttl
