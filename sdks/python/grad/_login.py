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
        # Bound the wait for another caller, never interrupt a rotation in progress.
        wait = -1.0 if deadline is None else min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))
        if not self._lock.acquire(timeout=wait):
            raise TimeoutError("timed out")
        inline = False
        try:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError("timed out")
            if now < self._renew_at and self._token != rejected:
                return self._token
            pending = self._pending
            if pending is None:
                pending = Future()
                # Ordinary training calls can run the CLI directly, including
                # in interpreters that disallow daemon threads. Only a caller
                # with a deadline needs to detach from an ongoing rotation.
                inline = deadline is None
                if not inline:
                    threading.Thread(target=self._refresh, args=(pending, now), daemon=True).start()
                self._pending = pending
                self._renew_at = 0.0
        finally:
            self._lock.release()
        if inline:
            self._refresh(pending, now)
        return pending.result(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))

    def _refresh(self, pending: Future[str], started: float) -> None:
        try:
            token, ttl = self._exchange()
        except BaseException as exc:
            with self._lock:
                self._pending = None
                pending.set_exception(exc)
            return
        with self._lock:
            self._token = token
            self._renew_at = started + max(0, ttl - 30)
            self._pending = None
            pending.set_result(token)

    def _exchange(self) -> tuple[str, int]:
        try:
            result = subprocess.run(
                [_windows_cli(os.environ.get("PATH", "")) if os.name == "nt" else "grad", *self._args],
                env={**os.environ, "GRAD_SDK_SESSION": self._session},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=65,
                check=True,
            )
            grant = json.loads(result.stdout)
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
