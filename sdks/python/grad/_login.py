"""Access to a CLI-owned login. The CLI alone rotates refresh tokens."""

import json
import os
import subprocess
import threading
import time

from ._errors import GradConfigError

ERROR = "Could not use your Grad login. Update the Grad CLI and run `grad login` again, or set GRADIATED_API_KEY."


class CliLogin:
    def __init__(self, base_url: str, profile: str, session: str):
        self._command = [
            "grad",
            "__sdk-credential",
            f"--profile={profile}",
            f"--base-url={base_url}",
        ]
        self._session = session
        self._lock = threading.Lock()
        self._token = ""
        self._renew_at = 0.0

    def token(self, rejected: str | None = None) -> str:
        with self._lock:
            now = time.monotonic()
            if now < self._renew_at and self._token != rejected:
                return self._token
            self._renew_at = 0.0
            try:
                result = subprocess.run(
                    self._command,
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
            self._token = token
            self._renew_at = now + max(0, ttl - 30)
            return token
